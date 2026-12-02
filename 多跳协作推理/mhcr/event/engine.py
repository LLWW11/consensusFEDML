# -*- coding: utf-8 -*-
"""mhcr.event.engine：时隙多层图上的离散事件回放内核。

与设计文档 4.2 的契约一一对应：
  1. 窗口预算：每个 (src,dst,layer) 上限 = slots * bytes_per_slot；发送端按批排队，
     装不下就顺延到该链路的下一个可用窗口（源端等待规则，两种 SnF 设置相同）；
  2. 中继转发：路径每跳独立占用该跳窗口预算；snf=False 要求全部跳落在 dispatch
     的那一个窗口内，否则放弃并等下一个窗口重开；snf=True 允许中继跨窗口保留；
  3. 汇合与回云：见证两侧到达汇合点取 max(t_L, t_R) 加连接开销 d_J，
     回云最早释放 = 该时刻 + 汇合点到云的发送耗时；超过绝对截止即失败；
  4. 失效分解：按阶段记账（未派发/请求丢失/无互补证据/汇合超时/回云超时/候选裁剪）。
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from .ledger import Ledger
from .link import LinkSnapshot
from .message import Batch, Message
from .node import ClientStore, EdgeStore, NodeRole

FAIL_NOT_DISPATCHED = "not_dispatched"
FAIL_REQUEST_LOST = "request_lost"
FAIL_NO_COMPLEMENTARY = "no_complementary_evidence"
FAIL_JOIN_TIMEOUT = "join_timeout"
FAIL_RETURN_TIMEOUT = "return_timeout"
FAIL_CANDIDATE_TRIM = "candidate_trim"
FAIL_DEADLINE_PASSED = "deadline_passed"


class Engine(object):
    """一次回放实例：固定快照 + 固定角色映射 + 逐链路窗口账本。"""

    def __init__(self, snapshot, graph, bytes_per_slot=65536, max_hops=4,
                 overhead=24, item_bytes=8, join_cost=1, cloud_node=None):
        self.snapshot = snapshot
        self.graph = graph
        self.bytes_per_slot = int(bytes_per_slot)
        self.max_hops = int(max_hops)
        self.overhead = int(overhead)
        self.item_bytes = int(item_bytes)
        self.join_cost = int(join_cost)
        self.cloud_node = int(cloud_node if cloud_node is not None else 0)

        self.clients = {}
        self.edges = {}
        self.client_to_edge = {}
        self.node_of_client = {}
        self.node_of_edge = {}
        self.ledger = Ledger()
        self.row_cache = {}
        self._used = {}
        self._reset_link_state()

    # ---- 装配 ----
    def attach(self, group_map, node_of_client=None, node_of_edge=None):
        """装配角色。node_of_client / node_of_edge 把逻辑编号映射到物理节点号；
        缺省时用 1 起编号并跳过云节点，保持与 MATLAB ClientSet 一致。"""
        skipped = int(self.cloud_node)
        default_clients = {}
        cursor = 1
        for client in sorted({c for members in group_map.values() for c in members}):
            while cursor == skipped:
                cursor += 1
            default_clients[int(client)] = cursor
            cursor += 1
        self.node_of_client = dict(default_clients)
        if node_of_client:
            for key, value in node_of_client.items():
                self.node_of_client[int(key)] = int(value)
        self.node_of_edge = ({int(k): int(v) for k, v in node_of_edge.items()}
                             if node_of_edge else
                             {int(g): int(self.node_of_client.get(int(min(members)), g))
                              for g, members in group_map.items() if members})
        for group_id, members in sorted(group_map.items()):
            edge = EdgeStore(int(group_id), members)
            edge.build_directory(self.graph)
            self.edges[int(group_id)] = edge
            for client in members:
                self.clients[int(client)] = ClientStore(
                    int(client), self.graph.client_edges.get(int(client), ()))
                self.client_to_edge[int(client)] = int(group_id)
        self._reset_link_state()
        return self

    def client_node(self, client):
        return int(self.node_of_client.get(int(client), int(client)))

    def edge_node(self, group_id):
        return int(self.node_of_edge.get(int(group_id), -1))

    def _reset_link_state(self):
        """窗口预算账本：每个 (src,dst,layer) = slots * bytes_per_slot 字节。"""
        self._used = {}
        self._capacity = {}
        for key, slots in self.snapshot.slots.items():
            budget = int(slots) * int(self.bytes_per_slot)
            self._capacity[key] = budget
            self._used[key] = 0

    def reset_traffic(self):
        self.ledger = Ledger()
        self._reset_link_state()

    def edge_of(self, client):
        return self.client_to_edge.get(int(client), -1)

    # ---- 单条有向链路上放置一个批次 ----
    def _units_for(self, nbytes):
        return max(1, int((int(nbytes) + self.bytes_per_slot - 1) // self.bytes_per_slot))

    def _find_window(self, src, dst, nbytes, not_before, window_lock=None):
        """找到第一个"尚未关闭且仍有 nbytes 剩余容量"的窗口。

        TSMLG 的层窗口可以互相重叠（time 递增、duration 固定），因此判据是
        window_end(layer) > not_before，而不是 layer 的起点晚于 not_before。
        传输起点 = max(not_before, window_start(layer))：链路已经开着就立刻发。
        """
        key_base = (int(src), int(dst))
        for layer in range(self.snapshot.num_layers):
            start = self.snapshot.window_start(layer)
            end = self.snapshot.window_end(layer)
            if end <= int(not_before):
                continue
            if window_lock is not None and layer != window_lock:
                if layer > window_lock:
                    return None, None
                continue
            key = key_base + (layer,)
            capacity = self._capacity.get(key)
            if capacity is None or capacity - self._used.get(key, 0) < int(nbytes):
                continue
            begin = max(int(not_before), int(start))
            span = end - start
            cost = int(math.ceil(float(span) * float(nbytes) / float(capacity)))
            # 传输必须在窗口关闭前完成，否则这一层装不下，顺延到下一个仍开着的层
            if begin + max(1, cost) <= end:
                return layer, begin
        return None, None

    def _occupy(self, src, dst, layer, nbytes, start_at):
        """占用一趟传输，返回送达时刻。

        时延模型（与 TSMLG 语义一致，且是唯一不给 SnF 造稻草人的模型）：
          一个层窗口 [t_i, t_i+duration) 表示"该链路在这些时间可用"；
          传输耗时 = ceil(duration × nbytes / capacity)，最少 1 个时间单位，
          其中 capacity = slots × bytes_per_slot。
        于是：层是否可用决定"能不能发"，字节数只决定"这一趟发多久"。
        """
        key = (int(src), int(dst), int(layer))
        capacity = self._capacity.get(key)
        if not capacity:
            return None
        consumed = self._used.get(key, 0) + int(nbytes)
        if consumed > capacity:
            return None
        self._used[key] = consumed
        span = self.snapshot.window_end(layer) - self.snapshot.window_start(layer)
        cost = int(math.ceil(float(span) * float(nbytes) / float(capacity)))
        start = max(int(start_at), self.snapshot.window_start(layer))
        return min(self.snapshot.window_end(layer), start + max(1, cost))

    # ---- 可行性预判（不占资源，仅看静态容量）----
    def feasible(self, src, dst, nbytes, at_time, snf=True):
        if int(src) == int(dst):
            return True
        path = self.snapshot.path(src, dst, max_hops=self.max_hops)
        if not path or len(path) < 2:
            return False
        need = self._units_for(nbytes)
        window_lock = None if snf else self.snapshot.layer_at(int(at_time))
        current = int(at_time)
        for index in range(len(path) - 1):
            layer = self.snapshot.first_layer_after(current)
            found = None
            while layer is not None and layer < self.snapshot.num_layers:
                if window_lock is not None and layer != window_lock:
                    break
                if self.snapshot.slots.get((path[index], path[index + 1], layer)):
                    if self.snapshot.slots[(path[index], path[index + 1], layer)] >= need:
                        found = layer
                        break
                layer = self.snapshot.first_layer_after(self.snapshot.window_end(layer))
            if found is None:
                return False
            current = self.snapshot.window_end(found)
        return True

    # ---- 投递一个批次 ----
    def send(self, batch, src, dst, dispatch_time, snf=True, phase="", deadline=None,
             account=True):
        """返回到达时刻；不可达返回 None。deadline 为软上限，超出即失败。"""
        if int(src) == int(dst):
            # 同节点投递：不占用链路，但计入消息与字节（本地交接仍要开销）
            nbytes_local = batch.size_bytes(overhead=self.overhead,
                                            item_bytes=self.item_bytes)
            if account:
                message = Message(batch, src, dst, [int(src)], None, dispatch_time)
                message.arrival_time = int(dispatch_time)
                self.ledger.record_message(message, phase=phase, nbytes=nbytes_local)
            return int(dispatch_time)
        path = self.snapshot.path(src, dst, max_hops=self.max_hops)
        if not path or len(path) < 2:
            if account:
                self.ledger.record_failure(FAIL_REQUEST_LOST)
            return None
        nbytes = batch.size_bytes(overhead=self.overhead, item_bytes=self.item_bytes)
        need = self._units_for(nbytes)
        current = int(dispatch_time)
        window_lock = None if snf else self.snapshot.layer_at(int(dispatch_time))
        if not snf and window_lock is None:
            if account:
                self.ledger.record_failure(FAIL_DEADLINE_PASSED)
            return None
        last_layer = None
        for index in range(len(path) - 1):
            hop_src = path[index]
            hop_dst = path[index + 1]
            layer, start = self._find_window(hop_src, hop_dst, nbytes, current, window_lock)
            if layer is None:
                if account:
                    self.ledger.record_failure(FAIL_REQUEST_LOST)
                return None
            release = self._occupy(hop_src, hop_dst, layer, nbytes, start)
            if release is None:
                if account:
                    self.ledger.record_failure(FAIL_REQUEST_LOST)
                return None
            if account:
                self.ledger.record_hop(hop_src, hop_dst, layer, nbytes)
            current = max(current, release)
            last_layer = layer
            if deadline is not None and current > int(deadline):
                if account:
                    self.ledger.record_failure(FAIL_DEADLINE_PASSED)
                return None
        if account:
            message = Message(batch, src, dst, path, last_layer, dispatch_time)
            message.arrival_time = current
            self.ledger.record_message(message, phase=phase, nbytes=nbytes)
        return current

    def downstream_time(self, src, dst, at_time, snf=True):
        """只算路径的“最早可能到达”时间，不占资源也不记账（用于计划决策）。"""
        path = self.snapshot.path(src, dst, max_hops=self.max_hops)
        if not path or len(path) < 2:
            return None
        current = int(at_time)
        window_lock = None if snf else self.snapshot.layer_at(int(at_time))
        for index in range(len(path) - 1):
            layer, start = self._find_window(path[index], path[index + 1], 1,
                                             current, window_lock)
            if layer is None:
                return None
            current = max(current, start + 1)
        return current

    def summary(self):
        return {
            "snapshot": self.snapshot.summary(),
            "clients": len(self.clients),
            "edges": {eid: len(edge.clients) for eid, edge in sorted(self.edges.items())},
            "bytes_per_slot": self.bytes_per_slot,
            "max_hops": self.max_hops,
            "join_cost": self.join_cost,
            "cloud_node": self.cloud_node,
            "ledger": self.ledger.snapshot(),
        }
