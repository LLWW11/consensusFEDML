# -*- coding: utf-8 -*-
"""mhcr.event.link：链路快照、路径与逐窗口容量账本。

快照语义与 Topo_opt/gen_random_tsmlg_v3.m 一致：
  - 有向链路 (src,dst) 在每层（时隙）拥有 0..num_wave 个可用波长槽位；
  - 层时间轴 time[i] 由 gen_tsmlg_time_axis_v1 生成，层窗口长度 duration；
  - 每层每链路字节预算 = 槽位数 * bytes_per_slot。
跨窗口保留（SnF）由协议侧开关控制：snf=True 允许中继在后续窗口继续转发，
snf=False 要求整条路径落在同一窗口。
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from typing import Dict, List, Optional, Sequence, Tuple


class LinkSnapshot(object):
    def __init__(self, payload, bytes_per_slot=65536):
        self.topology = str(payload.get("topology", ""))
        self.num_nodes = int(payload["num_nodes"])
        self.num_layers = int(payload["num_layers"])
        self.num_wave = int(payload.get("num_wave", 1))
        self.duration = int(payload.get("duration", 1))
        self.time = [int(t) for t in payload["time"]]
        self.util = float(payload.get("util", 0.0))
        self.seed = int(payload.get("seed", 0))
        self.epoch = int(payload.get("epoch", 0))
        self.edge_src = [int(x) for x in payload.get("edge_src", [])]
        self.edge_dst = [int(x) for x in payload.get("edge_dst", [])]
        self.bytes_per_slot = int(bytes_per_slot)

        self.slots = {}
        self.undirected = defaultdict(int)
        edge_rows = payload.get("slots_by_layer", [])
        for layer_index, row in enumerate(edge_rows):
            for edge_index, count in enumerate(row):
                count = int(count)
                if count <= 0:
                    continue
                src = self.edge_src[edge_index]
                dst = self.edge_dst[edge_index]
                self.slots[(src, dst, layer_index)] = count
                self.undirected[(src, dst)] += count
                self.undirected[(dst, src)] += count

        self._paths = {}
        self._adjacency = defaultdict(set)
        for (src, dst) in self.undirected.keys():
            self._adjacency[src].add(dst)
            self._adjacency[dst].add(src)

    # ---- 时间轴 ----
    def window_start(self, layer_index):
        return int(self.time[layer_index])

    def window_end(self, layer_index):
        return int(self.time[layer_index]) + self.duration

    def layer_at(self, moment):
        chosen = None
        for index in range(self.num_layers):
            if self.time[index] <= moment:
                chosen = index
            else:
                break
        return chosen

    def first_layer_after(self, moment):
        for index in range(self.num_layers):
            if self.time[index] >= moment:
                return index
        return None

    def horizon(self):
        return self.window_end(self.num_layers - 1)

    # ---- 路由 ----
    def path(self, src, dst, max_hops=4):
        src = int(src); dst = int(dst)
        key = (src, dst, int(max_hops))
        if key in self._paths:
            return self._paths[key]
        if src == dst:
            self._paths[key] = [src]
            return self._paths[key]
        previous = {src: None}
        queue = deque([(src, 0)])
        found = None
        while queue:
            node, depth = queue.popleft()
            if depth >= int(max_hops):
                continue
            for neighbour in sorted(self._adjacency.get(node, ())):
                if neighbour in previous:
                    continue
                previous[neighbour] = node
                if neighbour == dst:
                    found = neighbour
                    queue = deque()
                    break
                queue.append((neighbour, depth + 1))
            if found is not None:
                break
        if found is None:
            self._paths[key] = None
            return None
        chain = []
        cursor = found
        while cursor is not None:
            chain.append(cursor)
            cursor = previous.get(cursor)
        chain.reverse()
        self._paths[key] = chain
        return chain

    def hop_count(self, src, dst, max_hops=4):
        chain = self.path(src, dst, max_hops=max_hops)
        return None if chain is None else len(chain) - 1

    def summary(self):
        return {
            "topology": self.topology, "util": self.util, "seed": self.seed,
            "epoch": self.epoch, "layers": self.num_layers, "nodes": self.num_nodes,
            "waves": self.num_wave, "duration": self.duration,
            "time": self.time, "active_links": len(self.slots),
            "total_slot_capacity": sum(self.slots.values()),
        }


def extend_snapshot(snapshot, extra_windows=8, step=None, repeat_cycle=True):
    """延长时间轴：按**整周期重复**原始 8 层容量轨迹（默认），或只重复最后一层。

    重复整周期保持"时隙可用性的节律"不变，只把可回放的时间窗拉长；
    这在语义上等价于把同一段 TSMLG 轨迹循环使用，而不是凭空增加容量。
    repeat_cycle=False 时只复制最后一层（仅用于最小化对比实验）。
    """
    step = int(step if step is not None else snapshot.duration)
    time = list(snapshot.time)
    slots = dict(snapshot.slots)
    base_layers = snapshot.num_layers
    cycle_slots = {}
    if repeat_cycle:
        for (src, dst, layer), value in snapshot.slots.items():
            cycle_slots.setdefault(layer, {})[(src, dst)] = value
    else:
        last = {key: value for key, value in snapshot.slots.items()
                if key[2] == base_layers - 1}
        for (src, dst, _layer), value in last.items():
            cycle_slots.setdefault(0, {})[(src, dst)] = value
    cycle_len = base_layers if repeat_cycle else 1
    for extra in range(int(extra_windows)):
        new_layer = base_layers + extra
        time.append(time[-1] + step)
        pattern = cycle_slots.get(extra % cycle_len, {})
        for (src, dst), value in pattern.items():
            slots[(src, dst, new_layer)] = value
    payload = {
        "topology": snapshot.topology + "+extended",
        "num_nodes": snapshot.num_nodes,
        "num_layers": len(time),
        "num_wave": snapshot.num_wave,
        "duration": snapshot.duration,
        "time": time,
        "util": snapshot.util,
        "seed": snapshot.seed,
        "epoch": snapshot.epoch,
        "edge_src": snapshot.edge_src,
        "edge_dst": snapshot.edge_dst,
        "slots_by_layer": [[slots.get((src, dst, layer), 0) for (src, dst) in
                            zip(snapshot.edge_src, snapshot.edge_dst)]
                           for layer in range(len(time))],
    }
    return LinkSnapshot(payload, bytes_per_slot=snapshot.bytes_per_slot)


def load_snapshot(path, bytes_per_slot=65536):
    with open(str(path), "r", encoding="utf-8") as handle:
        return LinkSnapshot(json.load(handle), bytes_per_slot=bytes_per_slot)


def make_snapshot(num_nodes, time, duration, slots, num_wave=1, bytes_per_slot=65536,
                  topology="manual", util=1.0, seed=0, epoch=0):
    """手工构造快照（E0 手算小图用）。slots: {(src,dst,layer): 槽位数}。"""
    edge_pairs = sorted({(int(src), int(dst)) for (src, dst, _layer) in slots.keys()})
    edge_src = [pair[0] for pair in edge_pairs]
    edge_dst = [pair[1] for pair in edge_pairs]
    num_layers = len(time)
    index_of = {pair: position for position, pair in enumerate(edge_pairs)}
    rows = [[0] * len(edge_pairs) for _ in range(num_layers)]
    for (src, dst, layer), count in slots.items():
        rows[int(layer)][index_of[(int(src), int(dst))]] = int(count)
    payload = {
        "topology": topology, "num_nodes": int(num_nodes), "num_layers": num_layers,
        "num_wave": int(num_wave), "duration": int(duration),
        "time": [int(t) for t in time], "util": float(util),
        "seed": int(seed), "epoch": int(epoch),
        "edge_src": edge_src, "edge_dst": edge_dst, "slots_by_layer": rows,
    }
    return LinkSnapshot(payload, bytes_per_slot=bytes_per_slot)
