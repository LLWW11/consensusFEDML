# -*- coding: utf-8 -*-
"""mhcr.protocol：四阶段双端路径发现协议的执行内核。

阶段：
  P1 目录定位   —— 云把查询请求发给持有 D_out(A) / D_in(X) 的边缘组；
  P2 边缘派发   —— 边缘组让持有该实体的客户端做**一跳**检索，客户端返回候选；
  P3 跨组汇合   —— 两侧候选在同一汇合点按中间实体 B 做哈希连接；
  P4 截止与停止 —— 首条完整见证可提前释放，集合任务继续；绝对截止冻结。

全部时延与容量来自 mhcr.event.Engine 的逐链路窗口账本；不引入抽象假设。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from .event.message import Batch

PHASE_LOCATE = "locate"
PHASE_DISPATCH = "dispatch"
PHASE_RETURN = "return"

FAIL_NOT_DISPATCHED = "not_dispatched"
FAIL_REQUEST_LOST = "request_lost"
FAIL_NO_COMPLEMENTARY = "no_complementary_evidence"
FAIL_JOIN_TIMEOUT = "join_timeout"
FAIL_RETURN_TIMEOUT = "return_timeout"
FAIL_CANDIDATE_TRIM = "candidate_trim"


class RunResult(object):
    __slots__ = ("qid", "witnesses", "first_at", "complete_at", "failure",
                 "left_candidates", "right_candidates", "trimmed", "joined_at",
                 "stages")

    def __init__(self, qid):
        self.qid = str(qid)
        self.witnesses = []
        self.first_at = None
        self.complete_at = None
        self.failure = None
        self.left_candidates = 0
        self.right_candidates = 0
        self.trimmed = False
        self.joined_at = None
        self.stages = {}

    @property
    def delivered(self):
        return len(self.witnesses)

    def as_dict(self):
        return {
            "qid": self.qid, "delivered": self.delivered,
            "first_at": self.first_at, "complete_at": self.complete_at,
            "failure": self.failure, "left_candidates": self.left_candidates,
            "right_candidates": self.right_candidates, "trimmed": self.trimmed,
            "joined_at": self.joined_at, "stages": self.stages,
        }


def real_candidates(graph, query, side, active_clients, active_edges):
    """按**真实本地索引**取候选（不是只取见证）。

    左侧 = A 的全部本地出边 (r1,B)，右侧 = X 的全部本地入边 (r2,B)；
    每条候选带上其唯一边持有者与该持有者的边缘组。
    这才是协议要传的东西：客户端只能返回自己看得到的一跳事实，
    云端并不知道哪些 B 会与另一侧相遇——这正是"证据必须在汇合点相遇"的由来。
    """
    rows = []
    if side == "left":
        pairs = graph.out_neighbours(int(query["A"]))
        for (relation, neighbour) in pairs:
            owner = graph.owner((int(query["A"]), int(relation), int(neighbour)))
            if owner is None or int(owner) not in active_clients:
                continue
            group = graph.group_of(int(owner))
            if group < 0 or group not in active_edges:
                continue
            rows.append((int(relation), int(neighbour), int(owner), int(group)))
    else:
        for neighbour, relations in graph.in_source_relations(int(query["X"])).items():
            for relation in relations:
                owner = graph.owner((int(neighbour), int(relation), int(query["X"])))
                if owner is None or int(owner) not in active_clients:
                    continue
                group = graph.group_of(int(owner))
                if group < 0 or group not in active_edges:
                    continue
                rows.append((int(relation), int(neighbour), int(owner), int(group)))
    return rows


def side_rows(query, side, active_clients, active_edges):
    """取一侧可达候选：(relation, B, client, group)，过滤掉不在线的客户端与边缘组。"""
    rows = []
    client_key = "cL" if side == "left" else "cR"
    relation_key = "r1" if side == "left" else "r2"
    group_key = "gL" if side == "left" else "gR"
    for witness in query["witnesses"]:
        client = witness.get(client_key)
        group = witness.get(group_key)
        if client is None or group is None:
            continue
        if int(group) < 0 or int(client) not in active_clients:
            continue
        if int(group) not in active_edges:
            continue
        rows.append((int(witness[relation_key]), int(witness["B"]),
                     int(client), int(group)))
    return rows


def _group_by(rows, index=3):
    grouped = defaultdict(list)
    for row in rows:
        grouped[int(row[index])].append(row)
    return grouped


def _choose_join(engine, join_at, groups_left, groups_right, cloud_node):
    """汇合点策略：整数节点号 / 'edge' / 'right_edge' / 'cloud'。"""
    if isinstance(join_at, int):
        return int(join_at)
    if join_at == "cloud":
        return int(cloud_node)
    pool = groups_right if join_at == "right_edge" else groups_left
    for group_id in pool:
        node = engine.edge_node(int(group_id))
        if node >= 0:
            return node
    return int(cloud_node)


def execute(engine, query, release_time, deadline, cloud_node, active_clients,
            active_edges=None, snf=True, candidate_budget=None, join_at="edge",
            broadcast=False):
    """执行一条查询，返回 RunResult。"""
    result = RunResult(query["qid"])
    active_clients = frozenset(int(c) for c in active_clients)
    if active_edges is None:
        active_edges = frozenset(engine.edges.keys())
    else:
        active_edges = frozenset(int(e) for e in active_edges)
    deadline = None if deadline is None else int(deadline)

    left = side_rows(query, "left", active_clients, active_edges)
    right = side_rows(query, "right", active_clients, active_edges)
    result.left_candidates = len(left)
    result.right_candidates = len(right)

    if not left and not right:
        result.failure = FAIL_NOT_DISPATCHED
        return result
    if not left or not right:
        result.failure = FAIL_NO_COMPLEMENTARY
        return result

    if candidate_budget is not None:
        budget = int(candidate_budget)
        if len(left) > budget:
            left = left[:budget]; result.trimmed = True
        if len(right) > budget:
            right = right[:budget]; result.trimmed = True
    if not left or not right:
        result.failure = FAIL_CANDIDATE_TRIM if result.trimmed else FAIL_NO_COMPLEMENTARY
        return result

    # ---- P1 目录定位：云 -> 相关边缘组 ----
    groups_left = sorted({row[3] for row in left})
    groups_right = sorted({row[3] for row in right})
    targets = sorted(active_edges) if broadcast else sorted(set(groups_left) | set(groups_right))
    request = Batch(query["qid"], PHASE_LOCATE, int(cloud_node),
                    [int(query["A"]), int(query["X"])], created_at=int(release_time),
                    label="locate")
    contacted = {}
    for group_id in targets:
        edge = engine.edges.get(int(group_id))
        if not edge or not edge.clients:
            continue
        arrival = engine.send(request, int(cloud_node), engine.edge_node(int(group_id)),
                              int(release_time), snf=snf, phase=PHASE_LOCATE,
                              deadline=deadline)
        if arrival is not None:
            contacted[int(group_id)] = int(arrival)
    result.stages["locate_groups"] = len(contacted)
    if not contacted:
        result.failure = FAIL_REQUEST_LOST
        return result

    join_node = _choose_join(engine, join_at, groups_left, groups_right, cloud_node)
    result.stages["join_node"] = int(join_node)

    # ---- P2 边缘派发 + 上行到汇合点（每组一批，逐批占窗口）----
    arrived_left = []     # (group, arrival_time, rows)
    arrived_right = []
    for side_name, rows, groups, bucket in (
            ("left", left, groups_left, arrived_left),
            ("right", right, groups_right, arrived_right)):
        for group_id, group_rows in sorted(_group_by(rows).items()):
            if group_id not in contacted:
                continue
            edge = engine.edges.get(int(group_id))
            if not edge or not edge.clients:
                continue
            start = contacted[int(group_id)]
            items = [(row[0], row[1]) for row in group_rows]
            source_node = engine.edge_node(int(group_id))
            batch = Batch(query["qid"], side_name, source_node, items,
                          created_at=start, label="evidence")
            got = engine.send(batch, source_node, int(join_node), start,
                              snf=snf, phase=PHASE_DISPATCH, deadline=deadline)
            if got is not None:
                bucket.append((int(group_id), int(got), group_rows))

    if not arrived_left and not arrived_right:
        result.failure = FAIL_REQUEST_LOST
        return result
    if not arrived_left or not arrived_right:
        result.failure = FAIL_NO_COMPLEMENTARY
        return result
    result.stages["left_groups_arrived"] = len(arrived_left)
    result.stages["right_groups_arrived"] = len(arrived_right)

    # ---- P3 汇合：按 B 做哈希连接（仅用已到达批次）----
    left_index = defaultdict(set)
    for _group, _at, rows in arrived_left:
        for (relation, middle, _client, _group_id) in rows:
            left_index[int(middle)].add(int(relation))
    right_index = defaultdict(set)
    for _group, _at, rows in arrived_right:
        for (relation, middle, _client, _group_id) in rows:
            right_index[int(middle)].add(int(relation))

    found = set()
    for middle in sorted(set(left_index.keys()) & set(right_index.keys())):
        for relation_left in left_index[middle]:
            for relation_right in right_index[middle]:
                found.add((relation_left, middle, relation_right))
    if not found:
        result.failure = FAIL_CANDIDATE_TRIM if result.trimmed else FAIL_NO_COMPLEMENTARY
        return result

    joined_at = max([item[1] for item in arrived_left + arrived_right]) + int(engine.join_cost)
    result.joined_at = int(joined_at)
    if deadline is not None and joined_at > deadline:
        result.failure = FAIL_JOIN_TIMEOUT
        return result

    # ---- P4 回云：整批见证一次性回传 ----
    ordered = sorted(found)
    payload = Batch(query["qid"], PHASE_RETURN, int(join_node), ordered,
                    created_at=joined_at, label="witnesses")
    returned = engine.send(payload, int(join_node), int(cloud_node), joined_at,
                           snf=snf, phase=PHASE_RETURN, deadline=deadline)
    if returned is None:
        result.failure = FAIL_RETURN_TIMEOUT
        return result
    result.witnesses = ordered
    result.first_at = int(returned)
    result.complete_at = int(returned)
    return result
