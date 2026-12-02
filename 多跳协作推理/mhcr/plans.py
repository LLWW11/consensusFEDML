# -*- coding: utf-8 -*-
"""mhcr.plans：三类执行计划。

设计文档 §3 的三类计划 + 两个对照：
  both_sides   双侧并行：两侧同时派发，各自上行到同一汇合点；
  semi_join    固定方向半连接：先取一侧，把 B 集合下推给另一侧，只有命中者回传；
  adaptive     按窗口选择：看两侧证据的最早可送达时刻，先送能先到的一侧；
  对照组：
  full_broadcast  全组广播（所有边缘组都收请求），用于消息量下界对照；
  no_plan         不做计划 = 两侧都发但汇合点固定在云（最朴素的上行）。
"""

from __future__ import annotations

from .event.message import Batch
from .protocol import (
    FAIL_CANDIDATE_TRIM, FAIL_JOIN_TIMEOUT, FAIL_NO_COMPLEMENTARY,
    FAIL_NOT_DISPATCHED, FAIL_REQUEST_LOST, FAIL_RETURN_TIMEOUT,
    PHASE_DISPATCH, PHASE_LOCATE, PHASE_RETURN, RunResult,
    _choose_join, _group_by, real_candidates, side_rows,
)


def _pick_rows(engine, query, side, active_clients, active_edges, candidate_source):
    """候选来源：'index' = 真实本地索引（默认，协议真实成本）；'witness' = 只取见证（上界）。

    'index' 会走 engine.row_cache：一条查询的完整候选只算一次（含 A 的全部出边与
    X 的全部入边，可达数千条），之后每个 (快照, 轮次, 截止, 计划) 组合只做掩码过滤。
    这是 E2–E6 能跑满矩阵的前提；不做缓存则每组配置都要重扫全索引。
    """
    if candidate_source == "witness":
        return side_rows(query, side, active_clients, active_edges)
    qid = query["qid"]
    cached = engine.row_cache.get(qid)
    if cached is None:
        cached = (real_candidates(engine.graph, query, "left",
                                  frozenset(engine.client_to_edge.keys()),
                                  frozenset(engine.edges.keys())),
                  real_candidates(engine.graph, query, "right",
                                  frozenset(engine.client_to_edge.keys()),
                                  frozenset(engine.edges.keys())))
        engine.row_cache[qid] = cached
    rows = cached[0] if side == "left" else cached[1]
    return [row for row in rows
            if row[2] in active_clients and row[3] in active_edges]

PLAN_NAMES = ("both_sides", "semi_join", "adaptive", "full_broadcast", "no_plan")


def _dispatch_side(engine, query, rows, groups, contacted, join_node, release_time,
                   deadline, snf, phase=PHASE_DISPATCH):
    """把一侧的分组候选送到汇合点，返回 [(group, arrival, rows)]。"""
    arrived = []
    for group_id, group_rows in sorted(_group_by(rows).items()):
        if group_id not in contacted:
            continue
        edge = engine.edges.get(int(group_id))
        if not edge or not edge.clients:
            continue
        start = contacted[int(group_id)]
        items = [(row[0], row[1]) for row in group_rows]
        source_node = engine.edge_node(int(group_id))
        batch = Batch(query["qid"], "evidence", source_node, items,
                      created_at=start, label="evidence")
        got = engine.send(batch, source_node, int(join_node), start,
                          snf=snf, phase=phase, deadline=deadline)
        if got is not None:
            arrived.append((int(group_id), int(got), group_rows))
    return arrived


def _join(left_arrived, right_arrived, join_cost):
    left_index = {}
    for _group, _at, rows in left_arrived:
        for (relation, middle, _client, _group_id) in rows:
            left_index.setdefault(int(middle), set()).add(int(relation))
    right_index = {}
    for _group, _at, rows in right_arrived:
        for (relation, middle, _client, _group_id) in rows:
            right_index.setdefault(int(middle), set()).add(int(relation))
    found = set()
    for middle in set(left_index.keys()) & set(right_index.keys()):
        for relation_left in left_index[middle]:
            for relation_right in right_index[middle]:
                found.add((relation_left, int(middle), relation_right))
    if not found:
        return [], None
    latest = max([item[1] for item in left_arrived + right_arrived]) + int(join_cost)
    return sorted(found), latest


def _locate(engine, query, targets, release_time, deadline, snf, cloud_node, result):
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
    return contacted


def _finish(engine, query, found, joined_at, join_node, deadline, snf, cloud_node, result):
    if joined_at is not None and deadline is not None and joined_at > int(deadline):
        result.failure = FAIL_JOIN_TIMEOUT
        return result
    payload = Batch(query["qid"], PHASE_RETURN, int(join_node), found,
                    created_at=joined_at, label="witnesses")
    returned = engine.send(payload, int(join_node), int(cloud_node), joined_at,
                           snf=snf, phase=PHASE_RETURN, deadline=deadline)
    if returned is None:
        result.failure = FAIL_RETURN_TIMEOUT
        return result
    result.witnesses = list(found)
    result.joined_at = None if joined_at is None else int(joined_at)
    result.first_at = int(returned)
    result.complete_at = int(returned)
    return result


def run_plan(engine, query, release_time, deadline, cloud_node, active_clients,
             active_edges=None, snf=True, plan="both_sides", join_at="edge",
             candidate_budget=None, pushdown_budget=None, candidate_source="index"):
    """按指定计划执行一条查询。

    candidate_source='index'（默认）：客户端返回**全部**本地一跳事实，
      消息量与丢失概率是真实成本，是论文要报的口径；
    candidate_source='witness'：只返回恰好在见证路径上的事实，
      相当于已知答案的上界对照，仅用于分离"协议开销"与"候选规模"两个因素。
    """
    result = RunResult(query["qid"])
    active_clients = frozenset(int(c) for c in active_clients)
    active_edges = (frozenset(int(e) for e in active_edges)
                    if active_edges is not None else frozenset(engine.edges.keys()))
    deadline = None if deadline is None else int(deadline)

    left = _pick_rows(engine, query, "left", active_clients, active_edges,
                      candidate_source)
    right = _pick_rows(engine, query, "right", active_clients, active_edges,
                       candidate_source)
    result.left_candidates = len(left)
    result.right_candidates = len(right)
    if not left and not right:
        result.failure = FAIL_NOT_DISPATCHED
        return result

    if plan == "semi_join":
        # 固定方向半连接：先只取左侧（出度通常远小于入度），把 B 集合下推给右侧
        if not left:
            result.failure = FAIL_NO_COMPLEMENTARY
            return result
        left = _cap(left, candidate_budget, result)
        groups_left = sorted({row[3] for row in left})
        contacted = _locate(engine, query, groups_left, release_time, deadline, snf,
                            cloud_node, result)
        if not contacted:
            result.failure = FAIL_REQUEST_LOST
            return result
        join_node = _choose_join(engine, join_at, groups_left, [], cloud_node)
        arrived_left = _dispatch_side(engine, query, left, groups_left, contacted,
                                      join_node, release_time, deadline, snf)
        if not arrived_left:
            result.failure = FAIL_REQUEST_LOST
            return result
        push_set = set()
        for _group, _at, rows in arrived_left:
            for (_relation, middle, _client, _group_id) in rows:
                push_set.add(int(middle))
        if pushdown_budget is not None and len(push_set) > int(pushdown_budget):
            push_set = set(sorted(push_set)[:int(pushdown_budget)])
            result.trimmed = True
        right = [row for row in right if int(row[1]) in push_set]
        result.right_candidates = len(right)
        if not right:
            result.failure = FAIL_NO_COMPLEMENTARY
            return result
        groups_right = sorted({row[3] for row in right})
        contacted_right = _locate(engine, query, groups_right,
                                  max([item[1] for item in arrived_left]),
                                  deadline, snf, cloud_node, result)
        arrived_right = _dispatch_side(engine, query, right, groups_right,
                                       contacted_right, join_node,
                                       max([item[1] for item in arrived_left]),
                                       deadline, snf)
        if not arrived_right:
            result.failure = FAIL_REQUEST_LOST
            return result
        found, joined_at = _join(arrived_left, arrived_right, engine.join_cost)
        if not found:
            result.failure = FAIL_NO_COMPLEMENTARY
            return result
        return _finish(engine, query, found, joined_at, join_node, deadline, snf,
                       cloud_node, result)

    if plan == "adaptive":
        # 按窗口选择：先算两侧证据的最早可达，先到的一侧先送，另一侧并行但后发
        left = _cap(left, candidate_budget, result)
        right = _cap(right, candidate_budget, result)
        if not left or not right:
            result.failure = FAIL_NO_COMPLEMENTARY
            return result
        groups_left = sorted({row[3] for row in left})
        groups_right = sorted({row[3] for row in right})
        targets = sorted(set(groups_left) | set(groups_right))
        contacted = _locate(engine, query, targets, release_time, deadline, snf,
                            cloud_node, result)
        if not contacted:
            result.failure = FAIL_REQUEST_LOST
            return result
        join_node = _choose_join(engine, join_at, groups_left, groups_right, cloud_node)
        probe_left = engine.downstream_time(engine.edge_node(groups_left[0]),
                                            int(join_node),
                                            contacted.get(groups_left[0], release_time),
                                            snf=snf)
        probe_right = engine.downstream_time(engine.edge_node(groups_right[0]),
                                             int(join_node),
                                             contacted.get(groups_right[0], release_time),
                                             snf=snf)
        first, second = (left, right) if (probe_left or 0) <= (probe_right or 0) else (right, left)
        first_groups, second_groups = ((groups_left, groups_right)
                                       if first is left else (groups_right, groups_left))
        arrived_first = _dispatch_side(engine, query, first, first_groups, contacted,
                                       join_node, release_time, deadline, snf)
        if not arrived_first:
            result.failure = FAIL_REQUEST_LOST
            return result
        second_start = max([item[1] for item in arrived_first]) if arrived_first else release_time
        arrived_second = _dispatch_side(engine, query, second, second_groups, contacted,
                                        join_node, second_start, deadline, snf)
        if not arrived_second:
            result.failure = FAIL_NO_COMPLEMENTARY
            return result
        if first is left:
            found, joined_at = _join(arrived_first, arrived_second, engine.join_cost)
        else:
            found, joined_at = _join(arrived_second, arrived_first, engine.join_cost)
        if not found:
            result.failure = FAIL_NO_COMPLEMENTARY
            return result
        return _finish(engine, query, found, joined_at, join_node, deadline, snf,
                       cloud_node, result)

    # both_sides / full_broadcast / no_plan
    left = _cap(left, candidate_budget, result)
    right = _cap(right, candidate_budget, result)
    if not left or not right:
        result.failure = FAIL_NO_COMPLEMENTARY
        return result
    groups_left = sorted({row[3] for row in left})
    groups_right = sorted({row[3] for row in right})
    if plan == "full_broadcast":
        targets = sorted(active_edges)
    else:
        targets = sorted(set(groups_left) | set(groups_right))
    contacted = _locate(engine, query, targets, release_time, deadline, snf,
                        cloud_node, result)
    if not contacted:
        result.failure = FAIL_REQUEST_LOST
        return result
    join_node = _choose_join(engine, "cloud" if plan == "no_plan" else join_at,
                             groups_left, groups_right, cloud_node)
    arrived_left = _dispatch_side(engine, query, left, groups_left, contacted,
                                  join_node, release_time, deadline, snf)
    arrived_right = _dispatch_side(engine, query, right, groups_right, contacted,
                                   join_node, release_time, deadline, snf)
    if not arrived_left and not arrived_right:
        result.failure = FAIL_REQUEST_LOST
        return result
    if not arrived_left or not arrived_right:
        result.failure = FAIL_NO_COMPLEMENTARY
        return result
    found, joined_at = _join(arrived_left, arrived_right, engine.join_cost)
    if not found:
        result.failure = FAIL_CANDIDATE_TRIM if result.trimmed else FAIL_NO_COMPLEMENTARY
        return result
    return _finish(engine, query, found, joined_at, join_node, deadline, snf,
                   cloud_node, result)


def _cap(rows, budget, result):
    if budget is None or len(rows) <= int(budget):
        return rows
    result.trimmed = True
    return rows[:int(budget)]
