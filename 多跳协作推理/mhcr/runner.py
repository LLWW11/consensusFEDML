# -*- coding: utf-8 -*-
"""mhcr.runner：实验共享装配（一次装配，多次回放）。"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .event.engine import Engine
from .event.link import load_snapshot, extend_snapshot
from .graph import load_cached_graph, load_round_groups, DEFAULT_SCHEDULE
from .plans import run_plan
from .queries import load_queries
from .splits import stratum

DATA = Path(__file__).resolve().parent.parent / "data"
QUERY_FILE = DATA / "queries" / "form2_queries.jsonl"
CACHE_FILE = DATA / "queries" / "client_edges.json"
SUMMARY_FILE = DATA / "queries" / "form2_summary.json"
SNAPSHOT_DIR = DATA / "snapshots"

# 与 MATLAB / V5 一致的物理映射：云 = 18，客户端槽位按 1..38 去掉云后升序。
CLOUD = 18
ROLE_NODES = tuple(sorted(n for n in range(1, 39) if n != CLOUD))

# 字节预算校准：证据批次 = 24 + 8 × 候选条数。FB15k-237 上 deg_out(A) 均值 62.7、
# deg_in(X) 均值 566，单批可达数 KB。若 bytes_per_slot 取 64 KiB，一条链路一整窗
# 能装下上百个查询，"链路容量"就不再是约束轴（util/截止都失去意义）。
# 取 1 KiB/槽：118 条有向链路 × 5 波长 × 1 KiB ≈ 590 KiB/窗，
# 与"每轮几十条查询、每查询数 KB 证据"的规模匹配，util 才真正决定能装下多少。
DEFAULT_BYTES_PER_SLOT = 1024


def load_bundle():
    """装一次：查询表、客户端边、常驻边缘组、逐轮参与掩码。"""
    summary = json.load(open(str(SUMMARY_FILE), encoding="utf-8"))
    groups = {int(k): sorted(int(c) for c in v) for k, v in summary["group_members"].items()}
    queries = load_queries(QUERY_FILE)
    graph = load_cached_graph(CACHE_FILE)
    rounds = load_round_groups(Path(__file__).resolve().parent.parent.parent / DEFAULT_SCHEDULE)
    edge_nodes = {int(k): int(v) for k, v in (rounds[0]["edge_node_ids"] or {}).items()}
    # 缓存图必须带上边缘组映射，否则 graph.group_of() 全为 -1，
    # 真实索引候选会被当成"不在任何边缘组"而全部丢弃（曾导致 E2 全零）。
    from .graph import home_group_map
    graph.set_group_map(home_group_map(rounds), source="home_majority|rounds=%d" % len(rounds))
    node_of_client = {index: node for index, node in enumerate(ROLE_NODES)}
    return {
        "summary": summary, "queries": queries, "graph": graph, "rounds": rounds,
        "groups": groups, "edge_nodes": edge_nodes, "node_of_client": node_of_client,
    }


def build_engine(bundle, snapshot_path, bytes_per_slot=DEFAULT_BYTES_PER_SLOT,
                 max_hops=12, join_cost=1, extend=0):
    snapshot = load_snapshot(snapshot_path, bytes_per_slot=bytes_per_slot)
    if extend:
        snapshot = extend_snapshot(snapshot, extra_windows=int(extend),
                                   step=snapshot.duration)
    engine = Engine(snapshot, bundle["graph"], bytes_per_slot=bytes_per_slot,
                    max_hops=max_hops, join_cost=join_cost, cloud_node=CLOUD)
    engine.attach(bundle["groups"], node_of_client=bundle["node_of_client"],
                  node_of_edge=bundle["edge_nodes"])
    return engine


def active_from_round(round_record, groups):
    """把某一轮的参与名单转成 (在线客户端, 在线边缘组)。"""
    online_clients = set()
    online_edges = set()
    for group_id, members in (round_record.get("groups") or {}).items():
        members = [int(c) for c in members]
        if not members:
            continue
        online_edges.add(int(group_id))
        online_clients.update(members)
    # 该轮未被任何组覆盖的客户端视为离线
    return frozenset(online_clients), frozenset(online_edges)


def run_isolated(engine, queries, plan="both_sides", release_time=1, deadline=None,
                 active_clients=None, active_edges=None, snf=True, join_at="edge",
                 candidate_budget=None, pushdown_budget=None,
                 candidate_source="index"):
    """逐题隔离执行：每题开始前清空链路账本，只测这一题自己的成本与时延。

    这是论文的主口径：一条查询的协作执行是独立事务，网络在题内共享、题间不共享。
    多题并发争抢链路是另一个问题（见 E5 的并发因子），不应混进主表的交付率里。
    """
    per_query = []
    for query in queries:
        engine.reset_traffic()
        result = run_plan(
            engine, query, release_time=release_time, deadline=deadline,
            cloud_node=CLOUD, active_clients=active_clients,
            active_edges=active_edges, snf=snf, plan=plan, join_at=join_at,
            candidate_budget=candidate_budget, pushdown_budget=pushdown_budget,
            candidate_source=candidate_source)
        ledger = engine.ledger.snapshot()
        gold_set = [(int(w["r1"]), int(w["B"]), int(w["r2"])) for w in query["witnesses"]]
        per_query.append({
            "qid": query["qid"], "gold": len(query["witnesses"]),
            "gold_witnesses": gold_set,
            "delivered": result.delivered, "failure": result.failure,
            "first_at": result.first_at, "complete_at": result.complete_at,
            "bytes": ledger["bytes_total"], "messages": ledger["messages"],
            "hops": ledger["hops_total"],
            "left_candidates": result.left_candidates,
            "right_candidates": result.right_candidates,
            "witnesses": result.witnesses,
        })
    return per_query


def run_batch(engine, queries, plan="both_sides", release_time=1, deadline=None,
              active_clients=None, active_edges=None, snf=True, join_at="edge",
              candidate_budget=None, pushdown_budget=None, reset=True):
    """在给定引擎上跑一批查询，返回 (results, ledger)。"""
    if reset:
        engine.reset_traffic()
    results = {}
    for query in queries:
        results[query["qid"]] = run_plan(
            engine, query, release_time=release_time, deadline=deadline,
            cloud_node=CLOUD, active_clients=active_clients,
            active_edges=active_edges, snf=snf, plan=plan, join_at=join_at,
            candidate_budget=candidate_budget, pushdown_budget=pushdown_budget)
    return results, engine.ledger.snapshot()


def stratified_sample(queries, per_stratum=60, seed=20261130):
    """按 (依赖, 冗余) 分层等量抽样，返回抽样集与池大小。"""
    from .splits import balanced_sample
    answered = [q for q in queries if q["witness_count"] > 0]
    quotas = {}
    counts = Counter(stratum(q) for q in answered)
    for name, size in counts.items():
        quotas[name] = min(per_stratum, size)
    quotas["*"] = 0
    return balanced_sample(answered, quotas, seed=seed, key=stratum)


def snapshot_paths(util=None, epochs=None):
    """列举快照文件（可按 util / epoch 过滤）。"""
    items = []
    for path in sorted(SNAPSHOT_DIR.glob("Metro_u*_epoch*_seed*.json")):
        name = path.stem   # Metro_u06_epoch001_seed20260711
        parts = name.split("_")
        file_util = int(parts[1][1:]) / 10.0
        file_epoch = int(parts[2].replace("epoch", ""))
        if util is not None and abs(file_util - float(util)) > 1e-9:
            continue
        if epochs is not None and file_epoch not in epochs:
            continue
        items.append({"path": path, "util": file_util, "epoch": file_epoch,
                      "seed": int(parts[3].replace("seed", ""))})
    return items
