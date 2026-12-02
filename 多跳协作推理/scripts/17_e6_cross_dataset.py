# -*- coding: utf-8 -*-
"""17_e6_cross_dataset.py — E6：跨数据集（WN18RR）复现。

要点：WN18RR 出度均值仅 2.19（FB15k-237 是 62.7），几乎无冗余见证。
若结论在 WN18RR 上方向相同但幅度不同，说明主张依赖"见证冗余度"这一可解释变量，
而不是 FB15k-237 的偶然结构。
"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "多跳协作推理"))
sys.path.insert(0, str(ROOT))

from HFLSnF_KG_v5.tasks.kge.data import load_wn18rr
from HFLSnF_KG_v5.tasks.kge.graph_semantic_partition import (
    partition_train_triples_by_semantic_domain_graph_local,
)
from mhcr.graph import GraphSnapshot
from mhcr.queries import build_queries
from mhcr.splits import summarize, balanced_sample, stratum
from mhcr.event.link import load_snapshot, extend_snapshot
from mhcr.event.engine import Engine
from mhcr.runner import run_isolated
from mhcr import metrics

OUT = ROOT / "多跳协作推理" / "results" / "p5"
OUT.mkdir(parents=True, exist_ok=True)

CLIENT_COUNT = 37
SEED = 42
t0 = time.time()
dataset = load_wn18rr(ROOT / "HFLSnF_KG_v5" / "data" / "wn18rr")
print("E6 wn18rr entities=%d relations=%d train=%d test=%d"
      % (dataset.num_entities, dataset.num_relations,
         len(dataset.train_triples), len(dataset.test_triples)), flush=True)

federated = partition_train_triples_by_semantic_domain_graph_local(
    dataset, client_count=CLIENT_COUNT, seed=SEED)
edge_owner = {}
for client_index, part in enumerate(federated.partitions):
    for (h, r, t) in part.train_triples.tolist():
        edge_owner[(int(h), int(r), int(t))] = int(client_index)
graph = GraphSnapshot("wn18rr|v5-semantic|seed%d" % SEED, dataset.num_entities,
                      dataset.num_relations, dataset.train_triples.tolist(),
                      dataset.test_triples.tolist(), edge_owner, CLIENT_COUNT)
graph.partition_hash = str(getattr(federated, "partition_hash", ""))
print("E6 partition_hash=%s elapsed=%.1fs" % (graph.partition_hash, time.time() - t0), flush=True)

# WN18RR 只有 11 个关系，用关系多数票构造 6 个边缘组（与 Metro 的组数对齐）
from collections import defaultdict, Counter
relation_votes = defaultdict(Counter)
for client, edges in graph.client_edges.items():
    for (_h, relation, _t) in edges:
        relation_votes[int(client)][int(relation)] += 1
dominant = {c: votes.most_common(1)[0][0] for c, votes in relation_votes.items() if votes}
ordered = sorted(dominant, key=lambda c: (dominant[c], c))
groups = {g: [] for g in range(6)}
for index, client in enumerate(ordered):
    groups[index % 6].append(int(client))
for client in range(CLIENT_COUNT):
    if client not in dominant:
        groups[0].append(int(client))
groups = {g: sorted(v) for g, v in groups.items() if v}
graph.set_group_map({c: g for g, cs in groups.items() for c in cs}, groups,
                    source="wn18rr_relation_majority")
print("E6 groups=%s" % json.dumps({str(g): len(v) for g, v in sorted(groups.items())}), flush=True)

queries = build_queries(graph, graph.test_triples)
stat_all = summarize(queries)
answered = [q for q in queries if q["witness_count"] > 0]
print("E6 queries=%d answered=%d frac=%.4f witness_mean=%.2f"
      % (len(queries), len(answered), len(answered) / float(len(queries)),
         stat_all["witness_mean"]), flush=True)

quotas = {}
counts = Counter(stratum(q) for q in answered)
for name, size in counts.items():
    quotas[name] = min(60, size)
quotas["*"] = 0
sample, pool = balanced_sample(answered, quotas, seed=20261130, key=stratum)
print("E6 sample=%d pool=%s" % (len(sample), json.dumps(pool["pool_sizes"], sort_keys=True)), flush=True)

raw = load_snapshot(ROOT / "多跳协作推理" / "data" / "snapshots" / "Metro_u06_epoch001_seed20260711.json")
snapshot = extend_snapshot(raw, extra_windows=24)
node_of_client = {i: n for i, n in enumerate(sorted(n for n in range(1, 39) if n != 18))}
edge_nodes = {g: node_of_client[members[0]] for g, members in sorted(groups.items())}
engine = Engine(snapshot, graph, bytes_per_slot=1024, max_hops=12, join_cost=1, cloud_node=18)
engine.attach(groups, node_of_client=node_of_client, node_of_edge=edge_nodes)

active_clients = frozenset(c for cs in groups.values() for c in cs)
active_edges = frozenset(groups.keys())
summary = []
for plan in ("both_sides", "semi_join", "adaptive", "full_broadcast"):
    for deadline in (150, 300, 459, 700):
        isolated = run_isolated(
            engine, sample, plan=plan, release_time=1, deadline=deadline,
            active_clients=active_clients, active_edges=active_edges,
            snf=True, join_at="edge")
        stat = metrics.evaluate_per_query(isolated)
        row = {"plan": plan, "deadline": deadline,
               "complete": stat["complete_set_rate"],
               "recall": stat["witness_macro_recall"],
               "any": stat["any_delivered_rate"],
               "bytes": stat["bytes_mean"],
               "messages": stat["messages_mean"],
               "failures": stat["failures"]}
        summary.append(row)
        print("E6 %-14s dl=%-4d complete=%.4f recall=%.4f any=%.4f bytes/q=%.0f msgs/q=%.1f"
              % (plan, deadline, row["complete"], row["recall"], row["any"],
                 row["bytes"], row["messages"]), flush=True)

with open(str(OUT / "17_e6_cross_dataset.json"), "w", encoding="utf-8") as handle:
    json.dump({"dataset": "wn18rr", "entities": graph.num_entities,
               "relations": graph.num_relations, "queries": len(queries),
               "answered": len(answered), "stats": stat_all,
               "sample": len(sample), "groups": {str(g): v for g, v in sorted(groups.items())},
               "summary": summary, "elapsed_s": round(time.time()-t0, 1)},
              handle, ensure_ascii=False, indent=2, sort_keys=True)
print("E6 DONE %.1fs" % (time.time() - t0), flush=True)
