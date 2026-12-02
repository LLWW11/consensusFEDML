# -*- coding: utf-8 -*-
"""10_build_queries.py — P1：重建形态二查询集 W_q*（严格两跳、A!=X、端点去重）。

输出：
  data/queries/form2_queries.jsonl   逐查询见证全集 + 持有者 + 边缘组
  data/queries/form2_summary.json    规模/分层/可答性摘要

只读 V5 分片与调度，不训练。
"""
import json, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "多跳协作推理"))

from mhcr.graph import (load_v5_snapshot, load_round_groups, home_group_map,
                        save_client_edges, DEFAULT_SCHEDULE)
from mhcr.queries import build_queries, write_queries
from mhcr import splits

OUT = ROOT / "多跳协作推理" / "data" / "queries"
OUT.mkdir(parents=True, exist_ok=True)

t0 = time.time()
graph, dataset, federated = load_v5_snapshot(ROOT, seed=42, client_count=37)
print("P1 snapshot %.1fs entities=%d relations=%d train=%d test=%d clients=%d partition_hash=%s"
      % (time.time()-t0, graph.num_entities, graph.num_relations,
         len(graph.train_triples), len(graph.test_triples), graph.client_count,
         graph.partition_hash), flush=True)

rounds = load_round_groups(ROOT / DEFAULT_SCHEDULE)
home = home_group_map(rounds)
graph.set_group_map(home, source="home_majority|rounds=%d" % len(rounds))
print("P1 groups=%s clients_mapped=%d"
      % ({g: len(cs) for g, cs in sorted(graph.group_to_clients.items())}, len(home)), flush=True)

save_client_edges(OUT / "client_edges.json", graph)
print("P1 cached client edges -> client_edges.json", flush=True)

queries = build_queries(graph, graph.test_triples,
                        progress=lambda n, s: print("  built=%d scanned=%d" % (n, s), flush=True))
print("P1 queries=%d %.1fs" % (len(queries), time.time()-t0), flush=True)

summary = splits.summarize(queries)
answered = [q for q in queries if q["witness_count"] > 0]
summary.update({
    "graph_version": graph.version,
    "partition_hash": graph.partition_hash,
    "group_source": graph.group_source,
    "groups": {str(g): len(cs) for g, cs in sorted(graph.group_to_clients.items())},
    "group_members": {str(g): cs for g, cs in sorted(graph.group_to_clients.items())},
    "answered_queries": len(answered),
    "answered_fraction": (float(len(answered)) / len(queries)) if queries else 0.0,
    "witness_count_p50": sorted(q["witness_count"] for q in queries)[len(queries)//2] if queries else 0,
    "witness_count_max": max((q["witness_count"] for q in queries), default=0),
    "deg_out_A_mean": (sum(q["deg_out_A"] for q in queries) / float(len(queries))) if queries else 0.0,
    "deg_in_X_mean": (sum(q["deg_in_X"] for q in queries) / float(len(queries))) if queries else 0.0,
    "elapsed_s": round(time.time()-t0, 1),
})

write_queries(OUT / "form2_queries.jsonl", queries)
with open(str(OUT / "form2_summary.json"), "w", encoding="utf-8") as handle:
    json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)

print("P1 SUMMARY " + json.dumps({k: v for k, v in summary.items()
                                  if k not in ("group_members",)}, ensure_ascii=False, sort_keys=True), flush=True)
