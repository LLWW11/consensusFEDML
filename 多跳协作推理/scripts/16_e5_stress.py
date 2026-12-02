# -*- coding: utf-8 -*-
"""16_e5_stress.py — E5：三层敏感性 + 并发对照（隔离口径为主）。

S1 容量敏感性：bytes_per_slot ∈ {512, 1024, 2048}
S2 连接开销敏感性：join_cost d_J ∈ {1, 20, 100}
S3 并发对照：逐题隔离（主口径）vs 整批共享网络（争抢口径）
每层只动一个因子，其余保持基线。
"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "多跳协作推理"))

from mhcr.runner import (build_engine, load_bundle, run_batch, run_isolated,
                         snapshot_paths, stratified_sample)
from mhcr import metrics

OUT = ROOT / "多跳协作推理" / "results" / "p5"
OUT.mkdir(parents=True, exist_ok=True)

DEADLINE = 459
BPS = [512, 1024, 2048]
JOIN_COSTS = [1, 20, 100]
EPOCH_LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 6

bundle = load_bundle()
sample, _ = stratified_sample(bundle["queries"], per_stratum=40)
snaps = snapshot_paths(util=0.6)[:EPOCH_LIMIT]
print("E5 sample=%d snapshots=%d deadline=%d" % (len(sample), len(snaps), DEADLINE), flush=True)

rows = []
t0 = time.time()
for snap in snaps:
    record = bundle["rounds"][snap["epoch"] - 1]
    online_clients = set(); online_edges = set()
    for group_id, members in (record["groups"] or {}).items():
        members = [int(c) for c in members]
        if members:
            online_edges.add(int(group_id)); online_clients.update(members)
    ac = frozenset(online_clients)
    ae = frozenset(online_edges)
    for bps in BPS:
        for join_cost in JOIN_COSTS:
            engine = build_engine(bundle, snap["path"], bytes_per_slot=bps,
                                  join_cost=join_cost, extend=24)
            isolated = run_isolated(engine, sample, plan="both_sides", release_time=1,
                                    deadline=DEADLINE, active_clients=ac, active_edges=ae,
                                    snf=True, join_at="edge")
            stat = metrics.evaluate_per_query(isolated)
            rows.append({"epoch": snap["epoch"], "bytes_per_slot": bps,
                         "join_cost": join_cost, "mode": "isolated", "plan": "both_sides",
                         "complete": stat["complete_set_rate"],
                         "recall": stat["witness_macro_recall"],
                         "bytes": stat["bytes_mean"], "messages": stat["messages_mean"]})
    # 并发对照：整批共享网络（同一 bps/dJ 基线）
    engine = build_engine(bundle, snap["path"], bytes_per_slot=1024, join_cost=1, extend=24)
    for plan in ("both_sides", "full_broadcast"):
        results, ledger = run_batch(engine, sample, plan=plan, release_time=1,
                                    deadline=DEADLINE, active_clients=ac,
                                    active_edges=ae, snf=True, join_at="edge")
        stat = metrics.evaluate(sample, results, ledger=ledger)
        rows.append({"epoch": snap["epoch"], "bytes_per_slot": 1024, "join_cost": 1,
                     "mode": "shared_network", "plan": plan,
                     "complete": stat["complete_set_rate"],
                     "recall": stat["witness_macro_recall"],
                     "bytes": ledger["bytes_total"],
                     "messages": ledger["messages"]})
    print("E5 epoch=%02d elapsed=%.1fs" % (snap["epoch"], time.time()-t0), flush=True)

summary = []
for mode, plan in (("isolated", "both_sides"), ("shared_network", "both_sides"),
                   ("shared_network", "full_broadcast")):
    for bps in BPS:
        for join_cost in JOIN_COSTS:
            subset = [r for r in rows if r["mode"] == mode and r["plan"] == plan
                      and r["bytes_per_slot"] == bps and r["join_cost"] == join_cost]
            if not subset:
                continue
            row = {"mode": mode, "plan": plan, "bytes_per_slot": bps,
                   "join_cost": join_cost, "epochs": len(subset),
                   "complete_mean": sum(r["complete"] for r in subset)/len(subset),
                   "recall_mean": sum(r["recall"] for r in subset)/len(subset),
                   "bytes_mean": sum(r["bytes"] for r in subset)/len(subset)}
            summary.append(row)
            print("E5 %-14s %-14s bps=%-5d dJ=%-4d complete=%.4f recall=%.4f bytes=%.0f"
                  % (mode, plan, bps, join_cost, row["complete_mean"],
                     row["recall_mean"], row["bytes_mean"]), flush=True)

with open(str(OUT / "16_e5_stress.json"), "w", encoding="utf-8") as handle:
    json.dump({"sample": len(sample), "deadline": DEADLINE, "summary": summary,
               "elapsed_s": round(time.time()-t0, 1)}, handle,
              ensure_ascii=False, indent=2, sort_keys=True)
print("E5 DONE %.1fs" % (time.time()-t0), flush=True)
