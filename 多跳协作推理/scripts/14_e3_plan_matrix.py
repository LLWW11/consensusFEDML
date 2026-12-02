# -*- coding: utf-8 -*-
"""14_e3_plan_matrix.py — E3：真实网络轨迹上的五计划对比（逐题隔离）。

固定同一份 Metro 轨迹（util=0.6，20 个 epoch 快照），每个快照配同一 epoch 的
逐轮参与掩码，比较五个计划的交付率、宏召回、逐题字节与消息数。
所有计划共用同一批查询与同一截止集合，构成配对比较。
"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "多跳协作推理"))

from mhcr.runner import (build_engine, load_bundle, run_isolated, snapshot_paths,
                         stratified_sample)
from mhcr import metrics

OUT = ROOT / "多跳协作推理" / "results" / "p5"
OUT.mkdir(parents=True, exist_ok=True)

PLANS = ["both_sides", "semi_join", "adaptive", "no_plan", "full_broadcast"]
DEADLINES = [150, 300, 459, 700]
EPOCH_LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20

bundle = load_bundle()
sample, _ = stratified_sample(bundle["queries"], per_stratum=40)
snaps = snapshot_paths(util=0.6)[:EPOCH_LIMIT]
print("E3 sample=%d snapshots=%d" % (len(sample), len(snaps)), flush=True)

rows = []
t0 = time.time()
for snap in snaps:
    engine = build_engine(bundle, snap["path"], max_hops=12, join_cost=1, extend=24)
    record = bundle["rounds"][snap["epoch"] - 1]
    online_clients = set(); online_edges = set()
    for group_id, members in (record["groups"] or {}).items():
        members = [int(c) for c in members]
        if members:
            online_edges.add(int(group_id)); online_clients.update(members)
    for plan in PLANS:
        for deadline in DEADLINES:
            isolated = run_isolated(
                engine, sample, plan=plan, release_time=1, deadline=deadline,
                active_clients=frozenset(online_clients),
                active_edges=frozenset(online_edges), snf=True, join_at="edge")
            stat = metrics.evaluate_per_query(isolated)
            rows.append({"epoch": snap["epoch"], "util": snap["util"], "plan": plan,
                         "deadline": deadline,
                         "online_clients": len(online_clients),
                         "online_edges": len(online_edges),
                         "complete": stat["complete_set_rate"],
                         "recall": stat["witness_macro_recall"],
                         "any": stat["any_delivered_rate"],
                         "precision": stat["witness_macro_precision"],
                         "bytes": stat["bytes_mean"], "messages": stat["messages_mean"],
                         "first_p50": stat["first_at_p50"],
                         "failures": stat["failures"]})
    print("E3 epoch=%02d online=%d/%d elapsed=%.1fs"
          % (snap["epoch"], len(online_clients), len(online_edges), time.time()-t0), flush=True)

summary = []
for plan in PLANS:
    for deadline in DEADLINES:
        subset = [r for r in rows if r["plan"] == plan and r["deadline"] == deadline]
        row = {"plan": plan, "deadline": deadline, "epochs": len(subset),
               "complete_mean": sum(r["complete"] for r in subset) / len(subset),
               "recall_mean": sum(r["recall"] for r in subset) / len(subset),
               "any_mean": sum(r["any"] for r in subset) / len(subset),
               "bytes_mean": sum(r["bytes"] for r in subset) / len(subset),
               "messages_mean": sum(r["messages"] for r in subset) / len(subset)}
        summary.append(row)
        print("E3 %-14s dl=%-4d complete=%.4f recall=%.4f any=%.4f bytes/q=%.0f msgs/q=%.1f"
              % (plan, deadline, row["complete_mean"], row["recall_mean"],
                 row["any_mean"], row["bytes_mean"], row["messages_mean"]), flush=True)

with open(str(OUT / "14_e3_plan_matrix.json"), "w", encoding="utf-8") as handle:
    json.dump({"sample": len(sample), "snapshots": len(snaps), "plans": PLANS,
               "deadlines": DEADLINES, "raw_rows": len(rows), "summary": summary,
               "elapsed_s": round(time.time()-t0, 1)},
              handle, ensure_ascii=False, indent=2, sort_keys=True)
print("E3 DONE %.1fs" % (time.time()-t0), flush=True)
