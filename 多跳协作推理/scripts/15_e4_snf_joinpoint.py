# -*- coding: utf-8 -*-
"""15_e4_snf_joinpoint.py — E4：SnF 开/关 × 汇合点策略（逐题隔离）。

公平对照：同一物理轨迹、同一容量、同一源端等待规则、同一连接缓冲区，
**只移除中继跨窗口保留批次的能力**。
  factor A = snf(True/False)
  factor B = join_at('edge' 左侧边缘 / 'right_edge' 右侧边缘 / 'cloud' 两跳到云汇合)
"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "多跳协作推理"))

from mhcr.runner import build_engine, load_bundle, run_isolated, snapshot_paths, stratified_sample
from mhcr import metrics

OUT = ROOT / "多跳协作推理" / "results" / "p5"
OUT.mkdir(parents=True, exist_ok=True)

JOIN_POINTS = ["edge", "right_edge", "cloud"]
DEADLINES = [150, 300, 459, 700]
EPOCH_LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 10

bundle = load_bundle()
sample, _ = stratified_sample(bundle["queries"], per_stratum=40)
snaps = snapshot_paths(util=0.6)[:EPOCH_LIMIT]
print("E4 sample=%d snapshots=%d" % (len(sample), len(snaps)), flush=True)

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
    for snf in (True, False):
        for join_at in JOIN_POINTS:
            for deadline in DEADLINES:
                isolated = run_isolated(
                    engine, sample, plan="both_sides", release_time=1,
                    deadline=deadline, active_clients=frozenset(online_clients),
                    active_edges=frozenset(online_edges), snf=snf, join_at=join_at)
                stat = metrics.evaluate_per_query(isolated)
                rows.append({"epoch": snap["epoch"], "snf": snf, "join_at": join_at,
                             "deadline": deadline,
                             "complete": stat["complete_set_rate"],
                             "recall": stat["witness_macro_recall"],
                             "any": stat["any_delivered_rate"],
                             "bytes": stat["bytes_mean"],
                             "messages": stat["messages_mean"],
                             "hops": stat.get("hops_mean"),
                             "failures": stat["failures"]})
    print("E4 epoch=%02d elapsed=%.1fs" % (snap["epoch"], time.time()-t0), flush=True)

summary = []
for snf in (True, False):
    for join_at in JOIN_POINTS:
        for deadline in DEADLINES:
            subset = [r for r in rows if r["snf"] == snf and r["join_at"] == join_at
                      and r["deadline"] == deadline]
            row = {"snf": snf, "join_at": join_at, "deadline": deadline, "epochs": len(subset),
                   "complete_mean": sum(r["complete"] for r in subset) / len(subset),
                   "recall_mean": sum(r["recall"] for r in subset) / len(subset),
                   "any_mean": sum(r["any"] for r in subset) / len(subset),
                   "bytes_mean": sum(r["bytes"] for r in subset) / len(subset),
                   "messages_mean": sum(r["messages"] for r in subset) / len(subset)}
            summary.append(row)
            print("E4 snf=%-5s join=%-10s dl=%-4d complete=%.4f recall=%.4f any=%.4f bytes/q=%.0f"
                  % (snf, join_at, deadline, row["complete_mean"], row["recall_mean"],
                     row["any_mean"], row["bytes_mean"]), flush=True)

paired = []
for join_at in JOIN_POINTS:
    for deadline in DEADLINES:
        on = [r for r in summary if r["snf"] and r["join_at"] == join_at and r["deadline"] == deadline][0]
        off = [r for r in summary if not r["snf"] and r["join_at"] == join_at and r["deadline"] == deadline][0]
        paired.append({"join_at": join_at, "deadline": deadline,
                       "delta_complete": on["complete_mean"] - off["complete_mean"],
                       "delta_recall": on["recall_mean"] - off["recall_mean"],
                       "bytes_ratio": (on["bytes_mean"] / off["bytes_mean"]) if off["bytes_mean"] else None})
        print("E4 PAIRED join=%-10s dl=%-4d d_complete=%+.4f d_recall=%+.4f bytes_ratio=%s"
              % (join_at, deadline, paired[-1]["delta_complete"], paired[-1]["delta_recall"],
                 ("%.3f" % paired[-1]["bytes_ratio"]) if paired[-1]["bytes_ratio"] else "na"), flush=True)

with open(str(OUT / "15_e4_snf_joinpoint.json"), "w", encoding="utf-8") as handle:
    json.dump({"sample": len(sample), "rows": len(rows), "summary": summary,
               "paired": paired, "elapsed_s": round(time.time()-t0, 1)},
              handle, ensure_ascii=False, indent=2, sort_keys=True)
print("E4 DONE %.1fs" % (time.time()-t0), flush=True)
