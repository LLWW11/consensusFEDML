# -*- coding: utf-8 -*-
"""13_e2_round_masks.py — E2：重放 Metro 逐轮参与掩码。

回放单元 = (epoch 快照, 轮次 r)。用第 r 轮的 group_contributing_client_indexes
决定哪些客户端/边缘组在线，再在该 epoch 的链路轨迹上**逐题隔离**执行查询。

主口径（逐题隔离）：每题开始前清空链路账本，网络在题内共享、题间不共享。
对照口径（并发）：所有题共享同一段网络，用于观察资源争抢。
"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "多跳协作推理"))

from mhcr.runner import (build_engine, load_bundle, run_isolated, run_batch,
                         snapshot_paths, stratified_sample)
from mhcr import metrics

OUT = ROOT / "多跳协作推理" / "results" / "p5"
OUT.mkdir(parents=True, exist_ok=True)

DEADLINES = [150, 300, 459, 700]
PLANS = ["both_sides", "semi_join", "adaptive", "no_plan", "full_broadcast"]
ROUND_LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20

def _merge_failures(per_round):
    """把每轮的失败原因计数累加（同一计划 × 同一截止下的全部回放单元）。"""
    merged = {}
    for stat in per_round:
        for name, count in (stat.get("failures") or {}).items():
            merged[str(name)] = merged.get(str(name), 0) + int(count)
    return merged


bundle = load_bundle()
sample, pool = stratified_sample(bundle["queries"], per_stratum=40)
print("E2 sample=%d" % len(sample), flush=True)

snap = snapshot_paths(util=0.6, epochs={1})[0]
engine = build_engine(bundle, snap["path"], max_hops=12, join_cost=1, extend=24)
print("E2 snapshot=%s bps=%d horizon=%d" % (snap["path"].name, engine.bytes_per_slot,
                                            engine.snapshot.horizon()), flush=True)

rounds = bundle["rounds"][:ROUND_LIMIT]
rows = []
t0 = time.time()
for plan in PLANS:
    for snf in (True, False):
        for deadline in DEADLINES:
            per_round = []
            for record in rounds:
                online_clients = set(); online_edges = set()
                for group_id, members in (record["groups"] or {}).items():
                    members = [int(c) for c in members]
                    if members:
                        online_edges.add(int(group_id)); online_clients.update(members)
                isolated = run_isolated(
                    engine, sample, plan=plan, release_time=1, deadline=deadline,
                    active_clients=frozenset(online_clients),
                    active_edges=frozenset(online_edges), snf=snf, join_at="edge")
                stat = metrics.evaluate_per_query(isolated)
                per_round.append(stat)
            row = {
                "plan": plan, "snf": snf, "deadline": deadline, "rounds": len(per_round),
                "complete_mean": sum(r["complete_set_rate"] for r in per_round) / len(per_round),
                "recall_mean": sum(r["witness_macro_recall"] for r in per_round) / len(per_round),
                "any_mean": sum(r["any_delivered_rate"] for r in per_round) / len(per_round),
                "bytes_mean": sum(r["bytes_mean"] for r in per_round) / len(per_round),
                "messages_mean": sum(r["messages_mean"] for r in per_round) / len(per_round),
                "complete_min": min(r["complete_set_rate"] for r in per_round),
                "complete_max": max(r["complete_set_rate"] for r in per_round),
                "failures": _merge_failures(per_round),
            }
            rows.append(row)
            print("E2 %-14s snf=%-5s dl=%-4s complete=%.4f recall=%.4f any=%.4f "
                  "bytes_per_query=%.0f msgs_per_query=%.1f"
                  % (plan, snf, deadline, row["complete_mean"], row["recall_mean"],
                     row["any_mean"], row["bytes_mean"], row["messages_mean"]), flush=True)

payload = {"sample": len(sample), "rounds": len(rounds), "deadlines": DEADLINES,
           "plans": PLANS, "snapshot": snap["path"].name,
           "bytes_per_slot": engine.bytes_per_slot, "rows": rows,
           "elapsed_s": round(time.time() - t0, 1)}
with open(str(OUT / "13_e2_round_masks.json"), "w", encoding="utf-8") as handle:
    json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
print("E2 DONE %.1fs rows=%d" % (time.time() - t0, len(rows)), flush=True)
