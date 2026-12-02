# -*- coding: utf-8 -*-
"""12_e1_all_active.py — E1：全员可达时的逐题一致性检查。

条件：37 个客户端与 6 个边缘组全部在线，链路容量放大到不构成瓶颈，
时间轴延长到足够大、不设截止。此时协议必须交付**完整见证集**（与 W_q^* 逐题相等），
否则说明协议/汇合/去重逻辑有缺陷——这一步没有研究性，只有正确性。

注意：本脚本必须走 mhcr.runner，因为缓存图需要 runner 补上边缘组映射
（否则 graph.group_of() 全为 -1，真实索引候选会被整批丢弃，表现为整批 not_dispatched）。
"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "多跳协作推理"))

from mhcr.runner import build_engine, load_bundle, run_isolated, snapshot_paths
from mhcr.splits import balanced_sample, stratum
from mhcr import metrics

OUT = ROOT / "多跳协作推理" / "results" / "p4"
OUT.mkdir(parents=True, exist_ok=True)

bundle = load_bundle()
answered = [q for q in bundle["queries"] if q["witness_count"] > 0]
quotas = {"single_client|unique": 60, "single_client|few": 60, "single_client|many": 60,
          "single_group|unique": 60, "single_group|few": 60, "single_group|many": 60,
          "cross_group|unique": 80, "cross_group|few": 80, "cross_group|many": 80}
sample, info = balanced_sample(answered, quotas, seed=20261130, key=stratum)
print("E1 sample=%d pool=%s" % (len(sample), json.dumps(info["pool_sizes"], sort_keys=True)),
      flush=True)

snap = snapshot_paths(util=0.6, epochs={1})[0]
# 容量放大到不构成瓶颈 + 时间轴延长：只检验语义无损，不检验时延
engine = build_engine(bundle, snap["path"], bytes_per_slot=1 << 30, max_hops=12,
                      join_cost=1, extend=60)
print("E1 horizon=%d layers=%d bytes_per_slot=%d"
      % (engine.snapshot.horizon(), engine.snapshot.num_layers, engine.bytes_per_slot),
      flush=True)

active_clients = frozenset(c for cs in bundle["groups"].values() for c in cs)
active_edges = frozenset(bundle["groups"].keys())
print("E1 groups=%s clients=%d"
      % (json.dumps({str(g): len(v) for g, v in sorted(bundle["groups"].items())}),
         len(active_clients)), flush=True)

report = {}
for plan in ("both_sides", "semi_join", "adaptive"):
    t0 = time.time()
    isolated = run_isolated(engine, sample, plan=plan, release_time=1, deadline=None,
                            active_clients=active_clients, active_edges=active_edges,
                            snf=True, join_at="edge")
    stat = metrics.evaluate_per_query(isolated)
    stat["elapsed_s"] = round(time.time() - t0, 2)
    report[plan] = stat
    print("E1 %-12s complete=%.4f recall=%.4f precision=%.4f fail=%s %.1fs"
          % (plan, stat["complete_set_rate"], stat["witness_macro_recall"],
             stat["witness_macro_precision"],
             json.dumps(stat["failures"], sort_keys=True), stat["elapsed_s"]), flush=True)

bad = [p for p in report
       if report[p]["complete_set_rate"] < 1.0 or report[p]["witness_macro_recall"] < 1.0]
summary = {"sample": len(sample), "plans": list(report), "incomplete_plans": bad,
           "quotas": quotas, "pool_sizes": info["pool_sizes"], "detail": report}
with open(str(OUT / "12_e1_all_active.json"), "w", encoding="utf-8") as handle:
    json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)
print("E1 VERDICT " + ("ALL_PLANS_COMPLETE" if not bad else "INCOMPLETE:" + ",".join(bad)),
      flush=True)
sys.exit(0 if not bad else 1)
