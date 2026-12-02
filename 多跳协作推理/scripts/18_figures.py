# -*- coding: utf-8 -*-
"""18_figures.py — 生成论文三张主图 + 一张失败分解表。

图 1（累计按时见证率—截止）：E2 的 deadline 扫描，按计划分线，SnF 开实线/关虚线。
图 2（见证宏召回—逐题字节）：E3 的字节/召回散点，按计划着色。
图 3（分层：组内 vs 跨组，SnF 开/关配对差值）：E4 的 paired 结果。
表 1（失败分解）：E2 每个计划的失败原因计数。
"""
import json, sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# 中文字形：Windows 自带 SimHei / Microsoft YaHei，避免图里出现方块
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RES = ROOT / "多跳协作推理" / "results" / "p5"
FIG = ROOT / "多跳协作推理" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

PLAN_STYLE = {
    "both_sides": ("两端并行", "#1f77b4", "o"),
    "semi_join": ("半连接下推", "#2ca02c", "s"),
    "adaptive": ("按窗口选择", "#ff7f0e", "^"),
    "no_plan": ("云侧汇合", "#d62728", "v"),
    "full_broadcast": ("全组广播", "#9467bd", "D"),
}

e2 = json.load(open(str(RES / "13_e2_round_masks.json"), encoding="utf-8"))
rows = e2["rows"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for panel, snf in ((axes[0], True), (axes[1], False)):
    for plan, (label, color, marker) in PLAN_STYLE.items():
        series = sorted([r for r in rows if r["plan"] == plan and r["snf"] == snf],
                        key=lambda r: r["deadline"])
        if not series:
            continue
        panel.plot([r["deadline"] for r in series],
                   [r["complete_mean"] for r in series],
                   marker=marker, color=color, label=label, linewidth=1.8, markersize=6)
    panel.set_xlabel("截止时刻 $\\tau$")
    panel.set_ylabel("完整见证集交付率")
    panel.set_title("SnF 开启" if snf else "SnF 关闭")
    panel.set_ylim(0, 1.0)
    panel.grid(alpha=0.3)
axes[0].legend(loc="lower right", fontsize=8)
fig.suptitle("图 1  截止放宽时的完整见证集交付率（Metro/util=0.6，20 轮回放）")
fig.tight_layout()
fig.savefig(str(FIG / "fig1_deadline_vs_complete.png"), dpi=180)
print("fig1 ->", FIG / "fig1_deadline_vs_complete.png", flush=True)

e3 = json.load(open(str(RES / "14_e3_plan_matrix.json"), encoding="utf-8"))
fig2, ax = plt.subplots(figsize=(7.2, 4.6))
for plan, (label, color, marker) in PLAN_STYLE.items():
    pts = [r for r in e3["summary"] if r["plan"] == plan]
    if not pts:
        continue
    ax.scatter([p["bytes_mean"] for p in pts], [p["recall_mean"] for p in pts],
               s=54, color=color, marker=marker, label=label)
    for p in pts:
        ax.annotate("$\\tau$=%d" % p["deadline"], (p["bytes_mean"], p["recall_mean"]),
                    fontsize=6, xytext=(4, 3), textcoords="offset points", alpha=0.75)
ax.set_xscale("log")
ax.set_xlabel("逐题通信字节（对数轴）")
ax.set_ylabel("见证宏召回")
ax.set_title("图 2  证据交付的召回—成本前沿（20 个快照均值）")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig2.tight_layout()
fig2.savefig(str(FIG / "fig2_recall_vs_bytes.png"), dpi=180)
print("fig2 ->", FIG / "fig2_recall_vs_bytes.png", flush=True)

e4 = json.load(open(str(RES / "15_e4_snf_joinpoint.json"), encoding="utf-8"))
paired = e4["paired"]
fig3, ax3 = plt.subplots(figsize=(7.2, 4.2))
joins = sorted({p["join_at"] for p in paired})
width = 0.8 / max(1, len(joins))
for index, join_at in enumerate(joins):
    subset = sorted([p for p in paired if p["join_at"] == join_at],
                    key=lambda p: p["deadline"])
    xs = [i + index * width for i in range(len(subset))]
    ax3.bar(xs, [p["delta_complete"] for p in subset], width=width,
            label="汇合点 = %s" % join_at)
ax3.axhline(0, color="black", linewidth=0.8)
ax3.set_xticks([i + width * (len(joins) - 1) / 2 for i in range(len(sorted({p["deadline"] for p in paired})))])
ax3.set_xticklabels([str(d) for d in sorted({p["deadline"] for p in paired})])
ax3.set_xlabel("截止时刻 $\\tau$")
ax3.set_ylabel("完整见证集交付率配对差值（SnF 开 − 关）")
ax3.set_title("图 3  SnF 的配对增益：只增不减中继跨窗口保留能力")
ax3.legend(fontsize=8)
ax3.grid(alpha=0.3, axis="y")
fig3.tight_layout()
fig3.savefig(str(FIG / "fig3_snf_paired_delta.png"), dpi=180)
print("fig3 ->", FIG / "fig3_snf_paired_delta.png", flush=True)

# 失败分解只取单一截止，否则四个截止会被累加
TABLE_DEADLINE = 459
table = []
for plan, (label, _c, _m) in PLAN_STYLE.items():
    subset = [r for r in rows
              if r["plan"] == plan and r["snf"] and r["deadline"] == TABLE_DEADLINE]
    if not subset:
        continue
    entry = {"plan": plan, "label": label}
    for name in ("not_dispatched", "request_lost", "no_complementary_evidence",
                 "join_timeout", "return_timeout", "candidate_trim"):
        entry[name] = sum(r.get("failures", {}).get(name, 0) for r in subset)
    table.append(entry)
with open(str(FIG / "table1_failure_breakdown.json"), "w", encoding="utf-8") as handle:
    json.dump({"note": "E2 / SnF=True / deadline=%d，20 个回放单元累计" % TABLE_DEADLINE,
               "deadline": TABLE_DEADLINE, "rows": table},
              handle, ensure_ascii=False, indent=2, sort_keys=True)
print("table1 ->", FIG / "table1_failure_breakdown.json", flush=True)
print(json.dumps(table, ensure_ascii=False, indent=1), flush=True)
