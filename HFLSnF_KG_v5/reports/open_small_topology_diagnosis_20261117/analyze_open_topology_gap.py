"""提取 OPEN(18客户端) 与 METRO(37客户端) 三方法对照的结构化证据。

只读取 results/ 下已完成批次的 csv/json 产物，不改动任何训练结果。
输出 open_vs_metro_evidence.json，供 HTML 报告内联使用。
"""

from __future__ import annotations

import collections
import csv
import glob
import json
import os
import statistics

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "open_vs_metro_evidence.json")

# 三组已完成批次：数据集 + 拓扑 + 目录
GROUPS = [
    ("OPEN", "open", "wn18rr", os.path.join(ROOT, "multi_topology_dataset", "open_wn18rr_seed42")),
    ("OPEN", "open", "fb15k-237", os.path.join(ROOT, "multi_topology_dataset", "open_fb15k-237_seed42")),
    ("METRO", "metro", "fb15k-237", os.path.join(ROOT, "graph_semantic_fedavg_multiseed_lr5e-4")),
]

# 学习率细分批次：用于画"算力-收益"饱和曲线
SWEEP_GROUPS = [
    ("OPEN", "wn18rr", os.path.join(ROOT, "open_two_dataset_lr_refine_seed42")),
    ("OPEN", "wn18rr", os.path.join(ROOT, "open_wn18rr_lr_sweep_seed42")),
]

ARM_ORDER = ["hflsnf", "hflnosnf", "flnosnf"]


def normalize_arm(raw):
    """把各批次不同的 ablation_arm 命名归一到三个规范名。"""
    text = str(raw).lower()
    if "hflnosnf" in text:
        return "hflnosnf"
    if "flnosnf" in text:
        return "flnosnf"
    if "hflsnf" in text:
        return "hflsnf"
    return text


def _f(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if out != out else out


def read_metrics(path):
    with open(path, encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def summarize_run(run_dir):
    metrics_path = os.path.join(run_dir, "metrics.csv")
    rows = read_metrics(metrics_path)
    raw_arm = rows[0]["ablation_arm"]
    arm = normalize_arm(raw_arm)

    mrr = [_f(r["val_mrr"]) for r in rows]
    h1 = [_f(r["val_hits_at_1"]) for r in rows]
    h3 = [_f(r["val_hits_at_3"]) for r in rows]
    h10 = [_f(r["val_hits_at_10"]) for r in rows]
    loss = [_f(r["mean_client_train_loss"]) for r in rows]
    active = [_f(r["active_client_count"]) for r in rows]
    steps = [_f(r["optimizer_step_after_mean"]) for r in rows]
    contrib = [_f(r.get("entity_mean_row_contributors")) for r in rows]

    best_index = max(range(len(mrr)), key=lambda i: mrr[i])

    participation = None
    schedule_path = os.path.join(run_dir, "dynamic_participation_summary.json")
    if os.path.exists(schedule_path):
        participation = json.load(open(schedule_path, encoding="utf-8"))

    counts = collections.Counter()
    sets = collections.Counter()
    schedule_jsonl = os.path.join(run_dir, "dynamic_topology_schedule.jsonl")
    if os.path.exists(schedule_jsonl):
        with open(schedule_jsonl, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                counts[len(record["active_client_indexes"])] += 1
                sets[tuple(sorted(record["active_client_indexes"]))] += 1

    summary_path = os.path.join(run_dir, "summary.json")
    summary = json.load(open(summary_path, encoding="utf-8")) if os.path.exists(summary_path) else {}

    return {
        "run_dir": os.path.basename(run_dir),
        "arm": arm,
        "raw_arm": raw_arm,
        "learning_rate": summary.get("learning_rate"),
        "client_count": summary.get("client_count"),
        "best_round": best_index + 1,
        "best_mrr": round(mrr[best_index], 6),
        "last_mrr": round(mrr[-1], 6),
        "best_h1": round(h1[best_index], 6),
        "best_h3": round(h3[best_index], 6),
        "best_h10": round(h10[best_index], 6),
        "last_h1": round(h1[-1], 6),
        "last_h3": round(h3[-1], 6),
        "last_h10": round(h10[-1], 6),
        "last_loss": round(loss[-1], 6),
        "active_mean": round(statistics.mean(active), 4),
        "steps_per_round": round(statistics.mean(steps), 3),
        "steps_per_round_total": round(statistics.mean(active) * statistics.mean(steps), 1),
        "entity_mean_contributors": round(statistics.mean([c for c in contrib if c is not None]), 3),
        "effective_passes": (
            round(participation["effective_full_data_passes"], 3) if participation else None
        ),
        "unique_participant_sets": len(sets),
        "most_repeated_set": max(sets.values()) if sets else None,
        "count_histogram": {str(k): v for k, v in sorted(counts.items())},
        "curve_mrr": [round(v, 6) for v in mrr],
        "curve_h1": [round(v, 6) for v in h1],
        "curve_h3": [round(v, 6) for v in h3],
        "curve_h10": [round(v, 6) for v in h10],
    }


def collect_group(topology, tag, dataset, root):
    runs = []
    for metrics_path in sorted(glob.glob(os.path.join(root, "*", "metrics.csv"))):
        run_dir = os.path.dirname(metrics_path)
        record = summarize_run(run_dir)
        if tag == "metro" and record["learning_rate"] != 0.0005:
            continue
        runs.append(record)
    runs.sort(key=lambda r: (r["learning_rate"] or 0, ARM_ORDER.index(r["arm"]) if r["arm"] in ARM_ORDER else 9))
    partition_path = None
    for candidate in glob.glob(os.path.join(root, "*", "client_partition_summary.json")):
        partition_path = candidate
        break
    partition = json.load(open(partition_path, encoding="utf-8")) if partition_path else {}
    return {
        "topology": topology,
        "dataset": dataset,
        "root": os.path.relpath(root, ROOT).replace("\\", "/"),
        "client_count": partition.get("client_count"),
        "mean_client_triples": partition.get("mean_client_triple_count"),
        "entity_jaccard_mean": partition.get("entity_jaccard_mean"),
        "head_entity_client_count_mean": partition.get("head_entity_client_count_mean"),
        "runs": runs,
    }


def main():
    payload = {"groups": [], "sweep": []}
    for topology, tag, dataset, root in GROUPS:
        payload["groups"].append(collect_group(topology, tag, dataset, root))

    sweep_points = []
    for tag, dataset, root in SWEEP_GROUPS:
        for metrics_path in sorted(glob.glob(os.path.join(root, "*", "metrics.csv"))):
            record = summarize_run(os.path.dirname(metrics_path))
            sweep_points.append(
                {
                    "topology": tag,
                    "dataset": dataset,
                    "arm": record["arm"],
                    "learning_rate": record["learning_rate"],
                    "effective_passes": record["effective_passes"],
                    "best_mrr": record["best_mrr"],
                    "best_round": record["best_round"],
                }
            )
    payload["sweep"] = sweep_points

    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=1)

    print("已写出", OUT)
    for group in payload["groups"]:
        print(
            "\n==",
            group["topology"],
            group["dataset"],
            "clients=", group["client_count"],
            "shard=", round(group["mean_client_triples"] or 0),
            "jaccard=", round(group["entity_jaccard_mean"] or 0, 3),
        )
        for run in group["runs"]:
            print(
                "  {arm:9s} lr={lr:<8} passes={p:8.1f} act={a:6.2f} steps/round={s:7.1f} "
                "uniq={u:4d} rep={r:4d} best={m:.4f}@{br:3d} last={lm:.4f} h3={h3:.4f} h10={h10:.4f}".format(
                    arm=run["arm"],
                    lr=run["learning_rate"],
                    p=run["effective_passes"] or -1,
                    a=run["active_mean"],
                    s=run["steps_per_round_total"],
                    u=run["unique_participant_sets"],
                    r=run["most_repeated_set"] or 0,
                    m=run["best_mrr"],
                    br=run["best_round"],
                    lm=run["last_mrr"],
                    h3=run["last_h3"],
                    h10=run["last_h10"],
                )
            )


if __name__ == "__main__":
    main()
