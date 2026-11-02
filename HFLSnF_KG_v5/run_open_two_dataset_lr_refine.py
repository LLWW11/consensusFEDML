"""运行 OPEN 双数据集、三学习率、三调度方案的 seed42 十八组实验。"""

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

import torch
import yaml

from .multi_experiment import validate_configurations
from .run_multi_topology_dataset import (
    binding, completed_metrics, default_configurations, run_batch,
    validate_result, write_json,
)
from .selection import PACKAGE_DIR


DATASETS = (("wn18rr", "wn18rr"), ("fb15k-237", "fb15k237"))
RATES = (("4e-4", 4e-4), ("3e-4", 3e-4), ("2p5e-4", 2.5e-4))
ARMS = ("hflsnf", "hflnosnf", "flnosnf")
CONFIG_DIR = PACKAGE_DIR / "configs/open_two_dataset_lr_refine"
RESULT_ROOT = "results/open_two_dataset_lr_refine_seed42"
VALIDATION_PATH = PACKAGE_DIR / "artifacts/open_two_dataset_lr_refine/validation.json"
SUITE = "open_two_dataset_lr_refine_seed42"


def configurations(dataset, tag):
    """按数据集和学习率返回 HFLSnF、HFLnoSnF、FLnoSnF 三份配置。"""

    if dataset not in dict(DATASETS) or tag not in dict(RATES):
        raise ValueError("不支持的数据集或学习率：{}、{}".format(dataset, tag))
    stem = dict(DATASETS)[dataset]
    return [CONFIG_DIR / ("open_{}_{}_seed42_lr{}.yaml".format(stem, arm, tag)) for arm in ARMS]


def check_recipe(dataset, tag):
    """核对只改变原数据集配置的学习率及输出身份，并固定随机种子42。"""

    for source, target in zip(default_configurations(dataset), configurations(dataset, tag)):
        expected = yaml.safe_load(source.read_text(encoding="utf-8"))
        expected["train_args"].update(learning_rate=dict(RATES)[tag], lr=dict(RATES)[tag])
        expected["tracking_args"]["result_root"] = RESULT_ROOT
        expected["tracking_args"]["run_name"] += "_lr" + tag
        actual = yaml.safe_load(target.read_text(encoding="utf-8"))
        if actual != expected:
            raise ValueError("除学习率及输出身份外的配方发生变化：" + target.name)
        if actual["data_args"]["dataset"] != dataset or actual["common_args"]["random_seed"] != 42:
            raise ValueError("数据集或seed42合同不匹配")


def expected_order():
    """返回先数据集、再学习率、最后调度方案的十八组固定身份。"""

    return [(dataset, rate, arm) for dataset, _ in DATASETS for _, rate in RATES for arm in ARMS]


def validate_sweep():
    """每个数据集只复算一次分区，核对同数据集跨学习率的共同输入。"""

    paths = []
    for dataset, _ in DATASETS:
        for tag, _ in RATES:
            check_recipe(dataset, tag)
            paths.extend(configurations(dataset, tag))
    validation = validate_configurations(paths, group_by_learning_rate=True)
    entries = validation["entries"]
    actual_order = [(entry["configuration"]["dataset"], entry["configuration"]["learning_rate"],
                     entry["configuration"]["ablation_arm"]) for entry in entries]
    if validation["status"] != "passed" or actual_order != expected_order():
        raise ValueError("十八组预检不完整或执行顺序错误")
    reference = {}
    schedules = {}
    for entry in entries:
        config = entry["configuration"]
        key = (config["dataset"], config["ablation_arm"])
        # 两个数据集的编号、分区和模型尺寸不同，只在同数据集内绑定这些身份。
        identity = {field: entry[field] for field in
                    ("data_sha256", "mat_sha256", "partition_hash", "initial_model_hash")}
        identity["schedule_hash"] = entry["schedule"]["schedule_hash"]
        if key in reference and reference[key] != identity:
            raise ValueError("同数据集跨学习率的共同输入不一致：{}".format(key))
        reference[key] = identity
        # 两个数据集沿用相同OPEN参与序列，不能混入不同网络调度。
        arm = config["ablation_arm"]
        schedule = (entry["mat_sha256"], entry["schedule"]["schedule_hash"])
        if arm in schedules and schedules[arm] != schedule:
            raise ValueError("跨数据集的OPEN调度不一致：" + arm)
        schedules[arm] = schedule
    validation.update(suite=SUITE, datasets=[dataset for dataset, _ in DATASETS],
                      learning_rates=[rate for _, rate in RATES])
    return validation


def report_sweep(path):
    """复验十八组身份和检查点，按数据集汇总验证峰值及后期变化。"""

    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validation = manifest["validation"]
    entries = validation["entries"]
    actual_order = [(entry["configuration"]["dataset"], entry["configuration"]["learning_rate"],
                     entry["configuration"]["ablation_arm"]) for entry in entries]
    if (validation.get("suite") != SUITE or actual_order != expected_order()
            or len(manifest["entries"]) != len(entries)):
        raise ValueError("报告需要本入口的十八组有序批次")
    rows = []
    for state, entry in zip(manifest["entries"], entries):
        if state["binding"] != binding(entry):
            raise ValueError("批次输入身份不匹配")
        config = entry["configuration"]
        row = {"dataset": config["dataset"], "learning_rate": config["learning_rate"],
               "arm": config["ablation_arm"], "status": state["status"],
               "best_validation_mrr": "", "best_round": "", "round150_mrr": "",
               "last30_mean_mrr": "", "peak_to_final_drop": "", "result_dir": state.get("result_dir", "")}
        if state["status"] == "passed":
            result = validate_result(state["result_dir"], entry)
            if result["checkpoint_sha256"] != state["result"]["checkpoint_sha256"]:
                raise ValueError("已完成检查点哈希发生变化")
            metrics = completed_metrics(Path(state["result_dir"]) / "metrics.csv")
            last = float(metrics[-1]["val_mrr"])
            row.update(best_validation_mrr=result["best_validation_mrr"], best_round=result["best_round"],
                       round150_mrr=last,
                       last30_mean_mrr=sum(float(item["val_mrr"]) for item in metrics[-30:]) / 30.0,
                       peak_to_final_drop=result["best_validation_mrr"] - last)
        rows.append(row)
    csv_path = path.with_name("双数据集学习率对照.csv")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# 双数据集学习率细分实验", "",
             "固定seed42，以下均为验证集指标；未完成项留空，不跨数据集合并MRR。"]
    for dataset, _ in DATASETS:
        lines += ["", "## " + dataset, "",
                  "| 学习率 | 方案 | 状态 | 最佳MRR | 最佳轮次 | 第150轮MRR | 最后30轮均值 | 峰值至末轮下降 |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for row in rows:
            if row["dataset"] != dataset:
                continue
            values = [row[key] for key in ("learning_rate", "arm", "status", "best_validation_mrr",
                                          "best_round", "round150_mrr", "last30_mean_mrr", "peak_to_final_drop")]
            lines.append("| " + " | ".join("{:.6g}".format(value) if isinstance(value, float)
                                          else str(value) for value in values) + " |")
    lines += ["", "同一数据集、同一方案内比较学习率。不同方案的累计训练数据量不同，单一种子不代表跨种子稳定性。",
              "末轮最佳不等于已经收敛。OPEN参与序列由统计人数重建，物理可行性未验证。", ""]
    path.with_name("双数据集学习率对照.md").write_text("\n".join(lines), encoding="utf-8")
    print("报告已保存：{}".format(csv_path), flush=True)
    return rows


def main(argv=None):
    """提供十八组预检、CUDA顺序训练、批次恢复和报告命令。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "formal18", "report"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch", type=Path)
    args = parser.parse_args(argv)
    if args.resume is not None and args.action != "formal18":
        parser.error("--resume仅用于formal18")
    if args.batch is not None and args.action != "report":
        parser.error("--batch仅用于report")
    if args.action == "report":
        if args.batch is None:
            parser.error("report需要--batch")
        report_sweep(args.batch)
        return 0
    # GPU门禁必须位于预检及批次创建之前，避免误把CPU运行写成正式实验。
    if args.action == "formal18":
        if not torch.cuda.is_available():
            raise RuntimeError("正式十八组实验要求CUDA，禁止退回CPU；未创建正式批次")
        importlib.import_module("fedml")
    validation = validate_sweep()
    write_json(VALIDATION_PATH, validation)
    print("十八组真实分区及调度预检通过：{}".format(VALIDATION_PATH), flush=True)
    if args.action == "formal18":
        report_sweep(run_batch(validation, args.resume))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("双数据集学习率实验失败：{}: {}".format(type(error).__name__, error), file=sys.stderr)
        sys.exit(1)
