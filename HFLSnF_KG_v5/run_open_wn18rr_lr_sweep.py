"""运行 WN18RR 三学习率与三调度方案的九组受控实验。"""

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


RATES = (("2e-4", 2e-4), ("1e-4", 1e-4), ("5e-5", 5e-5))
ARMS = ("hflsnf", "hflnosnf", "flnosnf")
CONFIG_DIR = PACKAGE_DIR / "configs/open_wn18rr_lr_sweep"
RESULT_ROOT = "results/open_wn18rr_lr_sweep_seed42"
VALIDATION_PATH = PACKAGE_DIR / "artifacts/open_wn18rr_lr_sweep/validation.json"
SUITE = "open_wn18rr_lr_sweep_seed42"


def configurations(tag):
    """按固定调度顺序返回一个学习率的三份独立配置。"""

    if tag not in dict(RATES):
        raise ValueError("不支持的学习率标签：" + str(tag))
    return [CONFIG_DIR / ("open_wn18rr_{}_seed42_lr{}.yaml".format(arm, tag))
            for arm in ARMS]


def check_recipe(tag):
    """逐字段约束新配置只改变学习率和输出身份，拒绝配方漂移。"""

    rate = dict(RATES)[tag]
    for arm, source, target in zip(ARMS, default_configurations("wn18rr"), configurations(tag)):
        expected = yaml.safe_load(source.read_text(encoding="utf-8"))
        expected["train_args"].update(learning_rate=rate, lr=rate)
        expected["tracking_args"]["result_root"] = RESULT_ROOT
        expected["tracking_args"]["run_name"] += "_lr" + tag
        actual = yaml.safe_load(target.read_text(encoding="utf-8"))
        if actual != expected:
            raise ValueError("{}、{}的配置除学习率及输出身份外发生变化".format(tag, arm))
        if actual["data_args"]["dataset"] != "wn18rr":
            raise ValueError("学习率实验必须使用WN18RR")


def validate_sweep():
    """复算三档真实分区，核对跨学习率的数据、初始化和逐方案调度。"""

    entries, reference = [], {}
    recomputations = 0
    for tag, _ in RATES:
        check_recipe(tag)
        group = validate_configurations(configurations(tag))
        if group["status"] != "passed" or len(group["entries"]) != len(ARMS):
            raise ValueError("学习率预检不完整：" + tag)
        recomputations += group["partition_recomputations"]
        for arm, entry in zip(ARMS, group["entries"]):
            if entry["configuration"]["ablation_arm"] != arm:
                raise ValueError("预检调度顺序错误")
            # 配置哈希和输出路径随学习率变化，其余实验输入必须一致。
            identity = {key: entry[key] for key in
                        ("data_sha256", "mat_sha256", "partition_hash", "initial_model_hash")}
            identity["schedule_hash"] = entry["schedule"]["schedule_hash"]
            if arm in reference and reference[arm] != identity:
                raise ValueError("跨学习率的分区、初始化或调度不一致：" + arm)
            reference[arm] = identity
            entries.append(entry)
    return {"status": "passed", "suite": SUITE, "entries": entries,
            "partition_recomputations": recomputations,
            "learning_rates": [rate for _, rate in RATES]}


def report_sweep(path):
    """复验已完成检查点，输出峰值、末轮及最后三十轮验证指标。"""

    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validation = manifest["validation"]
    entries = validation["entries"]
    if validation.get("suite") != SUITE or len(entries) != 9 or len(manifest["entries"]) != 9:
        raise ValueError("报告需要本入口的九组批次")
    expected_order = [(rate, arm) for _, rate in RATES for arm in ARMS]
    actual_order = [(entry["configuration"]["learning_rate"],
                     entry["configuration"]["ablation_arm"]) for entry in entries]
    if actual_order != expected_order:
        raise ValueError("批次学习率或调度顺序错误")
    rows = []
    for state, entry in zip(manifest["entries"], entries):
        if state["binding"] != binding(entry):
            raise ValueError("批次输入身份不匹配")
        row = {"learning_rate": entry["configuration"]["learning_rate"],
               "arm": entry["configuration"]["ablation_arm"], "status": state["status"],
               "best_validation_mrr": "", "best_round": "", "round150_mrr": "",
               "last30_mean_mrr": "", "peak_to_final_drop": "", "result_dir": state.get("result_dir", "")}
        if state["status"] == "passed":
            result = validate_result(state["result_dir"], entry)
            if result["checkpoint_sha256"] != state["result"]["checkpoint_sha256"]:
                raise ValueError("已完成检查点哈希发生变化")
            metrics = completed_metrics(Path(state["result_dir"]) / "metrics.csv")
            last = float(metrics[-1]["val_mrr"])
            row.update(best_validation_mrr=result["best_validation_mrr"],
                       best_round=result["best_round"], round150_mrr=last,
                       last30_mean_mrr=sum(float(item["val_mrr"]) for item in metrics[-30:]) / 30.0,
                       peak_to_final_drop=result["best_validation_mrr"] - last)
        rows.append(row)
    csv_path = path.with_name("学习率对照.csv")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# WN18RR 三学习率九组实验", "",
             "以下均为验证集指标。各学习率保持原分区、初始化、150轮调度及训练配方；未完成项留空。", "",
             "| 学习率 | 方案 | 状态 | 最佳MRR | 最佳轮次 | 第150轮MRR | 最后30轮均值 | 峰值至末轮下降 |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        values = [row[key] for key in ("learning_rate", "arm", "status", "best_validation_mrr",
                                      "best_round", "round150_mrr", "last30_mean_mrr", "peak_to_final_drop")]
        lines.append("| " + " | ".join("{:.6g}".format(value) if isinstance(value, float)
                                      else str(value) for value in values) + " |")
    lines += ["", "在同一调度方案内比较学习率；不同方案的累计训练数据量不同。",
              "末轮仍为最佳轮次不等于已经收敛。OPEN使用统计人数重建的合成参与调度，物理可行性未验证。", ""]
    path.with_name("学习率对照.md").write_text("\n".join(lines), encoding="utf-8")
    print("报告已保存：{}".format(csv_path), flush=True)
    return rows


def main(argv=None):
    """提供预检、CUDA九组训练、失败批次恢复和独立报告入口。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "formal9", "report"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch", type=Path)
    args = parser.parse_args(argv)
    if args.resume is not None and args.action != "formal9":
        parser.error("--resume仅用于formal9")
    if args.batch is not None and args.action != "report":
        parser.error("--batch仅用于report")
    if args.action == "report":
        if args.batch is None:
            parser.error("report需要--batch")
        report_sweep(args.batch)
        return 0
    # 正式训练先检查GPU，禁止CPU回退，也不提前创建正式批次。
    if args.action == "formal9":
        if not torch.cuda.is_available():
            raise RuntimeError("正式学习率实验要求CUDA，禁止退回CPU；未创建正式批次")
        importlib.import_module("fedml")
    validation = validate_sweep()
    write_json(VALIDATION_PATH, validation)
    print("九组真实分区及调度预检通过：{}".format(VALIDATION_PATH), flush=True)
    if args.action == "formal9":
        report_sweep(run_batch(validation, args.resume))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("WN18RR学习率实验失败：{}: {}".format(type(error).__name__, error), file=sys.stderr)
        sys.exit(1)
