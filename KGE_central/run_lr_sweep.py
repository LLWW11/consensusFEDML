"""运行中心化 TransE 学习率扫描，并比较 V5 完整测试结果。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .configuration import PACKAGE_DIR, load_flat_config
from .experiment import run_experiment
from .runtime import create_result_directory, resolve_device, write_json

CONFIG_DIR = PACKAGE_DIR / "configs" / "strong_transe_lr_sweep"
LEARNING_RATES = ("5e-5", "1e-4", "2e-4", "5e-4")
DATASETS = ("fb15k-237", "wn18rr")


def load_sweep_configs(dataset: str) -> List[Tuple[Path, Dict[str, object]]]:
    """检查四档学习率、固定配方以及真实数据文件是否齐全。"""
    configs = []
    baseline = None
    varying_keys = {"learning_rate", "lr", "run_name", "config_file"}
    for rate in LEARNING_RATES:
        path = CONFIG_DIR / ("lr" + rate + ".yaml")
        config = load_flat_config(path, dataset_override=dataset)
        expected_rate = float(rate)
        if (
            float(config["learning_rate"]) != expected_rate
            or float(config["lr"]) != expected_rate
        ):
            raise ValueError("学习率与配置文件名不一致：{}".format(path))

        # 结果名称与来源路径随档位变化，其余配置应一致。
        fixed = {
            key: value for key, value in config.items() if key not in varying_keys
        }
        if baseline is None:
            baseline = fixed
        elif fixed != baseline:
            raise ValueError("扫描候选除学习率外的配置必须一致：{}".format(path))
        configs.append((path, config))

    data_dir = Path(configs[0][1]["data_dir"])
    for split in ("train", "valid", "test"):
        path = data_dir / (split + ".txt")
        if not path.is_file():
            raise FileNotFoundError("数据文件不存在：{}".format(path))
    return configs


def run_sweep(dataset: str) -> Path:
    """顺序执行四档配置，按训练中的验证 MRR 选出最佳学习率。"""
    configs = load_sweep_configs(dataset)
    config = configs[0][1]
    resolve_device(config)
    batch_dir = create_result_directory(
        {
            **config,
            "run_name": "sweep_{}_seed{}".format(dataset, config["random_seed"]),
        }
    )
    print("扫描目录：{}".format(batch_dir), flush=True)

    summary_path = batch_dir / "sweep_summary.json"
    rows = []
    batch = {"dataset": dataset, "random_seed": config["random_seed"], "runs": rows}
    write_json(summary_path, batch)
    for path, candidate in configs:
        rate = float(candidate["learning_rate"])
        print("开始训练：{}，学习率 {:g}".format(dataset, rate), flush=True)
        result_dir, summary = run_experiment(
            path, result_root_override=batch_dir, dataset_override=dataset
        )
        validation_mrr = summary["best_validation_mrr_during_training"]
        test_metrics = summary["final_test_metrics"]
        if not all(math.isfinite(value) for value in (validation_mrr, test_metrics["mrr"])):
            raise ValueError("训练结果包含非有限 MRR：{}".format(result_dir))
        rows.append(
            {
                "learning_rate": rate,
                "result_dir": result_dir.name,
                "epochs_ran": summary["epochs_ran"],
                "best_epoch": summary["best_epoch"],
                "best_validation_mrr_during_training": validation_mrr,
                "final_validation_metrics": summary["final_validation_metrics"],
                "final_test_metrics": test_metrics,
            }
        )
        if len(rows) == len(configs):
            # 验证 MRR 相同时，按扫描顺序保留学习率较小的一档。
            batch["selected"] = max(
                rows, key=lambda row: row["best_validation_mrr_during_training"]
            )
        # 中途终止时保留最近一次成功写入的批次摘要。
        temporary_path = summary_path.with_suffix(".tmp")
        write_json(temporary_path, batch)
        temporary_path.replace(summary_path)
        print(
            "学习率 {:g}，选模验证 MRR {:.6f}，完整测试 MRR {:.6f}".format(
                rate, validation_mrr, test_metrics["mrr"]
            ),
            flush=True,
        )

    selected = batch["selected"]
    print(
        "按验证集选定学习率 {:g}，汇总：{}".format(
            selected["learning_rate"], summary_path
        )
    )
    return summary_path


def compare_v5(sweep_summary: Path, official_summaries: Sequence[Path]) -> None:
    """按同一数据集的完整头尾测试查询比较中心化与 V5 的 MRR。"""
    batch = json.loads(sweep_summary.read_text(encoding="utf-8"))
    if "selected" not in batch or len(batch["runs"]) != len(LEARNING_RATES):
        raise ValueError("扫描尚未完成四档，无法进行对照：{}".format(sweep_summary))
    selected = batch["selected"]
    central = selected["final_test_metrics"]
    references = []
    for path in official_summaries:
        official = json.loads(path.read_text(encoding="utf-8"))
        if not (
            official.get("dataset") == batch["dataset"]
            and official.get("status") == "passed"
            and official.get("full_official_test") is True
            and official.get("official_test_triple_count") == central["evaluated_triple_count"]
            and official.get("official_test_query_count") == central["evaluated_query_count"]
        ):
            raise ValueError("需要同一数据集的完整官方测试摘要：{}".format(path))
        v5_mrr = float(official["combined_metrics"]["mrr"])
        if not math.isfinite(v5_mrr):
            raise ValueError("V5 官方测试 MRR 不是有限值：{}".format(path))
        references.append((path, v5_mrr))

    central_mrr = float(central["mrr"])
    print(
        "{} 中心化学习率 {:g}，完整测试 MRR {:.6f}".format(
            batch["dataset"], selected["learning_rate"], central_mrr
        )
    )
    for path, v5_mrr in references:
        print(
            "V5 完整测试 MRR {:.6f}，V5 减中心化 {:+.6f}，{}".format(
                v5_mrr, v5_mrr - central_mrr, path
            )
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """运行配置预检、学习率扫描或完整测试对照。"""
    parser = argparse.ArgumentParser(description="中心化 TransE 学习率扫描")
    actions = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (
        ("validate", "检查配置和数据路径"),
        ("run", "运行四档 CUDA 训练"),
    ):
        command = actions.add_parser(action, help=help_text)
        command.add_argument("--dataset", choices=DATASETS, default="fb15k-237")

    compare = actions.add_parser("compare", help="与 V5 完整官方测试比较")
    compare.add_argument("--sweep-summary", type=Path, required=True)
    compare.add_argument("--v5-official-summary", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)

    if args.action == "validate":
        for path, config in load_sweep_configs(args.dataset):
            print(
                "{}，学习率 {:g}，{}".format(
                    config["dataset"], config["learning_rate"], path
                )
            )
    elif args.action == "run":
        run_sweep(args.dataset)
    else:
        compare_v5(args.sweep_summary, args.v5_official_summary)


if __name__ == "__main__":
    main()
