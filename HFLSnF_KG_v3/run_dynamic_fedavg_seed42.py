"""校验并运行 V3 负载均衡划分的种子 42 动态 FedAvg 三组实验。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch

from .tasks.kge import load_fb15k237, partition_train_triples_by_head
from .tasks.kge.final_dynamic_fedadam import (
    PACKAGE_DIR,
    PARTITION_HASHES,
    ROUND_COUNT,
    SCENARIOS,
    build_provider,
)
from .tasks.kge.fixed_count_four_scenarios import _schedule_hash, load_flat_config


RESULT_ROOT = "results/dynamic_fedavg_seed42_lr5e-4"
CONFIG_DIR = PACKAGE_DIR / "configs" / "dynamic_fedavg_seed42_lr5e-4"
ARM_LABELS = {"hflsnf": "HFLSnF", "hflnosnf": "HFLnoSnF", "flnosnf": "FLnoSnF"}


def validate_configs() -> Tuple[Path, ...]:
    """复算原始分区和三组调度，核对 FedAvg 配方相对 V3 基线的变更。"""
    partition_hash = PARTITION_HASHES[42]
    dataset = load_fb15k237(PACKAGE_DIR / "data" / "FB15k-237")
    partitions = partition_train_triples_by_head(dataset=dataset, client_count=37, seed=42)
    if partitions.partition_hash != partition_hash:
        raise ValueError("V3 种子 42 负载均衡分区哈希不符：{}".format(partitions.partition_hash))
    print("V3 种子 42 分区哈希：{}".format(partition_hash), flush=True)

    config_paths = []
    for scenario in SCENARIOS:
        if scenario.seed != 42:
            continue
        arm_id = "dynamic_fedavg_{}_seed42_lr5e-4".format(scenario.arm)
        label = ARM_LABELS[scenario.arm]
        stem = "{}_150round_cuda".format(arm_id)
        config_path = CONFIG_DIR / (stem + ".yaml")
        expected = load_flat_config(scenario.config_path)
        # FedAvg 直接采用逐行加权的聚合结果，无需 FedAdam 的自适应参数。
        for field in ("server_learning_rate", "server_beta1", "server_beta2",
                      "server_tau", "server_bias_correction"):
            del expected[field]
        expected.update(
            server_optimizer="fedavg",
            learning_rate=0.0005,
            lr=0.0005,
            ablation_suite="v3_dynamic_fedavg_seed42_lr5e-4_formal150",
            ablation_arm=arm_id,
            comparison_scenario="V3-{}-BalancedHead-FedAvg-Seed42-lr5e-4-Formal150".format(label),
            run_name="hflsnf_kg_v3_" + stem,
            result_root=RESULT_ROOT,
        )
        config = load_flat_config(config_path)
        if config != expected:
            changed = sorted(
                key for key in config.keys() | expected.keys()
                if key not in config or key not in expected or config[key] != expected[key]
            )
            raise ValueError("{} 配置字段不符：{}".format(label, ", ".join(changed)))
        schedule_hash = _schedule_hash(build_provider(scenario), ROUND_COUNT)
        if schedule_hash != scenario.contract.schedule_hash:
            raise ValueError("{} 的 MAT 调度哈希不符：{}".format(label, schedule_hash))
        print("{} 调度哈希：{}".format(label, schedule_hash), flush=True)
        config_paths.append(config_path)
    return tuple(config_paths)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """执行只读预检，或在 CUDA 环境按固定顺序启动三组独立训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "formal3"),
                        help="预检或顺序运行三组 150 轮实验")
    args = parser.parse_args(argv)
    if args.action == "formal3" and not torch.cuda.is_available():
        raise RuntimeError("正式实验需要可用的 CUDA 设备。")

    config_paths = validate_configs()
    print("三组预检通过。", flush=True)
    if args.action == "validate":
        return

    # 复用原入口，每组在新进程内重新固定种子并从头创建模型。
    for index, config_path in enumerate(config_paths, start=1):
        print("[{}/{}] 启动 {}".format(index, len(config_paths), config_path.stem), flush=True)
        subprocess.run(
            [sys.executable, "-m", "HFLSnF_KG_v3.run_federated_transe", "--cf", str(config_path)],
            cwd=PACKAGE_DIR.parent,
            check=True,
        )
    print("三组训练完成。结果位于 {}".format(PACKAGE_DIR / RESULT_ROOT), flush=True)


if __name__ == "__main__":
    main()
