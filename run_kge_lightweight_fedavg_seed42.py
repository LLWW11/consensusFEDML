"""预检并顺序运行两版三拓扑 FedAvg 和一组集中式轻量训练。"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import yaml


WORKSPACE = Path(__file__).resolve().parent
SUITE = "lightweight_fedavg_seed42_dim128_neg64"
FEDERATED_PACKAGES = {
    "HFLSnF_KG_v3": "balanced_head_entity",
    "HFLSnF_KG_v5": "semantic_domain_graph_local_balanced",
}
TOPOLOGIES = (
    ("flnosnf", "fl", False, "none", 1),
    ("hflnosnf", "hfl", False, "fixed", 6),
    ("hflsnf", "hfl", True, "fixed", 6),
)
SHARED_CONFIG = {
    "random_seed": 42,
    "dataset": "fb15k-237",
    "model": "transe",
    "embedding_dim": 128,
    "distance_norm": 1,
    "local_objective": "bidirectional_self_adversarial",
    "fede_gamma": 9.0,
    "adversarial_temperature": 1.0,
    "negative_sample_count": 64,
    "learning_rate": 0.0005,
    "lr": 0.0005,
    "batch_size": 1024,
    "validation_max_triples": 4096,
    "validation_selection": "relation_stratified",
    "test_max_triples": 0,
    "using_gpu": True,
    "require_cuda": True,
    "gpu_id": 0,
    "result_root": "results/" + SUITE,
}


def read_checked_config(path: Path, expected: Mapping[str, object]) -> Dict[str, object]:
    """读取分节 YAML 并核对批次中固定的配方与预算。"""

    with path.open(encoding="utf-8") as handle:
        sections = yaml.safe_load(handle)
    fields = {key: value for section in sections.values() for key, value in section.items()}
    required = dict(SHARED_CONFIG, **expected)
    mismatches = [key for key, value in required.items() if fields.get(key) != value]
    if mismatches:
        raise ValueError("{} 配置不符：{}".format(path, "、".join(mismatches)))
    return fields


def build_runs() -> Tuple[Tuple[str, Sequence[str]], ...]:
    """预检七份配置和输入，按拓扑配对构建各组正式命令。"""

    runs = []
    data_dirs = set()
    for arm, architecture, snf, edge_mode, edge_count in TOPOLOGIES:
        schedule_sources = set()
        for package, partition_strategy in FEDERATED_PACKAGES.items():
            package_dir = WORKSPACE / package
            path = package_dir / "configs" / SUITE / (arm + ".yaml")
            config = read_checked_config(path, {
                "ablation_arm": arm,
                "partition_strategy": partition_strategy,
                "client_num_in_total": 37,
                "topology_type": "matlab_direct",
                "topology_architecture": architecture,
                "topology_snf": snf,
                "topology_edge_mode": edge_mode,
                "edge_num": edge_count,
                "topology_util": 0.6,
                "topology_schedule_policy": "strict",
                "server_optimizer": "fedavg",
                "aggregation_mode": "row_count_weighted",
                "client_optimizer": "adam",
                "client_optimizer_state_mode": "reset",
                "comm_round": 150,
                "epochs": 3,
                "eval_every": 1,
                "evaluate_test_after_training": True,
                "run_name": "hflsnf_kg_{}_{}_{}".format(package[-2:], SUITE, arm),
            })
            mat_file = (package_dir / str(config["dynamic_group_mat_file"])).resolve()
            if not mat_file.is_file():
                raise FileNotFoundError("缺少 MAT 调度文件：{}".format(mat_file))
            # 训练入口按实际分区和调度重算合同，此处先核对同组使用的 MAT 和哈希。
            schedule_sources.add((mat_file, config["expected_topology_schedule_hash"]))
            data_dirs.add((package_dir / str(config["data_dir"])).resolve())
            runs.append((
                "{} {}".format(package, arm),
                [sys.executable, "-m", package + ".run_federated_transe", "--cf", str(path)],
            ))
        if len(schedule_sources) != 1:
            raise ValueError("{} 的 V3 和 V5 调度配置不一致。".format(arm))

    central_dir = WORKSPACE / "KGE_central"
    path = central_dir / "configs" / SUITE / "centralized.yaml"
    config = read_checked_config(path, {
        "epochs": 450,
        "eval_every": 3,
        "test_eval_every": 0,
        "early_stopping_patience": 0,
        "run_name": "kge_central_fb15k-237_dim128_neg64_seed42_lr5e-4",
    })
    data_dirs.add((central_dir / str(config["data_dir"])).resolve())
    # 两版联邦和集中式使用同一份原始数据，避免将数据变化带入对照。
    for split in ("train.txt", "valid.txt", "test.txt"):
        digests = {hashlib.sha256((directory / split).read_bytes()).hexdigest() for directory in data_dirs}
        if len(digests) != 1:
            raise ValueError("各工程使用的 {} 内容不一致。".format(split))
    runs.append((
        "KGE_central",
        [sys.executable, "-m", "KGE_central.run", "--config", str(path)],
    ))
    return tuple(runs)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """预检七组实验，或在 CUDA 上逐组训练和执行完整测试。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("validate", "formal7"), default="formal7")
    args = parser.parse_args(argv)

    runs = build_runs()
    if args.action == "validate":
        for index, (label, _) in enumerate(runs, start=1):
            print("[{}/{}] {}".format(index, len(runs), label), flush=True)
        print("七组配置和输入预检通过。", flush=True)
        return

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("正式实验需要 CUDA 设备。")

    # 独立进程保证每组重新初始化模型与随机状态。
    for index, (label, command) in enumerate(runs, start=1):
        print("[{}/{}] 开始训练 {}".format(index, len(runs), label), flush=True)
        try:
            subprocess.run(command, cwd=str(WORKSPACE), check=True)
        except subprocess.CalledProcessError as error:
            raise SystemExit(
                "第 {}/{} 组失败：{}，退出码 {}。".format(index, len(runs), label, error.returncode)
            ) from error
    print("七组训练和完整测试完成。结果位于各工程的 results/{}。".format(SUITE), flush=True)


if __name__ == "__main__":
    main()
