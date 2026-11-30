"""预检并顺序运行 V3 和 V5 的八组轻量化 FedAdam 实验。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple


WORKSPACE = Path(__file__).resolve().parent
SUITE = "lightweight_fedadam_seed42"
PACKAGES = ("HFLSnF_KG_v3", "HFLSnF_KG_v5")
SETTINGS = ((128, 128), (128, 64), (64, 256), (128, 32))


def validate_configs() -> Tuple[Tuple[str, Path], ...]:
    """预检八份独立配置及其数据和调度文件，按同一超参数档配对排序。"""

    import yaml

    runs = []
    for dimension, negative_count in SETTINGS:
        arm = "dim{}_neg{}".format(dimension, negative_count)
        for package in PACKAGES:
            package_dir = WORKSPACE / package
            config_path = package_dir / "configs" / SUITE / (arm + ".yaml")
            with config_path.open(encoding="utf-8") as handle:
                config = yaml.safe_load(handle)
            train = config["train_args"]
            device = config["device_args"]
            tracking = config["tracking_args"]
            expected = (
                (config["common_args"]["random_seed"], 42),
                (config["model_args"]["embedding_dim"], dimension),
                (train["negative_sample_count"], negative_count),
                (train["server_optimizer"], "fedadam"),
                (train["comm_round"], 150),
                (train["ablation_arm"], arm),
                (train["evaluate_test_after_training"], True),
                (train["test_max_triples"], 0),
                (device["using_gpu"], True),
                (device["require_cuda"], True),
                (tracking["result_root"], "results/" + SUITE),
                (tracking["run_name"], "{}_{}_{}".format(package.lower(), SUITE, arm)),
            )
            if any(actual != required for actual, required in expected):
                raise ValueError("配置与批次设定不一致：{}".format(config_path))

            # 正式入口会进一步核对由真实数据和 MAT 生成的分区与调度哈希。
            data_dir = package_dir / config["data_args"]["data_dir"]
            mat_file = package_dir / train["dynamic_group_mat_file"]
            for path in (data_dir / "train.txt", data_dir / "valid.txt", data_dir / "test.txt", mat_file):
                if not path.is_file():
                    raise FileNotFoundError("缺少实验输入：{}".format(path.resolve()))
            runs.append((package, config_path))
    return tuple(runs)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """检查全部输入，或使用当前 Python 环境逐组执行 CUDA 训练与完整测试。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="formal8", choices=("validate", "formal8"))
    args = parser.parse_args(argv)

    runs = validate_configs()
    if args.action == "validate":
        for index, (package, config_path) in enumerate(runs, start=1):
            print("[{}/{}] {} {}".format(index, len(runs), package, config_path.stem), flush=True)
        print("八组配置和输入路径预检通过。", flush=True)
        return

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("正式实验需要 CUDA 设备。")

    # 独立进程沿用各版本的正式入口，每组重新初始化模型和随机状态。
    for index, (package, config_path) in enumerate(runs, start=1):
        print("[{}/{}] 开始训练 {} {}".format(index, len(runs), package, config_path.stem), flush=True)
        command = [sys.executable, "-m", package + ".run_federated_transe", "--cf", str(config_path)]
        try:
            subprocess.run(command, cwd=WORKSPACE, check=True)
        except subprocess.CalledProcessError as error:
            raise SystemExit(
                "第 {}/{} 组失败：{} {}，退出码 {}。".format(
                    index, len(runs), package, config_path.stem, error.returncode
                )
            ) from error

    print("八组训练和完整测试完成。结果位于两版各自的 results/{}。".format(SUITE), flush=True)


if __name__ == "__main__":
    main()
