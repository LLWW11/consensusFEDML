"""批量运行 OPEN＋WN18RR 的十二组维度和负例数量实验。"""

import argparse
import importlib
import sys
from pathlib import Path

import torch

from .multi_experiment import validate_configurations
from .run_multi_topology_dataset import run_batch
from .selection import PACKAGE_DIR


CONFIG_DIR = PACKAGE_DIR / "configs/open_wn18rr_dim_neg_seed42_200round"
RECIPES = ("dim256_neg256", "dim126_neg256", "dim256_neg64", "dim126_neg64")
ARMS = ("hflsnf", "hflnosnf", "flnosnf")


def main(argv=None):
    """按配方预检三种方法，并在同一批次内顺序训练全部十二组。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="从已有批次清单恢复")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("正式训练需要 CUDA，未创建实验批次")
    importlib.import_module("fedml")

    validation = {"status": "passed", "entries": [], "partition_recomputations": 0}
    # 现有预检要求同组训练配方一致，逐配方校验后合并到同一个训练批次。
    for recipe in RECIPES:
        paths = [CONFIG_DIR / "{}_{}.yaml".format(recipe, arm) for arm in ARMS]
        group = validate_configurations(paths)
        validation["entries"].extend(group["entries"])
        validation["partition_recomputations"] += group["partition_recomputations"]
    for entry in validation["entries"]:
        configuration = entry["configuration"]
        if not configuration.get("using_gpu") or not configuration.get("require_cuda"):
            raise ValueError("正式训练的配置必须开启 using_gpu 和 require_cuda")
    run_batch(validation, args.resume)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("WN18RR 批量实验失败：{}".format(error), file=sys.stderr)
        sys.exit(1)
