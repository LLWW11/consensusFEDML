"""预检、训练、恢复及独立测试 Metro HFLSnF 的超图聚合实验。"""

import argparse
from datetime import datetime
import json
from pathlib import Path

import torch

from .batch import completed_case, load_batch_manifest, lock_batch, run_batch
from .evaluation import evaluate_checkpoint
from .experiment import CASE_NAME, PACKAGE_DIR, RESUMABLE_SUITE, load_case, load_recipe, prepare_case


def build_parser() -> argparse.ArgumentParser:
    """定义单场景的预检、训练和独立测试命令。"""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="在 CPU 上复算冻结输入合同")
    train = commands.add_parser("train", help="使用 CUDA 运行唯一正式场景")
    train.add_argument("--resume", type=Path, help="继续已有批次")
    evaluate = commands.add_parser("evaluate", help="独立测试最佳检查点")
    targets = evaluate.add_mutually_exclusive_group(required=True)
    targets.add_argument("--batch-dir", type=Path, help="已完成的批次目录")
    targets.add_argument("--result-dir", type=Path, help="已完成的单场景结果目录")
    for command in (train, evaluate):
        command.add_argument("--gpu-id", type=int, default=0, help="PyTorch 可见的 CUDA 设备编号")
    return parser


def cuda_device(gpu_id: int) -> torch.device:
    """明确要求可用的 CUDA 设备。"""
    if not torch.cuda.is_available() or not 0 <= gpu_id < torch.cuda.device_count():
        raise RuntimeError("未找到 CUDA 设备 {}，请检查 PyTorch、显卡驱动和设备编号".format(gpu_id))
    return torch.device("cuda", gpu_id)


def print_json(payload: dict) -> None:
    """以可读 JSON 输出审计或评估结果。"""
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


def evaluate_batch(directory: Path, device: torch.device) -> None:
    """核验批次已完整提交，再测试唯一场景。"""
    manifest = load_batch_manifest(directory)
    with lock_batch(directory):
        result_dir = directory / CASE_NAME
        if completed_case(result_dir, manifest["contracts"][CASE_NAME]) is None:
            raise ValueError("批次尚未完成训练")
        print_json(evaluate_checkpoint(result_dir, load_case(), device))


def main(argv=None) -> None:
    """根据子命令分发冻结输入预检、CUDA 训练和独立评估。"""
    args = build_parser().parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = cuda_device(args.gpu_id) if args.command != "validate" else None
    if args.command == "evaluate":
        if args.batch_dir is not None:
            evaluate_batch(args.batch_dir.expanduser().absolute(), device)
        else:
            print_json(evaluate_checkpoint(args.result_dir.expanduser().absolute(), load_case(), device))
        return

    prepared = prepare_case(load_case(), load_recipe())
    print_json({**prepared.audit(), "schedule": prepared.schedule})
    if args.command == "train":
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        directory = (args.resume.expanduser().absolute() if args.resume is not None else
                     PACKAGE_DIR / "results" / RESUMABLE_SUITE / ("batch_" + stamp))
        run_batch(directory, [prepared], device, resume=args.resume is not None)


if __name__ == "__main__":
    main()
