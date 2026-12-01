"""预检、训练或独立测试两组第六版 RotatE 实验。"""

import argparse
from datetime import datetime
import json
from pathlib import Path

import torch

from .evaluation import evaluate_checkpoint
from .experiment import CASE_NAMES, PACKAGE_DIR, load_case, load_recipe, prepare_case
from .training import train_experiment


def build_parser() -> argparse.ArgumentParser:
    """提供可从服务器上的工程父目录运行的三个子命令。"""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="在 CPU 上复算数据、分区和调度合同")
    train = commands.add_parser("train", help="使用 CUDA 执行正式训练")
    for command in (validate, train):
        command.add_argument("--case", choices=("both",) + CASE_NAMES, default="both", help="选择实验场景")
    evaluate = commands.add_parser("evaluate", help="独立完整测试一个已训练的最佳检查点")
    evaluate.add_argument("--result-dir", type=Path, required=True, help="单组训练结果目录")
    for command in (train, evaluate):
        command.add_argument("--gpu-id", type=int, default=0, help="PyTorch 可见的 CUDA 设备编号")
    return parser


def cuda_device(gpu_id: int) -> torch.device:
    """检查明确选择的 CUDA 设备，再执行正式入口。"""
    if not torch.cuda.is_available() or not 0 <= gpu_id < torch.cuda.device_count():
        raise RuntimeError("未找到 CUDA 设备 {}，请检查 PyTorch、显卡驱动和设备编号".format(gpu_id))
    return torch.device("cuda", gpu_id)


def print_json(payload: dict) -> None:
    """在终端以中文友好的 JSON 格式输出审计信息。"""
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


def main(argv=None) -> None:
    """运行预检、按固定顺序训练或读取结果目录执行独立测试。"""
    args = build_parser().parse_args(argv)
    # 预检和 CPU 聚合的操作规模中等，限制进程内线程数以减少争用。
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = cuda_device(args.gpu_id) if args.command in {"train", "evaluate"} else None
    if args.command == "evaluate":
        result_dir = args.result_dir.expanduser().absolute()
        summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
        print_json(evaluate_checkpoint(result_dir, load_case(summary["audit"]["case"]), device))
        return

    training = load_recipe()
    names = CASE_NAMES if args.case == "both" else (args.case,)
    prepared_cases = []
    for name in names:
        print("正在核对 {} 的数据、分区和调度".format(name), flush=True)
        prepared = prepare_case(load_case(name), training)
        print_json({**prepared.audit(), "schedule": prepared.schedule})
        if args.command == "train":
            prepared_cases.append(prepared)
    for prepared in prepared_cases:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        result_dir = PACKAGE_DIR / "results" / prepared.case.name / ("seed{}_{}".format(training.seed, stamp))
        result_dir.mkdir(parents=True, exist_ok=False)
        print("训练结果目录 {}".format(result_dir), flush=True)
        summary = train_experiment(prepared, result_dir, device)
        print("训练完成 {}，最佳轮 {}，验证 MRR {:.6f}".format(
            result_dir, summary["best_round"], summary["best_validation"]["mrr"],
        ), flush=True)


if __name__ == "__main__":
    main()
