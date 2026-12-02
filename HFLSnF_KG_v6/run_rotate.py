"""从同一个入口预检、训练、恢复及独立测试第六版 RotatE。"""

import argparse
from datetime import datetime
import json
from pathlib import Path

import torch

from .batch import completed_case, load_batch_manifest, lock_batch, run_batch
from .evaluation import evaluate_checkpoint
from .experiment import BASELINE_SUITE, PACKAGE_DIR, RESUMABLE_SUITES, SUITE_CASES, load_case, load_recipe, prepare_cases
from .training import train_experiment


def build_parser() -> argparse.ArgumentParser:
    """提供可从服务器上的工程父目录运行的三个子命令。"""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="在 CPU 上复算数据、分区和调度合同")
    train = commands.add_parser("train", help="使用 CUDA 执行正式训练")
    cases = tuple(name for names in SUITE_CASES.values() for name in names)
    for command in (validate, train):
        command.add_argument("--suite", choices=tuple(SUITE_CASES), help="选择配置批次，默认 128 复数维")
        command.add_argument("--case", choices=("both",) + cases, help="选择单组场景，默认运行该批次全部场景")
    train.add_argument("--resume", type=Path, help="按已有批次目录的清单继续运行")
    evaluate = commands.add_parser("evaluate", help="独立完整测试最佳检查点")
    targets = evaluate.add_mutually_exclusive_group(required=True)
    targets.add_argument("--result-dir", type=Path, help="单组训练结果目录")
    targets.add_argument("--batch-dir", type=Path, help="测试已完成批次中的全部最佳检查点")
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


def evaluate_batch(directory: Path, device: torch.device) -> None:
    """校验整个批次训练完成，依次独立测试每组最佳模型。"""
    manifest = load_batch_manifest(directory)
    with lock_batch(directory):
        for name in manifest["cases"]:
            if completed_case(directory / name, manifest["contracts"][name]) is None:
                raise ValueError("批次场景尚未完成训练：{}".format(name))
        for name in manifest["cases"]:
            print_json(evaluate_checkpoint(directory / name, load_case(name), device))


def main(argv=None) -> None:
    """根据场景与批次参数分配预检、训练、恢复或测试。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    # 预检和 CPU 聚合的操作规模中等，限制进程内线程数以减少争用。
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = cuda_device(args.gpu_id) if args.command in {"train", "evaluate"} else None
    if args.command == "evaluate":
        if args.batch_dir is not None:
            evaluate_batch(args.batch_dir.expanduser().absolute(), device)
            return
        result_dir = args.result_dir.expanduser().absolute()
        summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
        print_json(evaluate_checkpoint(result_dir, load_case(summary["audit"]["case"]), device))
        return

    resume = getattr(args, "resume", None)
    if resume is not None:
        resume = resume.expanduser().absolute()
        manifest = load_batch_manifest(resume)
        suite = manifest["suite"]
        if args.case is not None or args.suite not in (None, suite):
            parser.error("--resume 按原批次清单恢复，不能另外选择场景或更换批次")
        names = tuple(manifest["cases"])
    else:
        suite = args.suite or BASELINE_SUITE
        if args.case not in (None, "both") and args.case not in SUITE_CASES[suite]:
            parser.error("场景不属于所选配置批次")
        names = SUITE_CASES[suite] if args.case in (None, "both") else (args.case,)
    training = load_recipe(suite)
    prepared_cases = []
    print("正在核对 {} 的数据、分区和调度".format(suite), flush=True)
    for prepared in prepare_cases(names, training):
        print_json({**prepared.audit(), "schedule": prepared.schedule})
        if args.command == "train":
            prepared_cases.append(prepared)
    if args.command == "train" and suite in RESUMABLE_SUITES:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        directory = resume if resume is not None else PACKAGE_DIR / "results" / suite / ("batch_" + stamp)
        run_batch(directory, prepared_cases, device, suite=suite, resume=resume is not None)
        return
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
