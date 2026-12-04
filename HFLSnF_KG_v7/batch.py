"""为正式批次绑定固定输入，并在同一批次目录内安全续训。"""

from contextlib import contextmanager
import json
import os
from pathlib import Path

from .experiment import RESUMABLE_SUITE, RESUMABLE_SUITES, SUITE_CASES
from .tasks.kge.data import file_sha256
from .training import train_experiment


MANIFEST_NAME = "batch_manifest.json"


def load_batch_manifest(directory: Path) -> dict:
    """读取指定批次目录的清单并拒绝未知或重复场景。"""
    manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1 or manifest["suite"] not in RESUMABLE_SUITES:
        raise ValueError("目录中的实验批次格式不受支持")
    names = manifest["cases"]
    ordered = [name for name in SUITE_CASES[manifest["suite"]] if name in names]
    if not names or names != ordered:
        raise ValueError("批次清单的场景名称或顺序无效")
    return manifest


@contextmanager
def lock_batch(directory: Path):
    """独占批次的写入权，进程中断退出时由操作系统释放。"""
    with (directory / ".batch.lock").open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("该批次已在另一进程中运行：{}".format(directory)) from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("该批次已在另一进程中运行：{}".format(directory)) from exc
        # 关闭文件句柄即可释放锁，保留锁文件以免其他进程锁定不同的文件。
        yield


def completed_case(directory: Path, contract: dict):
    """读取并校验已完成场景，确保安全跳过旧结果。"""
    path = directory / "summary.json"
    if not path.is_file():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    config = json.loads((directory / "config_snapshot.json").read_text(encoding="utf-8"))
    if (summary["status"] != "completed" or summary["rounds_completed"] != contract["training"]["rounds"]
            or summary["audit"] != contract["audit"] or config["case"] != contract["case"]
            or config["training"] != contract["training"]
            or config["hgnn"] != contract["hgnn"]
            or file_sha256(directory / "model_best.pt") != summary["checkpoint_sha256"]):
        raise ValueError("已完成场景的配置或模型校验失败：{}".format(directory))
    return summary


def run_batch(directory: Path, prepared_cases: list, device, *, suite: str = RESUMABLE_SUITE,
              resume: bool = False) -> None:
    """按清单顺序训练或恢复，已完成且通过校验的实验直接跳过。"""
    contracts = {prepared.case.name: prepared.binding() for prepared in prepared_cases}
    if (suite not in RESUMABLE_SUITES or not contracts or len(contracts) != len(prepared_cases)
            or list(contracts) != [name for name in SUITE_CASES[suite] if name in contracts]):
        raise ValueError("训练场景或顺序与所选批次不匹配")
    manifest = {
        "schema_version": 1, "suite": suite,
        "cases": list(contracts), "contracts": contracts,
    }
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
    with lock_batch(directory):
        if resume:
            if load_batch_manifest(directory) != manifest:
                raise ValueError("续训批次的配置、划分或调度与原清单不一致")
        else:
            staged = directory / (MANIFEST_NAME + ".partial")
            staged.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            staged.replace(directory / MANIFEST_NAME)
        print("批次目录 {}".format(directory), flush=True)
        for prepared in prepared_cases:
            name = prepared.case.name
            result = directory / name
            summary = completed_case(result, contracts[name])
            if summary is not None:
                print("跳过已完成场景 {}，最佳轮 {}".format(name, summary["best_round"]), flush=True)
                continue
            print("训练结果目录 {}".format(result), flush=True)
            summary = train_experiment(prepared, result, device, checkpoint_each_round=True)
            print("训练完成 {}，最佳轮 {}，验证 MRR {:.6f}".format(
                name, summary["best_round"], summary["best_validation"]["mrr"],
            ), flush=True)
