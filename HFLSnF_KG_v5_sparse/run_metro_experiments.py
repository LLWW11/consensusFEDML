"""依次启动 Metro 与 FB15k-237 的三组通信对照训练。"""

import argparse
from pathlib import Path
import subprocess
import sys


MODES = ("dense", "sparse_upload", "sparse_both")


def main(argv=None) -> int:
    """使用同一个 Python 环境串行训练三组，首个失败立即返回。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    package_dir = Path(__file__).resolve().parent
    configs = [
        package_dir / "configs" / "metro_fb15k237_{}.yaml".format(mode)
        for mode in MODES
    ]
    # 开始训练前检查全部配置，避免跑完一组后才发现缺少文件。
    for config in configs:
        if not config.is_file():
            parser.error("缺少实验配置 {}".format(config))

    # 分组启动进程，复用单组入口并在两组之间释放 GPU 资源。
    for index, (mode, config) in enumerate(zip(MODES, configs), start=1):
        print("[{}/{}] 开始训练 {}".format(index, len(MODES), mode), flush=True)
        result = subprocess.run(
            [sys.executable, "-m", "HFLSnF_KG_v5_sparse.run_federated_transe",
             "--cf", str(config)],
            cwd=str(package_dir.parent),
        )
        if result.returncode:
            print(
                "{} 训练失败，退出码 {}".format(mode, result.returncode),
                file=sys.stderr,
                flush=True,
            )
            return result.returncode if result.returncode > 0 else 128 - result.returncode
    print("三组 Metro 训练已完成。", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
