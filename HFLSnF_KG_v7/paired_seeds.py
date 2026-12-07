"""用原版 V6 与 V7 的训练函数做同分区、同调度的多种子配对检验。"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from HFLSnF_KG_v6 import batch as batch6, experiment as exp6, training as train6
from . import batch, experiment, training
from .core.hypergraph import EntityHypergraph
from .evaluation import evaluate_checkpoint
from .gate_diagnostics import diagnose, moments, write_json
from .replay import Capture
from .run_rotate import cuda_device

ROOT = experiment.PACKAGE_DIR / "results" / "gate_audit" / "paired"
ARCHIVES = {
    "v6": exp6.PACKAGE_DIR / "results/dim256_neg256/batch_20261201_153811_358136/metro-fb15k237-hflsnf",
    "v7": experiment.PACKAGE_DIR / "results/metro_fb15k237_hflsnf_hgnn/batch_20261204_164749_960130" /
          experiment.CASE_NAME,
}


def prepare_pair():
    """只在种子 42 下复算一次冻结划分，之后的种子只改训练与相应抽样。"""
    v7 = experiment.prepare_case(experiment.load_case(), experiment.load_recipe())
    v6 = exp6.prepare_case(exp6.load_case("metro-fb15k237-hflsnf"), exp6.load_recipe("dim256_neg256"),
                           data=v7.federated_data)
    left, right = v6.binding(), v7.binding()
    expected = {k: v for k, v in right["audit"].items() if k not in ("case", "aggregation")}
    if (left["training"] != right["training"] or left["training"]["seed"] != 42
            or {k: v for k, v in left["audit"].items() if k != "case"} != expected):
        raise ValueError("两版配方、冻结数据、分区或调度不一致")
    return {"v6": v6, "v7": v7}


def aggregate_pairs(pairs):
    """逐指标按种子配对，报告各臂和差值的均值与样本标准差。"""
    if not pairs or len({p["seed"] for p in pairs}) != len(pairs):
        raise ValueError("必须提供互不重复的成对种子")
    summary = {}
    for key in pairs[0]["v6"]["metrics"]:
        left = [p["v6"]["metrics"][key] for p in pairs]
        right = [p["v7"]["metrics"][key] for p in pairs]
        summary[key] = {"v6": moments(left), "v7": moments(right),
                        "v7_minus_v6": moments([b - a for a, b in zip(left, right)])}
    return {"n": len(pairs), "sample_std_ddof": 1, "summary": summary, "pairs": pairs}


def result_metrics(summary, evaluation):
    """统一报告验证、全量过滤测试、头尾和至少三客户端共享的目标查询。"""
    return dict(best_valid_mrr=summary["best_validation"]["mrr"], final_valid_mrr=summary["final_validation"]["mrr"],
                test_mrr=evaluation["combined_metrics"]["mrr"], head_mrr=evaluation["head_metrics"]["mrr"],
                tail_mrr=evaluation["tail_metrics"]["mrr"],
                shared_mrr=evaluation["shared_entity_metrics_min_three_clients"]["mrr"],
                **{k: evaluation["combined_metrics"][k] for k in ("hits_at_1", "hits_at_3", "hits_at_10")})


def run_arm(name, prepared, directory, degree, device, archive=None):
    """验证归档或按轮续训，独立保存测试输出，原归档始终只读。"""
    source = archive or directory
    checker = batch6.completed_case if name == "v6" else batch.completed_case
    summary = checker(source, prepared.binding())
    if summary is None:
        if archive:
            raise FileNotFoundError("指定的归档不完整")
        trainer = train6.train_experiment if name == "v6" else training.train_experiment
        extra = {} if name == "v6" else {"capture_factory": Capture}
        trainer(prepared, directory, device, checkpoint_each_round=True, **extra)
        summary = checker(source, prepared.binding())
    if name == "v7" and not archive:
        diagnose(prepared, directory)
    output = directory / "evaluation"
    cached = output / "official_evaluation_summary.json"
    if cached.exists():
        evaluation = json.loads(cached.read_text(encoding="utf-8"))
        if (evaluation["checkpoint_sha256"] != summary["checkpoint_sha256"]
                or evaluation["status"] != "passed" or evaluation["test_truth_filter"] != experiment.TEST_FILTER):
            raise ValueError("测试缓存和当前最佳模型或过滤口径不一致")
    else:
        evaluation = evaluate_checkpoint(source, prepared.case, device, output_dir=output, frozen_degree=degree)
    return dict(source=str(source), best_round=summary["best_round"], checkpoint_sha256=summary["checkpoint_sha256"],
                metrics=result_metrics(summary, evaluation))


def main():
    """串行运行每个种子的两臂，完整一对即原子更新汇总，同命令支持恢复。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--validate", action="store_true", help="只核对输入和已有归档")
    parser.add_argument("--fresh", action="store_true", help="即使有种子 42 归档，也在独立目录重跑")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2 or min(args.seeds) < 0:
        parser.error("需要至少两个不同的非负种子")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    templates = prepare_pair()
    data = templates["v7"].federated_data
    degree = EntityHypergraph(data.partitions, data.dataset.num_entities).degree
    archives = {}
    if not args.fresh and 42 in args.seeds:
        for name, source in ARCHIVES.items():
            if (source / "summary.json").is_file():
                checker = batch6.completed_case if name == "v6" else batch.completed_case
                checker(source, templates[name].binding())
                archives[name] = source
    print("分区 {}，调度 {}，复用种子 42 的归档 {}".format(
        data.partition_hash, templates["v7"].schedule["schedule_hash"], list(archives)), flush=True)
    if args.validate:
        return
    device = cuda_device(args.gpu_id)
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    pairs = []
    with batch.lock_batch(root):
        for seed in args.seeds:
            pair = {"seed": seed}
            for name, template in templates.items():
                prepared = replace(template, training=replace(template.training, seed=seed))
                archive = archives.get(name) if seed == 42 else None
                folder = root / ("seed_" + str(seed)) / (name + ("_archive" if archive else ""))
                print("处理 {}，种子 {}，输出 {}".format(name, seed, folder), flush=True)
                pair[name] = run_arm(name, prepared, folder, degree, device, archive)
            pairs.append(pair)
            write_json(root / "paired_summary.json", aggregate_pairs(pairs))
            print("已完成 {} 对，测试 MRR 统计 {}".format(
                len(pairs), aggregate_pairs(pairs)["summary"]["test_mrr"]), flush=True)


if __name__ == "__main__":
    main()
