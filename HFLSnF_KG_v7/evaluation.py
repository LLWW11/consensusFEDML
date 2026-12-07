"""使用已完成训练的最佳检查点执行独立全量测试。"""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .experiment import PACKAGE_DIR, TEST_FILTER, CaseConfig
from .tasks.kge.data import file_sha256, load_frozen_dataset
from .tasks.kge.evaluator import FilteredRankingEvaluator, metrics_from_ranks
from .tasks.kge.model import RotatE
from .training import ensure_finite_state


def write_query_ranks(path: Path, triples: torch.Tensor, ranks: dict) -> None:
    """按原测试行序写出头尾查询的实体编号、排名和命中标记。"""
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "triple_index", "head_id", "relation_id", "tail_id", "direction", "rank",
            "reciprocal_rank", "hit_at_1", "hit_at_3", "hit_at_10",
        ))
        for index, triple in enumerate(triples.tolist()):
            for direction in ("head", "tail"):
                rank = int(ranks[direction][index])
                writer.writerow((index, *triple, direction, rank, 1.0 / rank,
                                 int(rank <= 1), int(rank <= 3), int(rank <= 10)))


def write_relation_metrics(path: Path, dataset, ranks: dict) -> None:
    """按关系输出头、尾及合并三个方向的完整指标。"""
    test_relations = dataset.test_triples[:, 1].numpy()
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "relation_id", "relation_name", "direction", "mrr", "mean_rank", "hits_at_1",
            "hits_at_3", "hits_at_10", "evaluated_query_count",
        ))
        for name, relation in sorted(dataset.relation_to_id.items(), key=lambda entry: entry[1]):
            mask = test_relations == relation
            if not mask.any():
                continue
            head, tail = ranks["head"][mask], ranks["tail"][mask]
            for direction, values in (("head", head), ("tail", tail), ("combined", np.concatenate((head, tail)))):
                writer.writerow((relation, name, direction, *metrics_from_ranks(values).values()))


def shared_entity_ranks(ranks, triples, degree, client_count):
    """选择预测目标实体在至少三个训练客户端中出现的头尾查询。"""
    if (degree.ndim != 1 or degree.dtype != torch.long
            or bool(((degree < 0) | (degree > client_count)).any())):
        raise ValueError("检查点的实体客户端度数无效")
    heads, tails = triples[:, 0], triples[:, 2]
    return np.concatenate((ranks["head"][(degree[heads] >= 3).numpy()],
                           ranks["tail"][(degree[tails] >= 3).numpy()]))


def evaluate_checkpoint(result_dir: Path, case: CaseConfig, device: torch.device,
                        *, output_dir=None, frozen_degree=None) -> dict:
    """检查训练完成标记、输入和参数后，执行完整的过滤头尾排名。"""
    started = perf_counter()
    training_summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
    if training_summary["status"] != "completed" or training_summary["audit"]["case"] != case.name:
        raise ValueError("独立测试要求训练已完成且场景匹配")
    checkpoint_path = result_dir / "model_best.pt"
    checkpoint_hash = file_sha256(checkpoint_path)
    if checkpoint_hash != training_summary["checkpoint_sha256"]:
        raise ValueError("最佳检查点与训练完成记录的哈希不一致")
    bundle = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    if bundle["schema_version"] != 1:
        raise ValueError("未知的检查点格式版本")
    checkpoint = json.loads(bundle["metadata_json"])
    if (
        checkpoint["audit"] != training_summary["audit"]
        or checkpoint["best_round"] != training_summary["best_round"]
        or checkpoint["validation"] != training_summary["best_validation"]
        or checkpoint["model"] != training_summary["model"]
    ):
        raise ValueError("最佳检查点的模型、轮次或输入合同不一致")
    directory = PACKAGE_DIR / case.data_directory
    if file_sha256(directory / "input_manifest.json") != checkpoint["audit"]["data_manifest_sha256"]:
        raise ValueError("独立测试的数据清单与训练时不一致")
    dataset = load_frozen_dataset(case.dataset, directory, include_test=True)
    if checkpoint["entity_to_id"] != dataset.entity_to_id or checkpoint["relation_to_id"] != dataset.relation_to_id:
        raise ValueError("检查点的实体或关系编号与独立测试不一致")
    model = RotatE.from_specification(checkpoint["model"], dataset.num_entities, dataset.num_relations)
    state = bundle["model_state_dict"]
    if any(value.dtype != torch.float32 for value in state.values()):
        raise ValueError("检查点参数必须为 FP32")
    ensure_finite_state(state)
    model.load_state_dict(state)
    model.to(device)
    batch_sizes = checkpoint["evaluation_batches"]
    evaluator = FilteredRankingEvaluator(dataset)
    ranks = evaluator.rank(model, dataset.test_triples, batch_sizes["query"], batch_sizes["candidate"])
    combined = np.concatenate((ranks["head"], ranks["tail"]))
    # V6 归档不含度数，配对评估从已核验的同一冻结训练分区恢复。
    degree = bundle.get("entity_client_degree", frozen_degree)
    if degree is None or (frozen_degree is not None and not torch.equal(degree, frozen_degree)):
        raise ValueError("实体度数缺失或与冻结分区不一致")
    if degree.shape != (dataset.num_entities,):
        raise ValueError("检查点的实体客户端度数与全局实体表不匹配")
    shared = shared_entity_ranks(ranks, dataset.test_triples, degree, case.client_count)
    summary = {
        "status": "passed",
        "case": case.name,
        "dataset": case.dataset,
        "checkpoint_sha256": checkpoint_hash,
        "best_round": checkpoint["best_round"],
        "best_validation_mrr": checkpoint["validation"]["mrr"],
        "model": checkpoint["model"],
        "test_truth_filter": TEST_FILTER,
        "candidate_entity_count": dataset.num_entities,
        "official_test_triple_count": len(dataset.test_triples),
        "official_test_query_count": len(combined),
        "head_metrics": metrics_from_ranks(ranks["head"]),
        "tail_metrics": metrics_from_ranks(ranks["tail"]),
        "combined_metrics": metrics_from_ranks(combined),
        "shared_entity_query_count": int(shared.size),
        "shared_entity_metrics_min_three_clients": metrics_from_ranks(shared) if shared.size else None,
        "device": str(device),
        "elapsed_seconds": perf_counter() - started,
    }
    output = output_dir if output_dir is not None else result_dir / "full_official_evaluation"
    output.mkdir(parents=True, exist_ok=True)
    write_query_ranks(output / "query_ranks.csv", dataset.test_triples, ranks)
    write_relation_metrics(output / "relation_metrics.csv", dataset, ranks)
    staged_summary = output / "official_evaluation_summary.json.partial"
    staged_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staged_summary.replace(output / "official_evaluation_summary.json")
    return summary
