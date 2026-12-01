"""按第五版的动态分组、负采样和行权重训练联邦 RotatE。"""

from dataclasses import asdict
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .core.aggregation import RowCountWeightedFedAvgAggregator
from .core.randomness import derive_client_seed, seed_everything
from .core.result_writer import ExperimentResultWriter
from .core.types import ClientUpdate, clone_state_dict
from .experiment import PreparedExperiment, TrainingConfig, schedule_record
from .tasks.kge.data import file_sha256
from .tasks.kge.evaluator import FilteredRankingEvaluator, metrics_from_ranks, select_validation_triples
from .tasks.kge.model import RotatE
from .tasks.kge.negative_sampling import VectorizedFilteredNegativeSampler
from .tasks.kge.objectives import self_adversarial_loss
from .tasks.kge.subsampling import TripleFrequencySubsampler


def training_sampler(dataset, seed: int) -> VectorizedFilteredNegativeSampler:
    """为客户端共享一个过滤器，真值索引仅包含全局正训练事实。"""
    return VectorizedFilteredNegativeSampler(
        dataset.num_entities, map(tuple, dataset.train_triples.tolist()),
        seed=seed + 313, num_relations=dataset.num_relations,
    )


def row_counts(triples: torch.Tensor, model: RotatE) -> dict:
    """按 V5 统计头尾出现次数和关系频次，包含自环的两次实体出现。"""
    return {
        "entity_embeddings.weight": torch.bincount(
            torch.cat((triples[:, 0], triples[:, 2])), minlength=model.num_entities,
        ).float(),
        "relation_embeddings.weight": torch.bincount(
            triples[:, 1], minlength=model.num_relations,
        ).float(),
    }


def backward_batch(model: RotatE, positives: torch.Tensor, candidates: torch.Tensor, weights: torch.Tensor,
                   predict_head: bool, training: TrainingConfig) -> torch.Tensor:
    """限制打分块的显存占用，同时保留整批归一化的损失及梯度。"""
    total_weight = weights.sum()
    batch_loss = weights.new_zeros(())
    for positive, candidate, weight in zip(
        positives.split(training.gradient_query_chunk),
        candidates.split(training.gradient_query_chunk),
        weights.split(training.gradient_query_chunk),
    ):
        # 每行保留全部负例做自对抗 softmax。块损失按整批正例权重折算。
        prediction = model.prediction(positive, predict_head)
        negative_distances = model.distances(prediction[:, None, :], model.entities(candidate))
        loss = self_adversarial_loss(
            model.score_triples(positive), negative_distances, weight,
            training.gamma, training.adversarial_temperature,
        ) * (weight.sum() / total_weight)
        loss.backward()
        batch_loss += loss.detach()
    return batch_loss


def train_client(model: RotatE, global_state: dict, partition, weights: torch.Tensor, counts: dict,
                 sampler: VectorizedFilteredNegativeSampler, training: TrainingConfig,
                 round_index: int, device: torch.device) -> ClientUpdate:
    """从共同全局状态开始本地训练，并返回连续相位和正事实行权重。"""
    model.load_state_dict(global_state)
    model.train()
    client_seed = derive_client_seed(training.seed, round_index, partition.client_id)
    sampler.reset_seed(client_seed + 313)
    batches = DataLoader(
        TensorDataset(partition.train_triples, weights),
        batch_size=training.batch_size, shuffle=True, generator=torch.Generator().manual_seed(client_seed),
        num_workers=0, pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=training.learning_rate)
    batch_index = round_index
    loss_sum = model.entity_embeddings.weight.new_zeros(())
    for _ in range(training.local_epochs):
        for rows, sample_weights in batches:
            positives = rows.to(device, non_blocking=True)
            sample_weights = sample_weights.to(device, non_blocking=True)
            predict_head = batch_index % 2 == 0
            negatives = sampler.sample(
                positives, training.negative_sample_count, "head" if predict_head else "tail",
            )
            candidates = negatives[:, 0 if predict_head else 2].reshape(len(positives), -1)
            optimizer.zero_grad(set_to_none=True)
            batch_loss = backward_batch(model, positives, candidates, sample_weights, predict_head, training)
            optimizer.step()
            loss_sum += batch_loss * len(positives)
            batch_index += 1
    examples = training.local_epochs * partition.triple_count
    loss = float(loss_sum.item()) / examples
    if not math.isfinite(loss):
        raise FloatingPointError("第 {} 轮客户端 {} 损失非有限".format(round_index + 1, partition.client_id))
    return ClientUpdate(
        client_id=partition.client_id, weight=partition.triple_count,
        state_dict=clone_state_dict(model.state_dict()), row_counts=counts,
        local_metrics={"train_loss": loss, "positive_examples": examples},
    )


def ensure_finite_state(state: dict) -> None:
    """在保存或评估前拒绝含有非有限参数的模型。"""
    for name, value in state.items():
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError("模型参数包含非有限值：{}".format(name))


def save_best(path: Path, model: RotatE, state: dict, dataset, audit: dict, round_number: int,
              validation: dict, training: TrainingConfig) -> None:
    """完整写入后原子替换最佳检查点，保留可复核的模型和数据描述。"""
    metadata = {
        "model": model.specification(),
        "entity_to_id": dataset.entity_to_id,
        "relation_to_id": dataset.relation_to_id,
        "audit": audit,
        "best_round": round_number,
        "validation": validation,
        "evaluation_batches": {"query": training.query_batch_size, "candidate": training.candidate_batch_size},
    }
    # PyTorch 1.13 的受限加载器无法读取以 pickle 浮点操作码保存的元数据。
    payload = {
        "schema_version": 1,
        "metadata_json": json.dumps(metadata, ensure_ascii=False, allow_nan=False),
        "model_state_dict": state,
    }
    staging = path.with_suffix(".pt.partial")
    try:
        torch.save(payload, staging)
        staging.replace(path)
    finally:
        if staging.exists():
            staging.unlink()


def train_experiment(prepared: PreparedExperiment, result_dir: Path, device: torch.device) -> dict:
    """运行两级 HFLSnF 模拟并写出全部训练审计、每轮指标及验证最佳模型。"""
    started = perf_counter()
    training = prepared.training
    dataset = prepared.federated_data.dataset
    audit = prepared.audit()
    if len(dataset.test_triples) or len(prepared.topologies) != training.rounds:
        raise ValueError("训练只接受训练和验证事实，且调度必须覆盖配置中的全部轮次")
    seed_everything(training.seed)
    model = RotatE(dataset.num_entities, dataset.num_relations, training.embedding_dim, training.gamma).to(device)
    partitions = prepared.federated_data.partitions
    ownership = [row_counts(partition.train_triples, model) for partition in partitions]
    sample_weights = [
        TripleFrequencySubsampler(partition.train_triples, num_relations=dataset.num_relations).precomputed_weights
        for partition in partitions
    ]
    sampler = training_sampler(dataset, training.seed)
    validation = select_validation_triples(dataset.valid_triples, training.validation_max_triples, training.seed + 17)
    evaluator = FilteredRankingEvaluator(dataset)
    aggregator = RowCountWeightedFedAvgAggregator()
    state = clone_state_dict(model.state_dict())
    best_metrics, best_round = None, 0
    checkpoint = result_dir / "model_best.pt"
    with ExperimentResultWriter(result_dir, "dynamic_topology_schedule.jsonl") as writer:
        writer.write_json("config_snapshot.json", {
            "case": asdict(prepared.case), "training": asdict(training), "model": model.specification(),
            "architecture": "hfl", "snf_enabled": True, "server_optimizer": "fedavg",
            "aggregation": "row_count_weighted", "local_optimizer": "adam_reset",
            "local_objective": "bidirectional_self_adversarial", "device": str(device),
        })
        writer.write_json("dataset_summary.json", audit["dataset"])
        writer.write_json("input_contract.json", audit)
        writer.write_json("client_partition_summary.json", prepared.federated_data.summary())
        writer.write_json("topology_metadata.json", prepared.topology_metadata)
        writer.write_json("dynamic_participation_summary.json", prepared.schedule)
        for round_index, topology in enumerate(prepared.topologies):
            round_started = perf_counter()
            edges = []
            weighted_loss = 0.0
            examples = 0
            for clients in topology.group_to_client_indexes.values():
                # 每条更新都从同一个 state 下发。边缘只保存可合并的加权统计。
                updates = [
                    train_client(model, state, partitions[client], sample_weights[client], ownership[client],
                                 sampler, training, round_index, device)
                    for client in clients
                ]
                edges.append(aggregator.accumulate(updates))
                for update in updates:
                    count = update.local_metrics["positive_examples"]
                    weighted_loss += update.local_metrics["train_loss"] * count
                    examples += count
            merged = aggregator.merge(edges)
            state = aggregator.finalize(merged, state)
            ensure_finite_state(state)
            model.load_state_dict(state)
            validation_started = perf_counter()
            ranks = evaluator.rank(model, validation, training.query_batch_size, training.candidate_batch_size)
            metrics = metrics_from_ranks(np.concatenate((ranks["head"], ranks["tail"])))
            validated_at = perf_counter()
            round_number = round_index + 1
            if best_metrics is None or metrics["mrr"] > best_metrics["mrr"]:
                best_metrics, best_round = metrics, round_number
                save_best(checkpoint, model, state, dataset, audit, best_round, best_metrics, training)
            writer.write_metrics({
                "round": round_number, "participant_count": topology.participant_count,
                "edge_group_count": len(edges), "local_positive_examples": examples,
                "train_loss": weighted_loss / examples, **{"val_" + key: value for key, value in metrics.items()},
                "best_validation_mrr": best_metrics["mrr"],
                "train_and_aggregate_seconds": validation_started - round_started,
                "validation_seconds": validated_at - validation_started,
                "round_seconds": perf_counter() - round_started,
            })
            writer.write_topology({
                "round": round_number, **schedule_record(topology),
                "participant_count": topology.participant_count,
                "contributor_ids": merged.contributor_ids,
                "active_rows": {name: int((values > 0).sum()) for name, values in merged.row_denominators.items()},
            })
            print(
                "{} 第 {}/{} 轮，参与 {}，训练损失 {:.6f}，验证 MRR {:.6f}，最佳轮 {}".format(
                    prepared.case.name, round_number, training.rounds, topology.participant_count,
                    weighted_loss / examples, metrics["mrr"], best_round,
                ),
                flush=True,
            )
        summary = {
            "status": "completed",
            "rounds_completed": training.rounds,
            "best_round": best_round,
            "best_validation": best_metrics,
            "final_validation": metrics,
            "model": model.specification(),
            "checkpoint_sha256": file_sha256(checkpoint),
            "test_evaluation_performed": False,
            "audit": audit,
            "device": str(device),
            "elapsed_seconds": perf_counter() - started,
        }
        staged_summary = writer.write_json("summary.json.partial", summary)
        staged_summary.replace(result_dir / "summary.json")
    return summary
