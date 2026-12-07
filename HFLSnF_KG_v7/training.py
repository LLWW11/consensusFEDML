"""回放冻结 Metro 分组并训练带 HGNN 聚合的联邦 RotatE。"""

import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .core.aggregation import RowCountWeightedFedAvgAggregator
from .core.hypergraph import (
    AGGREGATION, EntityHypergraph, EntityWeightNetwork, HypergraphCalibration, reweight_entity_counts,
)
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


def save_checkpoint(path: Path, payload: dict) -> None:
    """先写入并刷盘临时检查点，再原子替换上一份完整检查点。"""
    staging = path.with_suffix(".pt.partial")
    try:
        with staging.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        staging.replace(path)
    finally:
        if staging.exists():
            staging.unlink()


def save_best(path: Path, model: RotatE, state: dict, dataset, audit: dict, round_number: int,
              validation: dict, training: TrainingConfig, entity_degree: torch.Tensor) -> None:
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
        "entity_client_degree": entity_degree,
    }
    save_checkpoint(path, payload)


def load_progress(path: Path, binding: dict, model: RotatE, hgnn, hgnn_optimizer) -> dict:
    """读取已提交轮的进度、两份模型和可重建的日志，并验证实验合同。"""
    progress = torch.load(str(path), map_location="cpu", weights_only=True)
    if progress["schema_version"] != 2:
        raise ValueError("不支持的续训检查点版本")
    metadata = json.loads(progress["metadata_json"])
    if metadata["binding"] != binding:
        raise ValueError("续训检查点与当前数据、调度或训练配置不一致")
    history = metadata["history"]
    latest_round = metadata["round"]
    best_round = metadata["best_round"]
    if not 1 <= best_round <= latest_round <= binding["training"]["rounds"] or len(history) != latest_round:
        raise ValueError("续训检查点的最佳轮次或已提交轮次无效")
    for index, entry in enumerate(history, start=1):
        if entry["metrics"]["round"] != index or entry["topology"]["round"] != index:
            raise ValueError("续训检查点的日志轮次不连续")
    if (metadata["best_metrics"]["mrr"] != history[best_round - 1]["metrics"]["val_mrr"]
            or metadata["last_metrics"]["mrr"] != history[-1]["metrics"]["val_mrr"]):
        raise ValueError("续训检查点的验证指标与日志不一致")
    reference = model.state_dict()
    for name in ("latest_state_dict", "best_state_dict"):
        values = progress[name]
        if values.keys() != reference.keys() or any(
            values[key].shape != tensor.shape or values[key].dtype != tensor.dtype
            for key, tensor in reference.items()
        ):
            raise ValueError("续训检查点的模型结构不一致")
        ensure_finite_state(values)
    ensure_finite_state(progress["hgnn_state_dict"])
    hgnn.load_state_dict(progress["hgnn_state_dict"])
    # 组参数从已校验的配置重建，避免旧 PyTorch 受限加载器读取 pickle 浮点元数据。
    hgnn_optimizer.load_state_dict({
        "state": progress["hgnn_optimizer_state"],
        "param_groups": hgnn_optimizer.state_dict()["param_groups"],
    })
    return {**metadata, "state": progress["latest_state_dict"], "best_state": progress["best_state_dict"]}


def train_experiment(prepared: PreparedExperiment, result_dir: Path, device: torch.device,
                     *, checkpoint_each_round: bool = False, capture_factory=None) -> dict:
    """执行对应拓扑的联邦训练，按需从最近一次完整通信轮恢复。"""
    started = perf_counter()
    training = prepared.training
    dataset = prepared.federated_data.dataset
    binding = prepared.binding()
    audit = binding["audit"]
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
    hypergraph = EntityHypergraph(partitions, dataset.num_entities)
    # 单独初始化 HGNN，不改变 V6 的本地训练与模型随机流。
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(training.seed + 1703)
        hgnn = EntityWeightNetwork(prepared.hgnn.hidden_dim)
    hgnn_optimizer = torch.optim.Adam(hgnn.parameters(), lr=prepared.hgnn.learning_rate)
    calibration = HypergraphCalibration(dataset, prepared.hgnn, training.seed)
    best_state = None
    best_metrics, best_round = None, 0
    checkpoint = result_dir / "model_best.pt"
    latest = result_dir / "model_latest.pt"
    history = []
    first_round = 0
    previous_seconds = 0.0
    if checkpoint_each_round and latest.is_file():
        progress = load_progress(latest, binding, model, hgnn, hgnn_optimizer)
        first_round = progress["round"]
        state, best_state = progress["state"], progress["best_state"]
        best_metrics, best_round = progress["best_metrics"], progress["best_round"]
        metrics = progress["last_metrics"]
        history = progress["history"]
        previous_seconds = progress["elapsed_seconds"]
        del progress
        # 本地 Adam 每次参与时重置，负采样和打乱的随机种子由轮次和客户端决定。
        print("{} 已提交 {} 轮，从下一未提交轮继续".format(prepared.case.name, first_round), flush=True)
    with ExperimentResultWriter(result_dir, "dynamic_topology_schedule.jsonl") as writer:
        writer.write_json("config_snapshot.json", {
            "case": binding["case"], "training": binding["training"], "model": model.specification(),
            "architecture": prepared.case.architecture, "snf_enabled": prepared.case.snf_enabled,
            "server_optimizer": "fedavg",
            "aggregation": AGGREGATION, "hgnn": binding["hgnn"], "local_optimizer": "adam_reset",
            "local_objective": "bidirectional_self_adversarial", "device": str(device),
        })
        writer.write_json("dataset_summary.json", audit["dataset"])
        writer.write_json("input_contract.json", audit)
        writer.write_json("client_partition_summary.json", prepared.federated_data.summary())
        writer.write_json("topology_metadata.json", prepared.topology_metadata)
        writer.write_json("dynamic_participation_summary.json", prepared.schedule)
        # 检查点先提交，日志之后写。重启时重建已提交日志，覆盖掉可能的半行。
        for entry in history:
            writer.write_metrics(entry["metrics"])
            writer.write_topology(entry["topology"])
        for round_index in range(first_round, training.rounds):
            topology = prepared.topologies[round_index]
            round_started = perf_counter()
            hgnn_started = perf_counter()
            incidence = hypergraph.activate(topology.active_client_indexes)
            probe = calibration.start(round_index, hypergraph, incidence)
            with torch.no_grad():
                gates = hgnn(hypergraph, incidence)
            # 诊断批次仅在最后一轮保留原始更新，普通训练不增加缓存。
            capture = None
            if capture_factory is not None and round_index == training.rounds - 1:
                capture = capture_factory(state, incidence, gates)
            hgnn_seconds = perf_counter() - hgnn_started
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
                hgnn_started = perf_counter()
                for update in updates:
                    if capture is not None:
                        capture.record(update)
                    probe.record(update)
                    reweight_entity_counts(update, incidence, gates)
                hgnn_seconds += perf_counter() - hgnn_started
                edges.append(aggregator.accumulate(updates))
                for update in updates:
                    count = update.local_metrics["positive_examples"]
                    weighted_loss += update.local_metrics["train_loss"] * count
                    examples += count
                del update, updates
            merged = aggregator.merge(edges)
            state = aggregator.finalize(merged, state)
            # 客户端行已在边缘归并。校准只读取留下的少量行，并影响下一轮。
            hgnn_started = perf_counter()
            probe_loss = calibration.step(probe, hypergraph, hgnn, hgnn_optimizer, state, model,
                                          training.adversarial_temperature)
            del probe
            ensure_finite_state(hgnn.state_dict())
            if capture is not None:
                # 先落盘再提交末轮，便于意外中断时从上一轮重新采集。
                capture.save(result_dir / "updates.pt", prepared, hgnn, "actual_last_round", device)
                del capture
            hgnn_seconds += perf_counter() - hgnn_started
            ensure_finite_state(state)
            model.load_state_dict(state)
            validation_started = perf_counter()
            ranks = evaluator.rank(model, validation, training.query_batch_size, training.candidate_batch_size)
            metrics = metrics_from_ranks(np.concatenate((ranks["head"], ranks["tail"])))
            validated_at = perf_counter()
            round_number = round_index + 1
            if best_metrics is None or metrics["mrr"] > best_metrics["mrr"]:
                best_metrics, best_round = metrics, round_number
                if checkpoint_each_round:
                    best_state = state
                else:
                    save_best(checkpoint, model, state, dataset, audit, best_round, best_metrics, training, hypergraph.degree)
            metric_row = {
                "round": round_number, "participant_count": topology.participant_count,
                "edge_group_count": len(topology.edge_node_ids), "local_positive_examples": examples,
                "train_loss": weighted_loss / examples, **{"val_" + key: value for key, value in metrics.items()},
                "best_validation_mrr": best_metrics["mrr"],
                "hgnn_calibration_loss": probe_loss,
                "hgnn_gate_mean": float(gates.mean()),
                "hgnn_gate_std": float(gates.std(unbiased=False)),
                "hgnn_seconds": hgnn_seconds,
                "train_and_aggregate_seconds": validation_started - round_started,
                "validation_seconds": validated_at - validation_started,
                "round_seconds": perf_counter() - round_started,
            }
            topology_row = {
                "round": round_number, **schedule_record(topology),
                "participant_count": topology.participant_count,
                "contributor_ids": merged.contributor_ids,
                "active_rows": {name: int((values > 0).sum()) for name, values in merged.row_denominators.items()},
            }
            if checkpoint_each_round:
                history.append({"metrics": metric_row, "topology": topology_row})
                metadata = {
                    "binding": binding, "round": round_number, "best_round": best_round,
                    "best_metrics": best_metrics, "last_metrics": metrics,
                    "history": history, "elapsed_seconds": previous_seconds + perf_counter() - started,
                }
                save_checkpoint(latest, {
                    "schema_version": 2, "metadata_json": json.dumps(metadata, ensure_ascii=False, allow_nan=False),
                    "latest_state_dict": state, "best_state_dict": best_state,
                    "hgnn_state_dict": hgnn.state_dict(),
                    "hgnn_optimizer_state": hgnn_optimizer.state_dict()["state"],
                })
            writer.write_metrics(metric_row)
            writer.write_topology(topology_row)
            print(
                "{} 第 {}/{} 轮，参与 {}，训练损失 {:.6f}，验证 MRR {:.6f}，最佳轮 {}".format(
                    prepared.case.name, round_number, training.rounds, topology.participant_count,
                    weighted_loss / examples, metrics["mrr"], best_round,
                ),
                flush=True,
            )
        if checkpoint_each_round:
            save_best(checkpoint, model, best_state, dataset, audit, best_round, best_metrics, training, hypergraph.degree)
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
            "elapsed_seconds": previous_seconds + perf_counter() - started,
        }
        staged_summary = writer.write_json("summary.json.partial", summary)
        staged_summary.replace(result_dir / "summary.json")
    return summary
