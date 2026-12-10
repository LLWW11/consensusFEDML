"""生成和读取按原始训练行冻结的 METIS 客户端划分。"""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .data import KnowledgeGraphDataset
from .federated_data import (
    METIS_BALANCED,
    FederatedKnowledgeGraphData,
    _build_partitions_from_row_indices,
    _partition_hash,
)
from .graph_semantic_partition import semantic_graph_statistics


def _load_bounds(row_count: int, client_count: int, tolerance: float):
    """从平均行数计算闭区间，并拒绝无法满足的整数约束。"""
    if not 1 <= client_count <= row_count or not 0 <= tolerance < 1:
        raise ValueError("METIS 客户端数量或行数容差无效")
    average = row_count / client_count
    lower = max(1, math.ceil(average * (1 - tolerance)))
    upper = math.floor(average * (1 + tolerance))
    if not lower * client_count <= row_count <= upper * client_count:
        raise ValueError("METIS 行数容差无法得到整数分区")
    return lower, upper


def _weighted_entity_graph(endpoints):
    """按全局实体 ID 生成加权 CSR，并保留无向多重边的原始频数。"""
    neighbors = defaultdict(Counter)
    degrees = Counter()
    for head, tail in endpoints:
        degrees.update((head, tail))
        # 自环保留在训练行和度数中，避免传入 METIS 的自环限制。
        if head != tail:
            neighbors[head][tail] += 1
            neighbors[tail][head] += 1
    entities = sorted(degrees)
    vertex_ids = {entity: index for index, entity in enumerate(entities)}
    offsets = [0]
    adjacency = []
    edge_weights = []
    for entity in entities:
        for neighbor, weight in sorted(neighbors[entity].items()):
            adjacency.append(vertex_ids[neighbor])
            edge_weights.append(weight)
        offsets.append(len(adjacency))
    return entities, offsets, adjacency, [degrees[entity] for entity in entities], edge_weights


def _assign_training_rows(endpoints, owner, client_count, bounds):
    """先分配块内和跨块行，再以实体副本增量为代价修复负载。"""
    client_rows = [set() for _ in range(client_count)]
    cut_rows = []
    for row, (head, tail) in enumerate(endpoints):
        if owner[head] == owner[tail]:
            client_rows[owner[head]].add(row)
        else:
            cut_rows.append(row)
    for row in cut_rows:
        head, tail = endpoints[row]
        target = min((owner[head], owner[tail]), key=lambda client: (len(client_rows[client]), client))
        client_rows[target].add(row)

    lower, upper = bounds
    if all(lower <= len(rows) <= upper for rows in client_rows):
        return [sorted(rows) for rows in client_rows], len(cut_rows), 0

    # 大数据集可能需要迁移数万行，批量计算代价以保留原来的逐行选择顺序。
    endpoint_ids = np.asarray(endpoints, dtype=np.intp)
    entity_count = max(owner) + 1
    entity_owner = np.full(entity_count, -1, dtype=np.intp)
    for entity, client in owner.items():
        entity_owner[entity] = client
    entity_counts = np.zeros((client_count, entity_count), dtype=np.int32)
    for client, rows in enumerate(client_rows):
        heads, tails = endpoint_ids[np.fromiter(rows, dtype=np.intp, count=len(rows))].T
        np.add.at(entity_counts[client], heads, 1)
        np.add.at(entity_counts[client], tails[heads != tails], 1)

    moves = 0
    while True:
        donor = max(range(client_count), key=lambda client: (len(client_rows[client]), -client))
        target = min(range(client_count), key=lambda client: (len(client_rows[client]), client))
        if len(client_rows[donor]) <= upper and len(client_rows[target]) >= lower:
            break

        # 总行数在可行区间内，把一行从最重块交给最轻块会收敛到上下界。
        source = client_rows[donor]
        candidates = np.fromiter(source, dtype=np.intp, count=len(source))
        heads, tails = endpoint_ids[candidates].T
        affinity = (entity_owner[heads] == target) | (entity_owner[tails] == target)
        if affinity.any():
            candidates, heads, tails = candidates[affinity], heads[affinity], tails[affinity]
        donor_counts, target_counts = entity_counts[donor], entity_counts[target]
        head_delta = (target_counts[heads] == 0).astype(np.int8) - (donor_counts[heads] == 1)
        tail_delta = (target_counts[tails] == 0).astype(np.int8) - (donor_counts[tails] == 1)
        copy_delta = head_delta + np.where(heads != tails, tail_delta, 0)
        row = int(candidates[copy_delta == copy_delta.min()].min())
        client_rows[donor].remove(row)
        client_rows[target].add(row)
        for entity in set(endpoints[row]):
            donor_counts[entity] -= 1
            target_counts[entity] += 1
        moves += 1
    return [sorted(rows) for rows in client_rows], len(cut_rows), moves


def build_metis_artifact(dataset: KnowledgeGraphDataset, manifest_hash: str,
                         client_count: int, seed: int, tolerance: float) -> dict:
    """调用 PyMetis 生成分区文件内容及可复验的分区哈希。"""
    from importlib.metadata import version
    import pymetis

    endpoints = [tuple(pair) for pair in dataset.train_triples[:, (0, 2)].tolist()]
    bounds = _load_bounds(len(endpoints), client_count, tolerance)
    entities, offsets, adjacency, vertex_weights, edge_weights = _weighted_entity_graph(endpoints)
    # METIS 使用千分比约束；三元组负载的最终验收由训练行修复负责。
    ufactor = round(tolerance * 1000)
    result = pymetis.part_graph(
        client_count,
        adjacency=pymetis.CSRAdjacency(offsets, adjacency),
        vweights=vertex_weights,
        eweights=edge_weights,
        recursive=False,
        options=pymetis.Options(seed=seed, ufactor=ufactor, ncuts=1),
    )
    # 用每块最小的全局实体 ID 排序，消除 METIS 原始标签的任意排列。
    canonical = {}
    owner = {}
    for entity, label in zip(entities, result.vertex_part):
        owner[entity] = canonical.setdefault(label, len(canonical))
    if len(owner) != len(entities) or len(canonical) != client_count:
        raise ValueError("METIS 未返回完整的非空实体分块")
    rows, cut_rows, moves = _assign_training_rows(endpoints, owner, client_count, bounds)
    partitions = _build_partitions_from_row_indices(dataset, rows)
    return {
        "schema_version": 1,
        "strategy": METIS_BALANCED,
        "dataset": dataset.dataset_name,
        "data_manifest_sha256": manifest_hash,
        "train_row_count": len(endpoints),
        "client_count": client_count,
        "seed": seed,
        "load_tolerance": tolerance,
        "partition_hash": _partition_hash(partitions),
        "generation": {
            "pymetis_version": version("pymetis"),
            "method": "kway",
            "ufactor": ufactor,
            "ncuts": 1,
            "train_entity_count": len(entities),
            "training_rows_crossing_metis_blocks": cut_rows,
            "load_repair_moves": moves,
        },
        "client_rows": rows,
    }


def load_frozen_metis_partition(path: Path, artifact_hash: str, dataset: KnowledgeGraphDataset,
                                manifest_hash: str, client_count: int, seed: int,
                                tolerance: float, domain_extractor: str) -> FederatedKnowledgeGraphData:
    """验证冻结文件和每条训练行，再使用 V6 原有数据表示重建分区。"""
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != artifact_hash:
        raise ValueError("METIS 冻结分区文件的 SHA-256 不匹配")
    artifact = json.loads(contents)
    row_count = len(dataset.train_triples)
    expected = {
        "schema_version": 1,
        "strategy": METIS_BALANCED,
        "dataset": dataset.dataset_name,
        "data_manifest_sha256": manifest_hash,
        "train_row_count": row_count,
        "client_count": client_count,
        "seed": seed,
        "load_tolerance": tolerance,
    }
    if any(artifact.get(key) != value for key, value in expected.items()):
        raise ValueError("METIS 冻结分区与数据或训练配方不一致")
    rows = artifact["client_rows"]
    if not isinstance(rows, list) or len(rows) != client_count or any(not isinstance(group, list) for group in rows):
        raise ValueError("METIS 冻结分区客户端数不匹配")
    combined = [row for group in rows for row in group]
    if any(type(row) is not int for row in combined) or sorted(combined) != list(range(row_count)):
        raise ValueError("METIS 冻结分区包含重复、缺失或越界训练行")
    lower, upper = _load_bounds(row_count, client_count, tolerance)
    if any(not lower <= len(group) <= upper for group in rows):
        raise ValueError("METIS 冻结分区超出训练三元组负载容差")
    partitions = _build_partitions_from_row_indices(dataset, rows)
    partition_hash = _partition_hash(partitions)
    if partition_hash != artifact["partition_hash"]:
        raise ValueError("METIS 冻结分区的训练内容哈希不匹配")
    metadata = semantic_graph_statistics(dataset, partitions, None, domain_extractor)
    metadata.update(
        domain_extractor=domain_extractor,
        partition_file_sha256=artifact_hash,
        metis_generation=artifact["generation"],
    )
    return FederatedKnowledgeGraphData(
        dataset, partitions, METIS_BALANCED, seed, partition_hash,
        load_tolerance=tolerance, partition_metadata=metadata,
    )
