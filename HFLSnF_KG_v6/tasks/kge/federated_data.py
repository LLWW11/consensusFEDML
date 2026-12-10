"""知识图谱客户端分区类型、互斥头实体和关系分层划分。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .data import KnowledgeGraphDataset


SEMANTIC_DOMAIN_GRAPH_LOCAL_BALANCED = (
    "semantic_domain_graph_local_balanced"
)
METIS_BALANCED = "metis_balanced"


@dataclass(frozen=True)
class KnowledgeGraphClientPartition:
    """保存一个知识客户端独占的训练三元组及局部知识范围。"""

    client_id: int
    train_triples: torch.Tensor
    head_entity_ids: torch.Tensor
    entity_ids: torch.Tensor
    relation_ids: torch.Tensor

    def __post_init__(self) -> None:
        """校验客户端编号、训练三元组和知识范围张量。"""

        if int(self.client_id) < 0:
            raise ValueError("知识客户端编号不能小于0")
        if (
            self.train_triples.dtype != torch.long
            or self.train_triples.ndim != 2
            or self.train_triples.shape[1] != 3
        ):
            raise ValueError("客户端训练三元组必须是形状[N, 3]的long张量")
        if int(self.train_triples.shape[0]) <= 0:
            raise ValueError("知识客户端不能没有训练三元组")
        for field_name, values in (
            ("head_entity_ids", self.head_entity_ids),
            ("entity_ids", self.entity_ids),
            ("relation_ids", self.relation_ids),
        ):
            if values.dtype != torch.long or values.ndim != 1:
                raise ValueError("{}必须是一维long张量".format(field_name))
            if int(values.numel()) <= 0:
                raise ValueError("{}不能为空".format(field_name))
        expected_values = (
            (
                "head_entity_ids",
                torch.unique(self.train_triples[:, 0], sorted=True),
                self.head_entity_ids,
            ),
            (
                "entity_ids",
                torch.unique(
                    self.train_triples[:, (0, 2)], sorted=True
                ),
                self.entity_ids,
            ),
            (
                "relation_ids",
                torch.unique(self.train_triples[:, 1], sorted=True),
                self.relation_ids,
            ),
        )
        for field_name, expected, actual in expected_values:
            if not torch.equal(
                expected.detach().cpu(),
                actual.detach().cpu(),
            ):
                raise ValueError(
                    "{}必须与客户端训练三元组中的实际编号一致".format(
                        field_name
                    )
                )

    @property
    def triple_count(self) -> int:
        """返回客户端持有的正训练三元组数量。"""

        return int(self.train_triples.shape[0])

    def summary(self) -> Dict[str, object]:
        """返回适合写入分区摘要的客户端统计。"""

        return {
            "client_id": int(self.client_id),
            "triple_count": self.triple_count,
            "head_entity_count": int(self.head_entity_ids.numel()),
            "entity_count": int(self.entity_ids.numel()),
            "relation_count": int(self.relation_ids.numel()),
        }


@dataclass(frozen=True)
class FederatedKnowledgeGraphData:
    """保存完整知识图谱和互不重复的客户端训练分区。"""

    dataset: KnowledgeGraphDataset
    partitions: Tuple[KnowledgeGraphClientPartition, ...]
    partition_strategy: str
    partition_seed: int
    partition_hash: str
    load_tolerance: Optional[float] = None
    search_restarts: Optional[int] = None
    search_seed: Optional[int] = None
    partition_metadata: Optional[Dict[str, object]] = None

    def __post_init__(self) -> None:
        """校验客户端编号连续且训练三元组严格无重复无遗漏。"""

        if not self.partitions:
            raise ValueError("联邦知识图谱至少需要一个客户端分区")
        normalized_strategy = str(self.partition_strategy).strip().lower()
        if normalized_strategy not in (SEMANTIC_DOMAIN_GRAPH_LOCAL_BALANCED, METIS_BALANCED):
            raise ValueError("未知的第六版客户端划分策略")
        if normalized_strategy != self.partition_strategy:
            raise ValueError("客户端划分策略必须使用规范化小写名称")
        client_ids = [int(partition.client_id) for partition in self.partitions]
        if client_ids != list(range(len(self.partitions))):
            raise ValueError("知识客户端编号必须从0开始连续排列")
        combined = torch.cat(
            [partition.train_triples for partition in self.partitions], dim=0
        )
        source_rows = sorted(map(tuple, self.dataset.train_triples.tolist()))
        combined_rows = list(map(tuple, combined.tolist()))
        if len(combined_rows) != len(set(combined_rows)):
            raise ValueError("客户端分区之间包含重复训练三元组")
        if sorted(combined_rows) != source_rows:
            raise ValueError("客户端分区没有完整覆盖训练三元组")

        if not isinstance(self.partition_metadata, dict):
            raise ValueError("客户端划分缺少分区元数据")
        if normalized_strategy == METIS_BALANCED:
            return
        required_fields = (
            "domain_extractor",
            "client_primary_domains",
        )
        if any(
            field not in self.partition_metadata
            for field in required_fields
        ):
            raise ValueError("图语义划分元数据字段不完整")
        if len(
            self.partition_metadata["client_primary_domains"]
        ) != len(self.partitions):
            raise ValueError("客户端主域数量必须与客户端数量一致")

    @property
    def client_count(self) -> int:
        """返回联邦知识客户端数量。"""

        return len(self.partitions)

    @staticmethod
    def _overlap_statistics(
        partitions: Sequence[KnowledgeGraphClientPartition],
    ) -> Dict[str, float]:
        """计算客户端实体集合两两Jaccard重叠统计。"""

        entity_sets = [
            set(int(value) for value in partition.entity_ids.tolist())
            for partition in partitions
        ]
        overlaps = []
        for left_index in range(len(entity_sets)):
            for right_index in range(left_index + 1, len(entity_sets)):
                union = entity_sets[left_index].union(entity_sets[right_index])
                intersection = entity_sets[left_index].intersection(
                    entity_sets[right_index]
                )
                overlaps.append(
                    float(len(intersection)) / float(len(union))
                    if union
                    else 0.0
                )
        if not overlaps:
            return {
                "entity_jaccard_mean": 0.0,
                "entity_jaccard_min": 0.0,
                "entity_jaccard_max": 0.0,
            }
        return {
            "entity_jaccard_mean": float(np.mean(overlaps)),
            "entity_jaccard_min": float(np.min(overlaps)),
            "entity_jaccard_max": float(np.max(overlaps)),
        }

    @staticmethod
    def _coverage_map(
        partitions: Sequence[KnowledgeGraphClientPartition],
        field_name: str,
    ) -> Dict[int, int]:
        """返回每个知识编号覆盖的客户端数量。"""

        coverage: Dict[int, int] = {}
        for partition in partitions:
            values = getattr(partition, field_name)
            for value in values.tolist():
                normalized_value = int(value)
                coverage[normalized_value] = (
                    coverage.get(normalized_value, 0) + 1
                )
        return coverage

    @classmethod
    def _coverage_counts(
        cls,
        partitions: Sequence[KnowledgeGraphClientPartition],
        field_name: str,
    ) -> List[int]:
        """统计每个知识编号出现在多少个客户端的局部集合中。"""

        return list(
            cls._coverage_map(partitions, field_name).values()
        )

    @staticmethod
    def _normalized_overlap(
        coverage_counts: Sequence[int],
        client_count: int,
    ) -> float:
        """把知识编号的平均客户端覆盖数归一化到零至一。"""

        if not coverage_counts or int(client_count) <= 1:
            return 0.0
        replication_factor = float(np.mean(coverage_counts))
        return (
            (replication_factor - 1.0)
            / float(int(client_count) - 1)
        )

    @classmethod
    def _coverage_statistics(
        cls,
        partitions: Sequence[KnowledgeGraphClientPartition],
    ) -> Dict[str, object]:
        """汇总头实体、全部实体和关系的跨客户端覆盖程度。"""

        head_counts = cls._coverage_counts(
            partitions, "head_entity_ids"
        )
        entity_counts = cls._coverage_counts(partitions, "entity_ids")
        relation_counts = cls._coverage_counts(
            partitions, "relation_ids"
        )
        entity_replication_factor = float(np.mean(entity_counts))
        relation_replication_factor = float(np.mean(relation_counts))
        client_count = len(partitions)
        return {
            "head_entity_unique_count": len(head_counts),
            "head_entity_client_count_min": int(min(head_counts)),
            "head_entity_client_count_mean": float(
                np.mean(head_counts)
            ),
            "head_entity_client_count_max": int(max(head_counts)),
            "head_entity_multi_client_fraction": float(
                np.mean(
                    [
                        1.0 if count > 1 else 0.0
                        for count in head_counts
                    ]
                )
            ),
            "entity_unique_count": len(entity_counts),
            "entity_client_count_min": int(min(entity_counts)),
            "entity_client_count_mean": float(
                np.mean(entity_counts)
            ),
            "entity_client_count_max": int(max(entity_counts)),
            "entity_client_count_median": float(
                np.median(entity_counts)
            ),
            "entity_client_count_p90": float(
                np.percentile(entity_counts, 90)
            ),
            "entity_replication_factor": entity_replication_factor,
            "entity_normalized_overlap": cls._normalized_overlap(
                entity_counts, client_count
            ),
            "entity_multi_client_fraction": float(
                np.mean(
                    [
                        1.0 if count > 1 else 0.0
                        for count in entity_counts
                    ]
                )
            ),
            "relation_unique_count": len(relation_counts),
            "relation_client_count_min": int(min(relation_counts)),
            "relation_client_count_mean": float(
                np.mean(relation_counts)
            ),
            "relation_client_count_max": int(max(relation_counts)),
            "relation_client_count_median": float(
                np.median(relation_counts)
            ),
            "relation_client_count_p90": float(
                np.percentile(relation_counts, 90)
            ),
            "relation_replication_factor": relation_replication_factor,
            "relation_normalized_overlap": cls._normalized_overlap(
                relation_counts, client_count
            ),
        }

    @classmethod
    def _boundary_statistics(
        cls,
        partitions: Sequence[KnowledgeGraphClientPartition],
    ) -> Dict[str, float]:
        """统计共享实体及其关联正训练三元组的比例。"""

        entity_coverage = cls._coverage_map(partitions, "entity_ids")
        shared_entities = {
            entity_id
            for entity_id, count in entity_coverage.items()
            if int(count) > 1
        }
        total_triples = 0
        shared_triples = 0
        entity_frequency: Dict[int, int] = {}
        for partition in partitions:
            for head, _, tail in partition.train_triples.tolist():
                normalized_head = int(head)
                normalized_tail = int(tail)
                total_triples += 1
                if (
                    normalized_head in shared_entities
                    or normalized_tail in shared_entities
                ):
                    shared_triples += 1
                entity_frequency[normalized_head] = (
                    entity_frequency.get(normalized_head, 0) + 1
                )
                entity_frequency[normalized_tail] = (
                    entity_frequency.get(normalized_tail, 0) + 1
                )
        client_count = len(partitions)
        weighted_denominator = float(sum(entity_frequency.values()))
        weighted_numerator = float(
            sum(
                entity_frequency[entity_id]
                * (int(entity_coverage[entity_id]) - 1)
                for entity_id in entity_frequency
            )
        )
        normalized_denominator = (
            weighted_denominator * float(max(client_count - 1, 1))
        )
        return {
            "shared_entity_count": len(shared_entities),
            "shared_entity_fraction": (
                float(len(shared_entities)) / float(len(entity_coverage))
                if entity_coverage
                else 0.0
            ),
            "shared_entity_triple_fraction": (
                float(shared_triples) / float(total_triples)
                if total_triples
                else 0.0
            ),
            "frequency_weighted_entity_normalized_overlap": (
                weighted_numerator / normalized_denominator
                if normalized_denominator > 0.0
                else 0.0
            ),
        }

    @staticmethod
    def _relation_balance_statistics(
        partitions: Sequence[KnowledgeGraphClientPartition],
        num_relations: int,
    ) -> Dict[str, float]:
        """计算每个关系在客户端之间的三元组数量极差。"""

        per_client_counts = []
        for partition in partitions:
            counts = torch.bincount(
                partition.train_triples[:, 1].detach().cpu(),
                minlength=int(num_relations),
            )
            per_client_counts.append(counts.to(dtype=torch.float64))
        count_matrix = torch.stack(per_client_counts, dim=0)
        relation_imbalances = (
            count_matrix.max(dim=0).values
            - count_matrix.min(dim=0).values
        )
        return {
            "relation_triple_count_imbalance_mean": float(
                relation_imbalances.mean().item()
            ),
            "relation_triple_count_imbalance_max": float(
                relation_imbalances.max().item()
            ),
        }

    def summary(self) -> Dict[str, object]:
        """返回数据集、划分方法、负载和实体重叠摘要。"""

        triple_counts = [
            partition.triple_count for partition in self.partitions
        ]
        mean_triple_count = float(np.mean(triple_counts))
        std_triple_count = float(np.std(triple_counts))
        max_relative_load_deviation = max(
            abs(float(count) - mean_triple_count) / mean_triple_count
            for count in triple_counts
        )
        summary: Dict[str, object] = {
            "dataset": self.dataset.dataset_name,
            "partition_strategy": self.partition_strategy,
            "partition_seed": int(self.partition_seed),
            "partition_hash": self.partition_hash,
            "client_count": self.client_count,
            "total_train_triple_count": int(sum(triple_counts)),
            "min_client_triple_count": int(min(triple_counts)),
            "max_client_triple_count": int(max(triple_counts)),
            "mean_client_triple_count": mean_triple_count,
            "std_client_triple_count": std_triple_count,
            "client_triple_count_cv": (
                std_triple_count / mean_triple_count
            ),
            "max_relative_load_deviation": float(
                max_relative_load_deviation
            ),
            **self._overlap_statistics(self.partitions),
            **self._coverage_statistics(self.partitions),
            **self._boundary_statistics(self.partitions),
            **self._relation_balance_statistics(
                self.partitions,
                self.dataset.num_relations,
            ),
            "clients": [
                partition.summary() for partition in self.partitions
            ],
        }
        if self.partition_metadata is not None:
            summary.update(dict(self.partition_metadata))
        return summary


def _partition_hash(
    partitions: Sequence[KnowledgeGraphClientPartition],
) -> str:
    """计算客户端编号和有序三元组内容的SHA-256划分指纹。"""

    digest = hashlib.sha256()
    for partition in partitions:
        digest.update(
            int(partition.client_id).to_bytes(
                8, byteorder="little", signed=False
            )
        )
        contiguous = partition.train_triples.detach().cpu().contiguous()
        digest.update(contiguous.numpy().tobytes())
    return digest.hexdigest()


def _build_partitions_from_row_indices(
    dataset: KnowledgeGraphDataset,
    client_row_indices: Sequence[Sequence[int]],
) -> Tuple[KnowledgeGraphClientPartition, ...]:
    """把每个客户端的训练集行号转换为完整分区对象。"""

    partitions = []
    for client_id, raw_row_indices in enumerate(client_row_indices):
        row_indices = sorted(int(value) for value in raw_row_indices)
        if not row_indices:
            raise ValueError(
                "关系分层后客户端{}没有训练三元组".format(client_id)
            )
        local_triples = dataset.train_triples.index_select(
            0, torch.tensor(row_indices, dtype=torch.long)
        )
        # 三类局部编号都从最终三元组重新计算，避免分配元数据漂移。
        local_heads = torch.unique(local_triples[:, 0], sorted=True)
        local_entities = torch.unique(
            local_triples[:, (0, 2)], sorted=True
        )
        local_relations = torch.unique(
            local_triples[:, 1], sorted=True
        )
        partitions.append(
            KnowledgeGraphClientPartition(
                client_id=client_id,
                train_triples=local_triples,
                head_entity_ids=local_heads,
                entity_ids=local_entities,
                relation_ids=local_relations,
            )
        )
    return tuple(partitions)


def _maximum_relative_load_deviation(
    client_loads: Sequence[int],
) -> float:
    """计算客户端三元组数量相对全局均值的最大偏差。"""

    mean_load = float(np.mean(client_loads))
    if mean_load <= 0.0:
        return 0.0
    return max(
        abs(float(load) - mean_load) / mean_load
        for load in client_loads
    )
