"""使用单位模复数关系计算 RotatE 距离。"""

import math

import torch
from torch import nn


class RotatE(nn.Module):
    """以交错的实部和虚部保存实体，以连续的实数参数保存关系相位。"""

    model_type = "rotate"
    phase_parameterization = "continuous_scaled_by_pi_over_embedding_range"
    entity_layout = "interleaved_real_imaginary"

    def __init__(self, num_entities: int, num_relations: int, embedding_dim: int, gamma: float):
        """按原版 RotatE 的尺度初始化 FP32 实体和关系参数。"""
        super().__init__()
        if min(num_entities, num_relations, embedding_dim) <= 0 or not math.isfinite(gamma) or gamma <= 0:
            raise ValueError("RotatE 的实体数、关系数、复数维度和 gamma 必须为正")
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.gamma = gamma
        self.embedding_range = (gamma + 2.0) / embedding_dim
        self.entity_embeddings = nn.Embedding(num_entities, 2 * embedding_dim, dtype=torch.float32)
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim, dtype=torch.float32)
        for parameter in self.parameters():
            nn.init.uniform_(parameter, -self.embedding_range, self.embedding_range)

    def entities(self, ids: torch.Tensor) -> torch.Tensor:
        """将相邻的两个 FP32 数解释为每个复数坐标的实部和虚部。"""
        values = self.entity_embeddings(ids)
        return torch.view_as_complex(values.reshape(*ids.shape, self.embedding_dim, 2))

    def rotations(self, ids: torch.Tensor) -> torch.Tensor:
        """只在打分时把连续相位参数变换为单位圆上的复数。"""
        angles = self.relation_embeddings(ids) * (math.pi / self.embedding_range)
        return torch.complex(torch.cos(angles), torch.sin(angles))

    def score_triples(self, triples: torch.Tensor) -> torch.Tensor:
        """计算指定三元组的距离，原始距离越小表示越可信。"""
        head, relation, tail = triples.unbind(dim=-1)
        return self.distances(self.entities(head) * self.rotations(relation), self.entities(tail))

    def prediction(self, triples: torch.Tensor, predict_head: bool) -> torch.Tensor:
        """返回给定另一端实体和关系时，候选实体在复空间中的预测向量。"""
        head, relation, tail = triples.unbind(dim=-1)
        rotation = self.rotations(relation)
        if predict_head:
            return self.entities(tail) * rotation.conj()
        return self.entities(head) * rotation

    @staticmethod
    def distances(prediction: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """对各复数坐标的欧氏距离求和，并支持查询与候选广播。"""
        return (prediction - candidates).abs().sum(dim=-1)

    def specification(self) -> dict:
        """返回仅凭检查点即可重建模型的版本化描述。"""
        return {
            "type": self.model_type,
            "embedding_dim": self.embedding_dim,
            "gamma": self.gamma,
            "phase_parameterization": self.phase_parameterization,
            "entity_layout": self.entity_layout,
        }

    @classmethod
    def from_specification(cls, specification: dict, num_entities: int, num_relations: int):
        """校验模型描述并重建检查点的实体与关系张量结构。"""
        model = cls(num_entities, num_relations, specification["embedding_dim"], specification["gamma"])
        if model.specification() != specification:
            raise ValueError("检查点的 RotatE 模型描述不兼容")
        return model
