"""用训练事实的客户端与实体关联学习可分级合并的逐行权重。"""

from dataclasses import dataclass
import math

import torch
from torch import nn

from .randomness import derive_client_seed
from ..tasks.kge.model import RotatE
from ..tasks.kge.negative_sampling import VectorizedFilteredNegativeSampler
from ..tasks.kge.objectives import self_adversarial_loss


ENTITY = "entity_embeddings.weight"
RELATION = "relation_embeddings.weight"
AGGREGATION = "entity_hgnn_row_weighted_v1"


@dataclass(frozen=True)
class HypergraphConfig:
    """配置独立于联邦本地训练的超图校准。"""

    hidden_dim: int = 32
    probe_pool_size: int = 4096
    probe_batch_size: int = 256
    negative_count: int = 8
    learning_rate: float = 0.001
    log_gate_penalty: float = 0.001

    def __post_init__(self):
        """校验模型规模、双向校准批次及优化参数。"""
        if (min(self.hidden_dim, self.negative_count) < 1 or self.probe_batch_size < 2
                or self.probe_batch_size % 2 or self.probe_pool_size < self.probe_batch_size):
            raise ValueError("HGNN 校准要求正的模型规模和偶数双向批次")
        if not (math.isfinite(self.learning_rate) and self.learning_rate > 0
                and math.isfinite(self.log_gate_penalty) and self.log_gate_penalty >= 0):
            raise ValueError("HGNN 优化参数无效")


@dataclass(frozen=True)
class RoundIncidence:
    """保存当前轮的稀疏关联和用于恢复客户端权重的切片。"""

    clients: torch.Tensor
    entities: torch.Tensor
    features: torch.Tensor
    degree: torch.Tensor
    by_client: dict


class EntityHypergraph:
    """从独占的训练分区构建客户端与全局实体之间的稀疏关联。"""

    def __init__(self, partitions, num_entities):
        """按全局客户端和实体顺序记录节点特征和头尾频次。"""
        clients, entities, features, node_features = [], [], [], []
        for client_id, partition in enumerate(partitions):
            if partition.client_id != client_id:
                raise ValueError("客户端分区必须按连续全局编号排列")
            triples = partition.train_triples
            ids = partition.entity_ids
            clients.append(torch.full_like(ids, client_id))
            entities.append(ids)
            heads = torch.bincount(triples[:, 0], minlength=num_entities)[ids]
            tails = torch.bincount(triples[:, 2], minlength=num_entities)[ids]
            features.append(torch.stack((heads, tails), dim=1).float().log1p())
            node_features.append([partition.triple_count, ids.numel(), partition.relation_ids.numel()])
        self.clients = torch.cat(clients)
        self.entities = torch.cat(entities)
        self.features = torch.cat(features)
        self.node_features = torch.tensor(node_features, dtype=torch.float32).log1p()
        self.degree = torch.bincount(self.entities, minlength=num_entities)

    def activate(self, active_clients):
        """只用本轮有贡献的客户端计算活动关联和实体度数。"""
        active = torch.zeros(len(self.node_features), dtype=torch.bool)
        active[list(active_clients)] = True
        selected = active[self.clients]
        clients, entities = self.clients[selected], self.entities[selected]
        degree = torch.bincount(entities, minlength=len(self.degree))
        by_client = {}
        start = 0
        client_ids, sizes = torch.unique_consecutive(clients, return_counts=True)
        for client, size in zip(client_ids.tolist(), sizes.tolist()):
            by_client[client] = slice(start, start + size)
            start += size
        return RoundIncidence(clients, entities, self.features[selected], degree, by_client)


def incidence_mean(messages, indexes, group_count, degree):
    """用索引累加计算每个节点或超边的消息均值。"""
    sums = messages.new_zeros((group_count, messages.shape[1]))
    sums.index_add_(0, indexes, messages)
    return sums / degree.clamp_min(1).to(messages.dtype).unsqueeze(1)


class EntityWeightNetwork(nn.Module):
    """进行一次客户端到实体再到客户端的非线性传播，输出逐关联系数。"""

    def __init__(self, hidden_dim):
        """初始化超图消息 MLP，使初始聚合等价于行计数加权。"""
        super().__init__()
        self.to_entity = nn.Sequential(nn.Linear(5, hidden_dim), nn.ReLU(),
                                       nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.from_entity = nn.Sequential(nn.Linear(hidden_dim + 2, hidden_dim), nn.ReLU(),
                                         nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.readout = nn.Sequential(nn.Linear(2 * hidden_dim + 5, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, graph, active):
        """给每条活动关联生成正系数，独占贡献固定为一。"""
        local = torch.cat((graph.node_features[active.clients], active.features), dim=1)
        entity_mean = incidence_mean(self.to_entity(local), active.entities, len(graph.degree), active.degree)
        degrees = torch.stack((graph.degree, active.degree), dim=1).float().log1p()
        entity_states = self.from_entity(torch.cat((entity_mean, degrees), dim=1))
        client_degree = torch.bincount(active.clients, minlength=len(graph.node_features))
        client_states = incidence_mean(entity_states[active.entities], active.clients,
                                       len(graph.node_features), client_degree)
        logits = self.readout(torch.cat((local, entity_states[active.entities],
                                         client_states[active.clients]), dim=1)).squeeze(1)
        gates = torch.exp(math.log(2.0) * torch.tanh(logits))
        return torch.where(active.degree[active.entities] > 1, gates, torch.ones_like(gates))


def reweight_entity_counts(update, active, gates):
    """就地替换本客户端实体有效权重，不修改原训练出现次数或关系权重。"""
    positions = active.by_client[update.client_id]
    entity_ids = active.entities[positions]
    counts = update.row_counts[ENTITY].clone()
    counts[entity_ids] *= gates[positions]
    update.row_counts = {**update.row_counts, ENTITY: counts}


class CalibrationRound:
    """缓存本轮辅助查询实际访问的、具有正计数的本地实体向量。"""

    def __init__(self, batches, graph, active):
        """压缩辅助查询的实体编号，保留原关系编号和原始正负事实。"""
        self.active = active
        facts = torch.cat([rows.reshape(-1, 3) for batch in batches for rows in batch])
        self.entity_ids = torch.unique(facts[:, (0, 2)])
        lookup = torch.full_like(graph.degree, -1)
        lookup[self.entity_ids] = torch.arange(len(self.entity_ids))
        self.position_rows = lookup[active.entities]
        self.batches = tuple(tuple(self._remap(rows, lookup) for rows in batch) for batch in batches)
        self.parts = []

    @staticmethod
    def _remap(rows, lookup):
        """将头尾替换为紧凑实体索引。"""
        remapped = rows.clone()
        remapped[..., 0] = lookup[rows[..., 0]]
        remapped[..., 2] = lookup[rows[..., 2]]
        return remapped

    def record(self, update):
        """即时复制校准涉及的行，避免保留每个客户端的完整模型。"""
        positions = self.active.by_client[update.client_id]
        matched = (self.position_rows[positions] >= 0).nonzero().flatten() + positions.start
        if matched.numel():
            ids = self.active.entities[matched]
            self.parts.append((matched, update.row_counts[ENTITY][ids], update.state_dict[ENTITY][ids]))

    def aggregate(self, gates, state):
        """以可微加权聚合重建校准所需实体，零权重行沿用聚合后的全局值。"""
        initial = state[ENTITY][self.entity_ids].detach()
        sums = torch.zeros_like(initial)
        totals = initial.new_zeros(len(initial))
        for positions, counts, vectors in self.parts:
            rows = self.position_rows[positions]
            weights = gates[positions] * counts
            sums.index_add_(0, rows, vectors * weights[:, None])
            totals.index_add_(0, rows, weights)
        supported = totals > 0
        denominator = torch.where(supported, totals, torch.ones_like(totals))
        return torch.where(supported[:, None], sums / denominator[:, None], initial)


def rotate_distances(triples, entities, relations, model):
    """沿用 RotatE 的相位与交错复数布局，在紧凑参数表上计算距离。"""
    head, relation, tail = triples.unbind(dim=-1)
    width = model.embedding_dim
    head_vector = torch.view_as_complex(entities[head].reshape(*head.shape, width, 2))
    tail_vector = torch.view_as_complex(entities[tail].reshape(*tail.shape, width, 2))
    angles = relations[relation] * (math.pi / model.embedding_range)
    rotation = torch.complex(torch.cos(angles), torch.sin(angles))
    return RotatE.distances(head_vector * rotation, tail_vector)


class HypergraphCalibration:
    """使用独立随机流为 HGNN 做一次训练集内校准。"""

    def __init__(self, dataset, config, seed):
        """从训练事实确定性选池，并建立独立的训练真值过滤器。"""
        train = dataset.train_triples
        if train.size(0) < 2:
            raise ValueError("双向校准至少需要两条训练事实")
        generator = torch.Generator().manual_seed(seed + 1701)
        self.pool = train[torch.randperm(train.size(0), generator=generator)[:config.probe_pool_size]]
        self.sampler = VectorizedFilteredNegativeSampler(
            dataset.num_entities, map(tuple, train.tolist()), seed=seed + 1702,
            num_relations=dataset.num_relations,
        )
        self.config = config
        self.seed = seed

    def start(self, round_index, graph, active):
        """为每一轮确定性抽样，两种预测方向各占一半。"""
        seed = derive_client_seed(self.seed + 1702, round_index, 0)
        generator = torch.Generator().manual_seed(seed)
        half = min(len(self.pool), self.config.probe_batch_size) // 2
        positives = self.pool[torch.randperm(len(self.pool), generator=generator)[:2 * half]]
        self.sampler.reset_seed(seed + 1)
        batches = tuple(
            (rows, self.sampler.sample(rows, self.config.negative_count, direction).reshape(len(rows), -1, 3))
            for rows, direction in zip(positives.split(half), ("head", "tail"))
        )
        return CalibrationRound(batches, graph, active)

    def step(self, probe, graph, network, optimizer, state, model, temperature):
        """根据当前聚合的链接预测损失更新下一轮才使用的系数。"""
        optimizer.zero_grad(set_to_none=True)
        gates = network(graph, probe.active)
        entities = probe.aggregate(gates, state)
        relations = state[RELATION].detach()
        losses = []
        for positives, negatives in probe.batches:
            distance = rotate_distances(positives, entities, relations, model)
            negative = rotate_distances(negatives, entities, relations, model)
            losses.append(self_adversarial_loss(distance, negative, torch.ones_like(distance),
                                                model.gamma, temperature))
        regularizer = self.config.log_gate_penalty * gates.log().square().mean()
        loss = torch.stack(losses).mean() + regularizer
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("HGNN 校准损失为非有限值")
        loss.backward()
        optimizer.step()
        return float(loss.detach())
