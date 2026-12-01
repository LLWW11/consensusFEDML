"""使用冻结实体候选和指定真事实进行精确过滤排名。"""

from collections import defaultdict

import numpy as np
import torch


def select_validation_triples(triples: torch.Tensor, maximum: int, seed: int) -> torch.Tensor:
    """复用 V5 的关系分层规则，按固定种子选验证三元组。"""
    count = len(triples)
    if maximum <= 0 or maximum >= count:
        return triples
    rng = np.random.RandomState(seed)
    by_relation = defaultdict(list)
    for index, relation in enumerate(triples[:, 1].tolist()):
        by_relation[relation].append(index)
    if maximum < len(by_relation):
        raise ValueError("验证上限小于验证集中的关系数")
    selected = {
        int(rng.choice(indices))
        for _, indices in sorted(by_relation.items())
    }
    remainder = maximum - len(selected)
    if remainder:
        candidates = np.asarray([index for index in range(count) if index not in selected], dtype=np.int64)
        selected.update(rng.choice(candidates, size=remainder, replace=False))
    return triples.index_select(0, torch.tensor(sorted(selected), dtype=torch.long))


def metrics_from_ranks(ranks: np.ndarray) -> dict:
    """计算平均倒数排名、平均排名及三个 Hits 指标。"""
    values = np.asarray(ranks, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or np.any(values < 1):
        raise ValueError("排名必须为非空的有限正数序列")
    return {
        "mrr": float(np.mean(1.0 / values)),
        "mean_rank": float(np.mean(values)),
        "hits_at_1": float(np.mean(values <= 1)),
        "hits_at_3": float(np.mean(values <= 3)),
        "hits_at_10": float(np.mean(values <= 10)),
        "evaluated_query_count": int(values.size),
    }


class FilteredRankingEvaluator:
    """为同一评估协议缓存过滤索引，以分块方式遍历所有实体。"""

    def __init__(self, dataset):
        """以调用方当前可见的真事实建立双向过滤索引。"""
        self.num_entities = dataset.num_entities
        self.true_heads = defaultdict(set)
        self.true_tails = defaultdict(set)
        for head, relation, tail in dataset.all_true_triples:
            self.true_heads[(relation, tail)].add(head)
            self.true_tails[(head, relation)].add(tail)

    def _filtered_positions(self, triples, predict_head: bool, candidate_batch_size: int) -> dict:
        """将需屏蔽的候选坐标按候选块分组，目标距离保留为排名阈值。"""
        blocked = defaultdict(list)
        for index, (head, relation, tail) in enumerate(triples.tolist()):
            target = head if predict_head else tail
            known = self.true_heads[(relation, tail)] if predict_head else self.true_tails[(head, relation)]
            # 目标用于比较，不能因浮点实现的微小差异被计作比自身更优。
            for entity in known | {target}:
                chunk, offset = divmod(entity, candidate_batch_size)
                blocked[chunk].append((index, offset))
        return blocked

    @torch.inference_mode()
    def rank_direction(self, model, triples: torch.Tensor, predict_head: bool,
                       query_batch_size: int, candidate_batch_size: int) -> np.ndarray:
        """返回一个方向的完整乐观排名，并列候选共享相同名次。"""
        if not len(triples) or min(query_batch_size, candidate_batch_size) <= 0:
            raise ValueError("评估三元组及批块大小必须大于零")
        if model.num_entities != self.num_entities:
            raise ValueError("模型的实体数量与评估集不一致")
        device = model.entity_embeddings.weight.device
        model.eval()
        candidates = model.entities(torch.arange(self.num_entities, device=device))
        rank_chunks = []
        for batch in triples.split(query_batch_size):
            blocked = self._filtered_positions(batch, predict_head, candidate_batch_size)
            query = batch.to(device)
            prediction = model.prediction(query, predict_head)
            targets = model.entities(query[:, 0 if predict_head else 2])
            target_distance = model.distances(prediction, targets)
            ranks = torch.ones(len(batch), dtype=torch.long, device=device)
            for chunk, entities in enumerate(candidates.split(candidate_batch_size)):
                distances = model.distances(prediction[:, None, :], entities[None, :, :])
                better = distances < target_distance[:, None]
                if chunk in blocked:
                    positions = torch.tensor(blocked[chunk], dtype=torch.long, device=device)
                    better[positions[:, 0], positions[:, 1]] = False
                ranks += better.sum(dim=1)
            rank_chunks.append(ranks.cpu())
        return torch.cat(rank_chunks).numpy()

    def rank(self, model, triples: torch.Tensor, query_batch_size: int, candidate_batch_size: int) -> dict:
        """使用同一评估集合返回头预测和尾预测排名。"""
        return {
            direction: self.rank_direction(model, triples, direction == "head", query_batch_size, candidate_batch_size)
            for direction in ("head", "tail")
        }
