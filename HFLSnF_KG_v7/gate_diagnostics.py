"""对已保存的客户端稀疏更新做成对的门控反事实检验。"""

import json

import numpy as np
import torch
from torch.nn import functional as F

from .core.hypergraph import ENTITY, RELATION, EntityHypergraph, HypergraphCalibration, rotate_distances
from .tasks.kge.evaluator import select_validation_triples
from .tasks.kge.model import RotatE
from .tasks.kge.negative_sampling import VectorizedFilteredNegativeSampler
from .tasks.kge.objectives import self_adversarial_loss


def write_json(path, data):
    """原子写入严格 JSON，拒绝用非有限值冒充统计结果。"""
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def moments(values):
    """报告样本均值和样本标准差，单个样本没有可估的标准差。"""
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else None}


def distribution(x):
    """对有效的向量范数或方向余弦报告分位数。"""
    x = x[torch.isfinite(x)].double().numpy()
    if not x.size:
        return {"count": 0}
    q = np.percentile(x, [10, 50, 90])
    return dict(count=len(x), mean=float(x.mean()), p10=float(q[0]), median=float(q[1]), p90=float(q[2]),
                negative_fraction=float((x < 0).mean()))


def cosine(a, b):
    """计算逐行余弦，任一向量范数为零时记为缺失。"""
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))


def aggregate_delta(delta, ids, weights, size):
    """按实体合并各客户端增量，等价于边缘分子分母求和后在云端除法。"""
    sums = delta.new_zeros((size, delta.size(1)))
    total = delta.new_zeros(size)
    sums.index_add_(0, ids, delta * weights[:, None])
    total.index_add_(0, ids, weights)
    return sums / torch.where(total > 0, total, torch.ones_like(total))[:, None], total


def entity_blocks(ids, degree):
    """把贡献者数相同的实体分桶，桶内每行是同一实体的所有关联位置。"""
    order = np.argsort(ids.numpy(), kind="stable")
    counts = degree.numpy()
    starts = np.cumsum(counts) - counts
    return [order[starts[counts == k, None] + np.arange(k)] for k in np.unique(counts) if k > 1]


def directions(data, active, blocks, baseline, total):
    """计算共享实体内全部无序对以及每个客户端相对其余客户端的余弦。"""
    delta, ids = data["delta"], active.entities
    left, right = [], []
    for block in blocks:
        i, j = np.triu_indices(block.shape[1], 1)
        left.append(block[:, i].ravel())
        right.append(block[:, j].ravel())
    pairs = torch.from_numpy(np.stack([np.concatenate(left), np.concatenate(right)]))
    pair_cos = torch.cat([cosine(delta[a], delta[b]) for a, b in pairs.split(8192, dim=1)])
    # 单独统计每个实体的平均余弦，避免贡献者较多的实体主导结果。
    pair_rows = ids[pairs[0]]
    valid = torch.isfinite(pair_cos)
    sums = torch.zeros(len(active.degree)).index_add_(0, pair_rows[valid], pair_cos[valid])
    sizes = torch.bincount(pair_rows[valid], minlength=len(active.degree))
    shared = active.degree[ids] > 1
    local, rows = delta[shared], ids[shared]
    # 去掉自身的计数贡献，避免共识与自身天然相关。
    rest = baseline[rows] * total[rows, None] - local * data["counts"][shared, None]
    norms = local.norm(dim=1)
    other_cos = cosine(local, rest)
    clients = active.clients[shared]
    per_client = {}
    for client in active.by_client:
        mask = clients == client
        per_client[str(client)] = {"norm": distribution(norms[mask]), "cosine_to_others": distribution(other_cos[mask])}
    return {"shared_entities": int((active.degree > 1).sum()), "shared_rows": int(shared.sum()),
            "pairs": pairs.size(1), "norm": distribution(norms), "per_client": per_client,
            "pair_cosine": distribution(pair_cos), "entity_mean_cosine": distribution(sums / sizes),
            "cosine_to_count": distribution(cosine(local, baseline[rows])),
            "cosine_to_others": distribution(other_cos)}


def random_gates(learned, shared, rng):
    """对共享关联独立产生高斯噪声，反复匹配均值和总体标准差并截到合法区间。"""
    values = learned[shared].double().numpy()
    mean, std = values.mean(), values.std()
    if std == 0:
        return learned.clone()
    noise = rng.standard_normal(len(values))
    for _ in range(200):
        noise = np.clip((noise - noise.mean()) * (std / noise.std()) + mean, 0.5, 2.0)
        if max(abs(noise.std() - std), abs(noise.mean() - mean)) < 1e-8:
            result = learned.clone()
            result[shared] = torch.from_numpy(noise).float()
            return result
    raise ValueError("随机门控未达到给定的均值和标准差")


def shuffled_gates(learned, blocks, rng):
    """分别打乱每个共享实体的客户端对应关系，保留其全部系数。"""
    result = learned.clone()
    for block in blocks:
        source = np.take_along_axis(block, rng.random_sample(block.shape).argsort(axis=1), axis=1)
        # PyTorch 1.13 会将短二维 NumPy 索引解释为多个维度。
        result[torch.from_numpy(block).long()] = learned[torch.from_numpy(source).long()]
    return result


def probes(prepared, graph, active):
    """固定末轮校准批及未被选优子集使用的验证事实，所有门控共用相同负例。"""
    cfg, ds = prepared.training, prepared.federated_data.dataset
    cal = HypergraphCalibration(ds, prepared.hgnn, cfg.seed)
    train = cal.start(cfg.rounds - 1, graph, active)
    chosen = select_validation_triples(ds.valid_triples, cfg.validation_max_triples, cfg.seed + 17)
    used = set(map(tuple, chosen.tolist()))
    candidates = [i for i, row in enumerate(ds.valid_triples.tolist()) if tuple(row) not in used]
    # 只用训练和验证真值过滤独立诊断批，不读取任何测试事实。
    rng = np.random.RandomState(8217)
    n = min(len(candidates) // 2, 2048)
    if not n or len(ds.test_triples):
        raise ValueError("需要不含测试集且留有未选优验证事实的数据")
    valid = ds.valid_triples[rng.choice(candidates, size=2 * n, replace=False)]
    sampler = VectorizedFilteredNegativeSampler(ds.num_entities, ds.all_true_triples, 8218, ds.num_relations)
    batches = [(rows, sampler.sample(rows, prepared.hgnn.negative_count, direction).reshape(n, -1, 3))
               for rows, direction in zip(valid.split(n), ["head", "tail"])]
    return train, batches


def probe_losses(batches, entities, relations, model, temp):
    """保留逐事实损失供配对重采样，并和 V7 原自对抗目标交叉核对。"""
    values = []
    for pos, neg in batches:
        dist = rotate_distances(pos, entities, relations, model)
        bad = rotate_distances(neg, entities, relations, model)
        adv = F.softmax((model.gamma - bad) * temp, dim=1)
        per_fact = -(F.logsigmoid(model.gamma - dist) + (adv * F.logsigmoid(bad - model.gamma)).sum(1)) / 2
        expected = self_adversarial_loss(dist, bad, torch.ones_like(dist), model.gamma, temp)
        torch.testing.assert_close(per_fact.mean(), expected, rtol=2e-6, atol=1e-7)
        values.append(per_fact)
    return torch.cat(values).double().numpy()


def paired_interval(differences):
    """保持头尾样本量分别不变，按事实做两千次配对重采样。"""
    halves = differences.reshape(2, -1)
    rng = np.random.RandomState(4821)
    estimates = []
    for _ in range(20):
        samples = [part[rng.randint(0, len(part), (100, len(part)))].mean(axis=1) for part in halves]
        estimates.extend(np.mean(samples, axis=0))
    return {"mean": float(differences.mean()), "interval_95": np.percentile(estimates, [2.5, 97.5]).tolist()}


def control_summary(rows, learned):
    """给出随机分布及其损失不高于学习门控的次数，重复数不当作训练种子。"""
    output = {key: moments([row[key] for row in rows]) for key in rows[0]}
    for key in ("train_probe", "valid_probe"):
        losses = [row[key] for row in rows]
        output[key]["range_95"] = np.percentile(losses, [2.5, 97.5]).tolist()
        output[key]["at_or_below_learned"] = int(np.sum(np.asarray(losses) <= learned[key]))
    return output


@torch.no_grad()
def diagnose(prepared, directory, repeats=100):
    """重用同一份增量，输出逐次结果、与计数聚合的相对距离和配对损失差。"""
    if repeats < 2:
        raise ValueError("每种对照至少重复两次")
    data = torch.load(str(directory / "updates.pt"), map_location="cpu", weights_only=True)
    metadata = json.loads(data["metadata_json"])
    cfg, ds = prepared.training, prepared.federated_data.dataset
    graph = EntityHypergraph(prepared.federated_data.partitions, ds.num_entities)
    active = graph.activate(prepared.topologies[-1].active_client_indexes)
    ids = active.entities
    if (metadata["binding"] != prepared.binding() or not torch.equal(ids, data["entities"])
            or not torch.equal(active.clients, data["clients"]) or set(data["relations"]) != set(active.by_client)):
        raise ValueError("采集结果与当前分区或末轮参与集合不匹配")
    if not torch.equal(data["counts"], active.features.expm1().round().sum(dim=1)):
        raise ValueError("实体原始计数与冻结分区的头尾出现次数不一致")
    train, valid = probes(prepared, graph, active)
    model = RotatE(ds.num_entities, ds.num_relations, cfg.embedding_dim, cfg.gamma)
    rel = list(data["relations"].values())
    freq = torch.stack([item["counts"] for item in rel])
    relations = data["base"][RELATION] + (torch.stack([item["delta"] for item in rel])
                                         * freq[:, :, None]).sum(0) / freq.sum(0).clamp_min(1)[:, None]
    count, delta = data["counts"], data["delta"]
    baseline, total = aggregate_delta(delta, ids, count, ds.num_entities)
    base = data["base"][ENTITY]
    norm = baseline.norm()
    full_norm = (base + baseline).norm()
    learned = data["learned"]
    shared = active.degree[ids] > 1
    if not bool(shared.any()) or norm.item() == 0:
        raise ValueError("缺少共享实体或计数基线更新为零，无法比较相对差")
    for gates in (learned, data["before"]):
        if not bool(((gates >= 0.5) & (gates <= 2)).all()) or not bool((gates[~shared] == 1).all()):
            raise ValueError("门控越界或单贡献者系数已变化")
    blocks = entity_blocks(ids, active.degree)
    stats = directions(data, active, blocks, baseline, total)

    per_fact = {}

    def score(gates, arm):
        """一次只改变门控，保持初始模型、参与者、更新及关系完全相同。"""
        change, _ = aggregate_delta(delta, ids, count * gates, ds.num_entities)
        gap = (change - baseline).norm()
        entity = base + change
        losses = {"train_probe": probe_losses(train.batches, entity[train.entity_ids], relations, model,
                                               cfg.adversarial_temperature),
                  "valid_probe": probe_losses(valid, entity, relations, model, cfg.adversarial_temperature)}
        per_fact.setdefault(arm, []).append(losses)
        return dict(gate_mean=float(gates.mean()), gate_std=float(gates.std(unbiased=False)),
                    update_norm=float(change.norm()), relative_update=float(gap / norm),
                    relative_model=float(gap / full_norm),
                    **{k: float(v.mean()) for k, v in losses.items()})

    # 单独报告轮初模型（关系也保持轮初值），用来区分绝对改善和相对基线改善。
    initial = {
        "train_probe": float(probe_losses(train.batches, base[train.entity_ids], data["base"][RELATION],
                                          model, cfg.adversarial_temperature).mean()),
        "valid_probe": float(probe_losses(valid, base, data["base"][RELATION],
                                          model, cfg.adversarial_temperature).mean()),
    }
    reference = score(torch.ones_like(learned), "count")

    def compare(gates, arm):
        """计算相对于计数基线的绝对与相对损失差，负值表示改善。"""
        row = score(gates, arm)
        for key in ("train_probe", "valid_probe"):
            row[key + "_diff"] = row[key] - reference[key]
            row[key + "_relative"] = row[key + "_diff"] / reference[key]
        return row

    results = {"count": reference, "learned": compare(learned, "learned")}
    if metadata["mode"] == "actual_last_round":
        results["as_used"] = compare(data["before"], "as_used")
        # 与已提交模型对齐，检查稀疏增量和分层参数求和的浮点误差。
        latest = torch.load(str(directory / "model_latest.pt"), map_location="cpu", weights_only=True)
        actual, _ = aggregate_delta(delta, ids, count * data["before"], ds.num_entities)
        for name, tensor in ((ENTITY, base + actual), (RELATION, relations)):
            torch.testing.assert_close(tensor, latest["latest_state_dict"][name], atol=2e-6, rtol=1e-5)
    random_rng, shuffle_rng = np.random.RandomState(9341), np.random.RandomState(9342)
    draws = {"random": [], "shuffled": []}
    for i in range(repeats):
        draws["random"].append(compare(random_gates(learned, shared, random_rng), "random"))
        draws["shuffled"].append(compare(shuffled_gates(learned, blocks, shuffle_rng), "shuffled"))
        if (i + 1) % 20 == 0:
            print("已完成两组随机对照各 {}/{} 次".format(i + 1, repeats), flush=True)
    for key, rows in draws.items():
        results[key] = control_summary(rows, results["learned"])
    intervals = {}
    for arm in ("count", "random", "shuffled"):
        intervals[arm] = {k: paired_interval(v - np.mean([row[k] for row in per_fact[arm]], axis=0))
                          for k, v in per_fact["learned"][0].items()}
    summary = dict(metadata=metadata, participants=len(active.by_client), repeats=repeats, directions=stats,
                   before_local_updates=initial,
                   learned_minus_control=intervals,
                   train_size=sum(len(p) for p, _ in train.batches), valid_size=sum(len(p) for p, _ in valid),
                   scores=results)
    write_json(directory / "draws.json", draws)
    write_json(directory / "diagnosis.json", summary)
    return summary
