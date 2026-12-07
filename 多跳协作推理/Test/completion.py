"""用冻结的 V6 RotatE 检查点评估单条缺边补全。"""

import json
import random
from collections import Counter
from statistics import mean

import numpy as np
import torch

from HFLSnF_KG_v6.tasks.kge.data import file_sha256
from HFLSnF_KG_v6.tasks.kge.model import RotatE
from workload import BATCH, V6, adjacency, read_json


def cases(dataset, out, into):
    """只以测试边作缺边标签，选择有一条相邻已知事实的双跳样本。"""
    rng = random.Random(1701)
    tests = list(map(tuple, dataset.test_triples.tolist()))
    rng.shuffle(tests)
    selected = [[], []]
    seen = [set(), set()]
    for head, relation, tail in tests:
        if head == tail:
            continue
        alternatives = [
            sorted({a for a, _ in into.get(head, ())} - {head, tail}),
            sorted({x for x, _ in out.get(tail, ())} - {head, tail}),
        ]
        for side, other in enumerate(alternatives):
            rng.shuffle(other)
            if len(selected[side]) >= 160:
                continue
            for endpoint in other:
                a, x = (endpoint, tail) if side == 0 else (head, endpoint)
                if (a, x) not in seen[side]:
                    seen[side].add((a, x))
                    selected[side].append((a, x, side, (head, relation, tail)))
                    break
        if all(len(values) == 160 for values in selected):
            break
    assert all(len(values) == 160 for values in selected)
    return selected[0] + selected[1]


def load_model(case, dataset):
    """检查输入证据、训练过滤合同、参数哈希与编号，并冻结检查点。"""
    directory = BATCH / ("metro-fb15k237-" + case)
    summary = read_json(directory / "summary.json")
    audit = summary["audit"]
    assert summary["status"] == "completed" and audit["case"] == directory.name
    assert audit["train_truth_filter"] == "train" and audit["dataset"]["test_triple_count"] == 0
    source = directory / "model_best.pt"
    checksum = file_sha256(source)
    assert checksum == summary["checkpoint_sha256"]
    bundle = torch.load(source, map_location="cpu", weights_only=True)
    checkpoint = json.loads(bundle["metadata_json"])
    assert bundle["schema_version"] == 1 and checkpoint["audit"] == audit
    assert checkpoint["model"] == summary["model"] and checkpoint["best_round"] == summary["best_round"]
    assert checkpoint["entity_to_id"] == dataset.entity_to_id and checkpoint["relation_to_id"] == dataset.relation_to_id
    assert audit["data_manifest_sha256"] == file_sha256(V6 / "data/FB15k-237/input_manifest.json")
    state = bundle["model_state_dict"]
    assert all(value.dtype == torch.float32 and torch.isfinite(value).all() for value in state.values())
    model = RotatE.from_specification(checkpoint["model"], dataset.num_entities, dataset.num_relations)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False), {
        "case": case, "sha256": checksum, "round": summary["best_round"],
        "validation_mrr": summary["best_validation"]["mrr"], "type": checkpoint["model"]["type"],
    }


def rank_summary(values):
    """以所有评估查询为分母，未覆盖的测试边贡献零。"""
    return {"mrr": mean(1 / n if n else 0 for n in values),
            **{f"hits{k}": mean(bool(n and n <= k) for n in values) for k in (1, 3, 10)}}


@torch.inference_mode()
def evaluate_completion(dataset, out, into):
    """比较三套模型的真 B 关系排名及盲选 B 时的候选缺边排名。"""
    workloads = cases(dataset, out, into)
    counts = Counter(relation for edges in out.values() for _, relation in edges)
    relation_count = dataset.num_relations
    train_relations = {}
    for head, edges in out.items():
        for tail, relation in edges:
            train_relations.setdefault((head, tail), set()).add(relation)
    directory = []
    for a, x, side, gold in workloads:
        known = out.get(a, ()) if side == 0 else into.get(x, ())
        degree = into if side == 0 else out
        middles = sorted({b for b, _ in known if b not in (a, x)}, key=lambda b: (len(degree.get(b, ())), b))
        pairs = [(b, x) if side == 0 else (a, b) for b in middles[:32]]
        assert (gold[0] if side == 0 else gold[2]) in middles
        directory.append((pairs, (gold[0], gold[2])))
    scored = []
    for method in ("hflsnf", "hflnosnf", "flnosnf"):
        model, info = load_model(method, dataset)
        oracle, frequency, blind = [], [], []
        for (a, x, side, gold), (pairs, true_pair) in zip(workloads, directory):
            score_pairs = pairs if true_pair in pairs else pairs + [true_pair]
            head = torch.tensor([u for u, _ in score_pairs])[:, None]
            tail = torch.tensor([v for _, v in score_pairs])[:, None]
            rel = torch.arange(relation_count)[None, :]
            distances = model.distances(
                model.entities(head) * model.rotations(rel), model.entities(tail)
            ).numpy()
            for index, pair in enumerate(score_pairs):
                for r in train_relations.get(pair, ()):
                    distances[index, r] = np.inf
            index = score_pairs.index(true_pair)
            target = gold[1]
            rank = float(distances[index, target])
            assert np.isfinite(rank)
            row = distances[index]
            oracle.append(int((row < rank).sum() + (row[:target] == rank).sum()) + 1)
            excluded = train_relations.get(true_pair, ())
            frequency.append(1 + sum(((-counts[r], r) < (-counts[target], target))
                                     for r in range(relation_count) if r not in excluded))
            entry = {"query": [a, x], "ends": list(true_pair), "missing_relation": target,
                     "oracle_rank": oracle[-1], "case": method, "side": "right" if side == 0 else "left"}
            for k in (4, 16, 32):
                limit = min(k, len(pairs))
                if index >= limit:
                    entry[str(k)] = None
                    continue
                flat = distances[:limit].reshape(-1)
                position = index * relation_count + target
                entry[str(k)] = int((flat < rank).sum() + (flat[:position] == rank).sum()) + 1
            blind.append(entry)
        info.update({"oracle": rank_summary(oracle), "frequency": rank_summary(frequency), "blind": {
            k: {**rank_summary([row[k] for row in blind]), "coverage": mean(row[k] is not None for row in blind)}
            for k in ("4", "16", "32")
        }})
        scored.append((info, blind))
    return scored
