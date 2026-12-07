"""覆盖 RotatE 打分、逐行聚合和独立测试的关键行为。"""

import cmath
import copy
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ..core.aggregation import RowCountWeightedFedAvgAggregator
from ..core.topology import RoundTopology
from ..core.types import ClientUpdate
from ..evaluation import evaluate_checkpoint
from ..experiment import CaseConfig, PreparedExperiment, audit_schedule, load_recipe
from ..tasks.kge.data import KnowledgeGraphDataset, file_sha256, load_frozen_dataset
from ..tasks.kge.evaluator import FilteredRankingEvaluator
from ..tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local
from ..tasks.kge.model import RotatE
from ..tasks.kge.objectives import self_adversarial_loss
from ..training import backward_batch, train_experiment, training_sampler


def write_test_data(directory: Path) -> bytes:
    """创建冻结的小图数据及其映射，预留测试文件给独立评估。"""
    names = {name: index for index, name in enumerate("abcdefgh")}
    mapping = {"entity_to_id": names, "relation_to_id": {"r": 0}}
    training = "".join("{}\tr\t{}\n".format(head, tail) for head, tail in zip("abcdefgh", "bcdefgha"))
    inputs = {
        "train.txt": training.encode("utf-8"), "valid.txt": b"a\tr\tc\nb\tr\td\n",
        "test.txt": b"a\tr\td\nf\tr\th\n", "id_mapping.json": json.dumps(mapping).encode("utf-8"),
    }
    for name, data in inputs.items():
        (directory / name).write_bytes(data)
    manifest = {
        "dataset": "test-graph", "entity_count": 8, "relation_count": 1,
        "triple_counts": {"train": 8, "valid": 2, "test": 2},
        "files_sha256": {name: file_sha256(directory / name) for name in inputs},
    }
    (directory / "input_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (directory / "test.txt").unlink()
    return inputs["test.txt"]


class RotatETests(unittest.TestCase):
    """用独立参考计算和小图核验RotatE 与超图聚合的核心流程。"""

    def test_distance_and_both_prediction_directions(self):
        """与 Python 复数运算对照，并检查精确命中时的有限梯度。"""
        model = RotatE(3, 1, 2, 9.0)
        rows = [[3.0, 4.0, 1.0, -2.0], [4.0, 1.0, 0.5, 1.0], [-5.0, 1.0, 2.0, 3.0]]
        angles = (math.pi / 2.0, math.pi / 3.0)
        with torch.no_grad():
            model.entity_embeddings.weight.copy_(torch.tensor(rows))
            model.relation_embeddings.weight.copy_(torch.tensor([
                [angle * model.embedding_range / math.pi for angle in angles],
            ]))
        triple = torch.tensor([[0, 0, 1]])
        head, tail = ([complex(*row[i:i + 2]) for i in (0, 2)] for row in rows[:2])
        expected = sum(abs(h * cmath.exp(1j * theta) - t) for h, t, theta in zip(head, tail, angles))
        self.assertAlmostEqual(model.score_triples(triple).item(), expected, places=5)
        for predict_head in (True, False):
            target = model.entities(triple[:, 0 if predict_head else 2])
            actual = model.distances(model.prediction(triple, predict_head), target).item()
            self.assertAlmostEqual(actual, expected, places=5)
        torch.testing.assert_close(model.rotations(torch.tensor([0])).abs(), torch.ones(1, 2))
        with torch.no_grad():
            model.relation_embeddings.weight.zero_()
        model.score_triples(torch.tensor([[0, 0, 0]])).sum().backward()
        self.assertTrue(all(bool(torch.isfinite(value.grad).all()) for value in model.parameters()))

    def test_grouped_aggregation_and_phase_boundary(self):
        """检查等权跨界相位、复实体逐行权重和零贡献回退。"""
        base = {
            "entity_embeddings.weight": torch.tensor([[1.0, -1.0], [7.0, 8.0]]),
            "relation_embeddings.weight": torch.tensor([[math.pi], [2.0]]),
        }
        updates = []
        for index, degrees in enumerate((179.0, 181.0)):
            updates.append(ClientUpdate(index, 1.0, {
                "entity_embeddings.weight": torch.tensor([[1.0 + 4.0 * index, -2.0 * index], [0.0, 0.0]]),
                "relation_embeddings.weight": torch.tensor([[math.radians(degrees)], [99.0]]),
            }, row_counts={
                "entity_embeddings.weight": torch.tensor([1.0 + 2.0 * index, 0.0]),
                "relation_embeddings.weight": torch.tensor([1.0, 0.0]),
            }))
        aggregator = RowCountWeightedFedAvgAggregator()
        grouped = aggregator.finalize(aggregator.merge([aggregator.accumulate([update]) for update in updates]), base)
        direct = aggregator.finalize(aggregator.accumulate(updates), base)
        for key in base:
            torch.testing.assert_close(grouped[key], direct[key])
        torch.testing.assert_close(grouped["relation_embeddings.weight"], base["relation_embeddings.weight"])
        torch.testing.assert_close(grouped["entity_embeddings.weight"], torch.tensor([[4.0, -1.5], [7.0, 8.0]]))

    def test_filter_preserves_target_threshold_and_handles_ties(self):
        """验证已知其他答案被过滤，目标保留阈值，等距实体不提升排名。"""
        train = torch.tensor([[0, 0, 0], [0, 0, 2]])
        valid = torch.tensor([[0, 0, 1]])
        dataset = KnowledgeGraphDataset("test", train, valid, torch.empty((0, 3), dtype=torch.long),
                                        dict(zip("abcd", range(4))), {"r": 0},
                                        {(0, 0, 0), (0, 0, 2), (0, 0, 1)})
        model = RotatE(4, 1, 1, 9.0)
        with torch.no_grad():
            model.entity_embeddings.weight.copy_(torch.tensor([[0.0, 0.0], [2.0, 0.0], [1.0, 0.0], [-2.0, 0.0]]))
            model.relation_embeddings.weight.zero_()
        evaluator = FilteredRankingEvaluator(dataset)
        self.assertEqual(evaluator.rank_direction(model, valid, False, 1, 2).tolist(), [1])
        evaluator.true_tails[(0, 0)].discard(2)
        self.assertEqual(evaluator.rank_direction(model, valid, False, 1, 3).tolist(), [2])

    def test_microbatch_matches_full_loss_and_gradients(self):
        """验证显存分块没有改变整批的自对抗目标和梯度。"""
        model = RotatE(6, 2, 3, 9.0)
        reference = copy.deepcopy(model)
        recipe = replace(load_recipe(), gradient_query_chunk=2)
        query = torch.tensor([[0, 0, 3], [3, 1, 4], [2, 1, 0], [0, 0, 1], [4, 0, 1]])
        weights = torch.tensor([0.05, 0.1, 0.3, 0.12, 0.21])
        candidates = torch.tensor([[1, 2], [1, 5], [0, 5], [3, 4], [0, 3]])
        loss = backward_batch(model, query, candidates, weights, True, recipe)
        negatives = query[:, None, :].expand(-1, candidates.shape[1], -1).clone()
        negatives[:, :, 0] = candidates
        expected = self_adversarial_loss(
            reference.score_triples(query), reference.score_triples(negatives), weights,
            recipe.gamma, recipe.adversarial_temperature,
        )
        expected.backward()
        torch.testing.assert_close(loss, expected.detach())
        for actual, target in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, target.grad, atol=3e-7, rtol=2e-5)

    def test_training_without_test_file_and_independent_evaluation(self):
        """用同一训练与测试入口验证隔离、检查点及两个方向的输出。"""
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            held_out = write_test_data(directory)
            case = CaseConfig("smoke", "test-graph", str(directory), "test", "", "", "fixture",
                              2, 2, "relation_name", "", "")
            recipe = replace(load_recipe(), rounds=2, embedding_dim=3, local_epochs=1, batch_size=3,
                             negative_sample_count=8, gradient_query_chunk=2, query_batch_size=1,
                             candidate_batch_size=3)
            dataset = load_frozen_dataset(case.dataset, directory)
            self.assertEqual(len(dataset.all_true_triples), 10)
            self.assertEqual(len(dataset.test_triples), 0)
            sampler = training_sampler(dataset, recipe.seed)
            negatives = sampler.sample(dataset.train_triples[:1], 128, "tail")
            negative_facts = set(map(tuple, negatives.tolist()))
            self.assertFalse(negative_facts.intersection(map(tuple, dataset.train_triples.tolist())))
            self.assertIn((0, 0, 2), negative_facts)
            self.assertIn((0, 0, 3), negative_facts)
            federated = partition_train_triples_by_semantic_domain_graph_local(
                dataset, case.client_count, recipe.seed, search_restarts=2, domain_extractor=case.domain_extractor,
            )
            topologies = (RoundTopology.from_groups({0: (0,), 1: (1,)}, 0),
                          RoundTopology.from_groups({0: (1,), 1: (0,)}, 1))
            prepared = PreparedExperiment(case, recipe, federated, topologies,
                                          audit_schedule(topologies, federated.partitions), {})
            result = directory / "results"
            summary = train_experiment(prepared, result, torch.device("cpu"))
            self.assertFalse((directory / "test.txt").exists())
            self.assertEqual(summary["rounds_completed"], 2)
            self.assertFalse(summary["test_evaluation_performed"])
            with (result / "metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
                history = list(csv.DictReader(handle))
            peak = max(history, key=lambda row: float(row["val_mrr"]))
            self.assertEqual(summary["best_round"], int(peak["round"]))
            self.assertEqual(summary["best_validation"]["mrr"], float(peak["val_mrr"]))

            (directory / "test.txt").write_bytes(held_out)
            full = load_frozen_dataset(case.dataset, directory, include_test=True)
            self.assertEqual(len(full.all_true_triples), 12)
            evaluation = evaluate_checkpoint(result, case, torch.device("cpu"))
            self.assertEqual(evaluation["official_test_query_count"], 4)
            self.assertEqual(evaluation["shared_entity_query_count"], 0)
            self.assertIsNone(evaluation["shared_entity_metrics_min_three_clients"])
            self.assertEqual(evaluation["checkpoint_sha256"], summary["checkpoint_sha256"])
            output = result / "full_official_evaluation"
            with (output / "query_ranks.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["direction"] for row in rows], ["head", "tail"] * 2)
            self.assertAlmostEqual(evaluation["combined_metrics"]["mrr"],
                                   float(np.mean([float(row["reciprocal_rank"]) for row in rows])))
            with (output / "relation_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 3)
            (directory / "test.txt").write_bytes(b"a\tr\tb\n")
            with self.assertRaisesRegex(ValueError, "内容哈希"):
                evaluate_checkpoint(result, case, torch.device("cpu"))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
