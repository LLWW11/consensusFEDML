"""核验超图逐行聚合、事实隔离与单场景按轮恢复。"""

import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ..batch import run_batch
from ..core.aggregation import RowCountWeightedFedAvgAggregator
from ..core.hypergraph import (
    ENTITY, RELATION, EntityHypergraph, EntityWeightNetwork, HypergraphCalibration,
    HypergraphConfig, reweight_entity_counts, rotate_distances,
)
from ..core.topology import RoundTopology
from ..core.types import ClientUpdate, clone_state_dict
from ..evaluation import shared_entity_ranks
from ..experiment import CASE_NAME, CaseConfig, PreparedExperiment, audit_schedule, load_recipe
from ..run_rotate import main
from ..tasks.kge.data import load_frozen_dataset
from ..tasks.kge.federated_data import KnowledgeGraphClientPartition
from ..tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local
from ..tasks.kge.model import RotatE
from ..training import row_counts, train_client, training_sampler
from .test_rotate import write_test_data


def tiny_partition(client, triples):
    """创建带精确头尾实体集合的手算分区。"""
    facts = torch.tensor(triples, dtype=torch.long)
    return KnowledgeGraphClientPartition(client, facts, facts[:, 0].unique(),
                                         facts[:, (0, 2)].unique(), facts[:, 1].unique())


def read_metrics(directory):
    """读取批次的逐轮指标并省略不可重放的时钟字段。"""
    with (directory / CASE_NAME / "metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        return [{key: value for key, value in row.items() if not key.endswith("_seconds")}
                for row in csv.DictReader(handle)]


class HypergraphTests(unittest.TestCase):
    """用合成客户端与小图训练校验模型行为。"""

    def setUp(self):
        """构造共享、独占和缺席实体并固定测试模型随机流。"""
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.partitions = (
            tiny_partition(0, [[0, 0, 1], [0, 1, 1], [0, 0, 2]]),
            tiny_partition(1, [[3, 0, 0], [3, 1, 0]]),
            tiny_partition(2, [[0, 1, 4], [4, 0, 5]]),
        )
        self.graph = EntityHypergraph(self.partitions, 7)
        self.active = self.graph.activate([0, 1])
        self.model = RotatE(7, 2, 4, 9.0)
        self.state = clone_state_dict(self.model.state_dict())
        self.network = EntityWeightNetwork(32)
        self.aggregator = RowCountWeightedFedAvgAggregator()

    def updates(self):
        """构造不同的本地模型，使同实体的相对权重可以被观测。"""
        return [
            ClientUpdate(part.client_id, part.triple_count,
                         {key: value + 0.1 * (part.client_id + 1) for key, value in self.state.items()},
                         row_counts=row_counts(part.train_triples, self.model))
            for part in self.partitions[:2]
        ]

    def two_level(self, updates):
        """按两个边缘组先累加然后在云端归一化。"""
        sums = [self.aggregator.accumulate([update]) for update in updates]
        return self.aggregator.finalize(self.aggregator.merge(sums), self.state)

    def test_initial_equivalence_and_entity_only_reweight(self):
        """校验首轮逐行等价及调整共享实体相对权重的效果。"""
        self.assertEqual(self.graph.degree.tolist(), [3, 1, 1, 1, 1, 1, 0])
        self.assertEqual(self.active.degree.tolist(), [2, 1, 1, 1, 0, 0, 0])
        updates = self.updates()
        original_counts = updates[0].row_counts[ENTITY]
        expected = self.two_level(updates)
        with torch.no_grad():
            ones = self.network(self.graph, self.active)
        self.assertTrue(torch.equal(ones, torch.ones_like(ones)))
        for update in updates:
            reweight_entity_counts(update, self.active, ones)
        actual = self.two_level(updates)
        for key in expected:
            self.assertTrue(torch.equal(actual[key], expected[key]))
        self.assertTrue(torch.equal(original_counts, row_counts(self.partitions[0].train_triples, self.model)[ENTITY]))

        # 固定可手算的共享行系数，隔离验证分子和分母使用相同权重。
        gates = ones.clone()
        gates[(self.active.clients == 0) & (self.active.entities == 0)] = 0.5
        gates[(self.active.clients == 1) & (self.active.entities == 0)] = 2
        updates = self.updates()
        a = updates[0].state_dict[ENTITY][0]
        b = updates[1].state_dict[ENTITY][0]
        for update in updates:
            reweight_entity_counts(update, self.active, gates)
        actual = self.two_level(updates)
        torch.testing.assert_close(actual[ENTITY][0], (1.5 * a + 4 * b) / 5.5)
        self.assertTrue(torch.equal(actual[ENTITY][1:], expected[ENTITY][1:]))
        self.assertTrue(torch.equal(actual[ENTITY][4:], self.state[ENTITY][4:]))
        self.assertTrue(torch.equal(actual[RELATION], expected[RELATION]))

    def test_probe_gradients_and_training_truth(self):
        """验证双向辅助样本、分数等价、活动行聚合与一次 Adam 校准。"""
        positives = torch.cat([part.train_triples for part in self.partitions])
        dataset = type("TrainFixture", (), {"train_triples": positives, "num_entities": 7, "num_relations": 2})
        config = HypergraphConfig(probe_pool_size=7, probe_batch_size=6, negative_count=8)
        calibration = HypergraphCalibration(dataset, config, 42)
        graph, network = self.graph, self.network
        probe = calibration.start(0, graph, self.active)
        repeated = calibration.start(0, graph, self.active)
        truths = set(map(tuple, positives.tolist()))
        ordinary_sampler = training_sampler(dataset, 42)
        ordinary_before = ordinary_sampler.sample(positives[:1], 8, "head")
        self.assertTrue(torch.equal(probe.entity_ids, repeated.entity_ids))
        for direction, (current, duplicate) in enumerate(zip(probe.batches, repeated.batches)):
            for actual, expected in zip(current, duplicate):
                self.assertTrue(torch.equal(actual, expected))
            pos, neg = (rows.clone() for rows in current)
            for rows in (pos, neg):
                rows[..., 0] = probe.entity_ids[rows[..., 0]]
                rows[..., 2] = probe.entity_ids[rows[..., 2]]
            self.assertEqual(len(pos), 3)
            self.assertTrue(set(map(tuple, pos.tolist())).issubset(truths))
            self.assertFalse(set(map(tuple, neg.reshape(-1, 3).tolist())) & truths)
            preserved = (1, 2) if direction == 0 else (0, 1)
            self.assertTrue(torch.equal(neg[:, :, preserved], pos[:, None, preserved].expand(-1, 8, -1)))
            distances = rotate_distances(pos, self.state[ENTITY], self.state[RELATION], self.model)
            torch.testing.assert_close(distances, self.model.score_triples(pos))

        updates = self.updates()
        for update in updates:
            probe.record(update)
        state = self.two_level(updates)
        before = network(graph, self.active)
        torch.testing.assert_close(probe.aggregate(before, state), state[ENTITY][probe.entity_ids])
        optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
        loss = calibration.step(probe, graph, network, optimizer, state, self.model, 1.0)
        self.assertGreater(loss, 0)
        self.assertGreater(network.readout[-1].weight.grad.abs().sum().item(), 0)
        after = network(graph, self.active)
        eligible = self.active.degree[self.active.entities] > 1
        self.assertTrue(torch.equal(after[~eligible], before[~eligible]))
        self.assertTrue(bool(((after >= 0.5) & (after <= 2.0)).all()))
        self.assertFalse(torch.equal(after[eligible], before[eligible]))
        self.assertFalse(torch.equal(probe.aggregate(after, state), state[ENTITY][probe.entity_ids]))
        ordinary_sampler.reset_seed(42 + 313)
        self.assertTrue(torch.equal(ordinary_sampler.sample(positives[:1], 8, "head"), ordinary_before))

    def test_shared_entity_evaluation_uses_target_direction(self):
        """按预测方向筛出目标实体覆盖至少三个客户端的查询。"""
        triples = torch.tensor([[0, 0, 1], [2, 0, 0], [1, 0, 2]])
        ranks = {"head": np.array([2, 3, 4]), "tail": np.array([5, 6, 7])}
        shared = shared_entity_ranks(ranks, triples, self.graph.degree, len(self.partitions))
        np.testing.assert_array_equal(shared, [2, 6])

    def test_single_case_entry_and_interrupted_resume(self):
        """中断第二轮，检查唯一场景、日志和 Adam 状态能精确重放。"""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_test_data(root)
            case = CaseConfig(CASE_NAME, "test-graph", str(root), "test", "", "", "fixture",
                              2, 2, "relation_name", "", "")
            recipe = replace(load_recipe(), rounds=3, embedding_dim=3, local_epochs=1, batch_size=3,
                             negative_sample_count=4, gradient_query_chunk=2, query_batch_size=1,
                             candidate_batch_size=3)
            dataset = load_frozen_dataset(case.dataset, root)
            federated = partition_train_triples_by_semantic_domain_graph_local(
                dataset, case.client_count, recipe.seed, search_restarts=2, domain_extractor=case.domain_extractor,
            )
            topologies = tuple(RoundTopology.from_groups({0: (0,), 1: (1,)}, index) for index in range(3))
            prepared = PreparedExperiment(case, recipe, federated, topologies,
                                          audit_schedule(topologies, federated.partitions), {})
            cpu = torch.device("cpu")
            resumed = root / "resumed"
            with patch("HFLSnF_KG_v7.run_rotate.prepare_case", return_value=prepared), \
                    patch("HFLSnF_KG_v7.run_rotate.cuda_device", return_value=cpu), \
                    patch("HFLSnF_KG_v7.run_rotate.PACKAGE_DIR", root):
                main(["train"])
            batches = list((root / "results" / "metro_fb15k237_hflsnf_hgnn").iterdir())
            self.assertEqual(len(batches), 1)
            full = batches[0]

            def stop_after_first(*args):
                """在第二轮首个客户端开始前模拟中断。"""
                if args[-2] == 1:
                    raise RuntimeError("模拟中断")
                return train_client(*args)

            with patch("HFLSnF_KG_v7.training.train_client", side_effect=stop_after_first):
                with self.assertRaisesRegex(RuntimeError, "模拟中断"):
                    run_batch(resumed, [prepared], cpu)
            self.assertEqual(len(read_metrics(resumed)), 1)
            with patch("HFLSnF_KG_v7.run_rotate.prepare_case", return_value=prepared), \
                    patch("HFLSnF_KG_v7.run_rotate.cuda_device", return_value=cpu):
                main(["train", "--resume", str(resumed)])
            manifest = json.loads((resumed / "batch_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["cases"], [CASE_NAME])
            self.assertEqual(read_metrics(full), read_metrics(resumed))

            def load_progress(directory):
                """读取这个批次最后一次完整提交。"""
                latest = directory / CASE_NAME / "model_latest.pt"
                return torch.load(str(latest), map_location="cpu", weights_only=True)

            uninterrupted, recovered = load_progress(full), load_progress(resumed)
            for field in ("latest_state_dict", "best_state_dict", "hgnn_state_dict", "hgnn_optimizer_state"):
                torch.testing.assert_close(uninterrupted[field], recovered[field], rtol=0, atol=0)
            topology_file = Path(CASE_NAME) / "dynamic_topology_schedule.jsonl"
            self.assertEqual((full / topology_file).read_bytes(), (resumed / topology_file).read_bytes())
            self.assertFalse((root / "test.txt").exists())


if __name__ == "__main__":
    unittest.main()
