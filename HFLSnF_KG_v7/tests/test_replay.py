"""核验配对门控重放、共享实体方向、原始末轮留存及跨种子汇总。"""

from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from HFLSnF_KG_v6 import experiment as exp6
from .. import experiment as exp7
from ..core.hypergraph import EntityHypergraph
from ..core.topology import RoundTopology
from ..gate_diagnostics import (
    aggregate_delta, diagnose, directions, entity_blocks, random_gates, shuffled_gates,
)
from ..paired_seeds import aggregate_pairs, run_arm
from ..tasks.kge.data import file_sha256, load_frozen_dataset
from ..tasks.kge.federated_data import FederatedKnowledgeGraphData, SEMANTIC_DOMAIN_GRAPH_LOCAL_BALANCED
from .test_hgnn import tiny_partition
from .test_rotate import write_test_data


def tiny_pair(root):
    """构造三客户端小图，保留可供独立损失评估和测试的事实。"""
    test = write_test_data(root)
    (root / "test.txt").write_bytes(test)
    (root / "train.txt").write_text("a\tr\tb\na\tr\te\na\tr\tf\nc\tr\td\ne\tr\tf\nf\tr\tg\ng\tr\th\nh\tr\ta\n",
                                    encoding="utf-8")
    (root / "valid.txt").write_text("a\tr\tc\nb\tr\td\nc\tr\te\nd\tr\tf\n", encoding="utf-8")
    manifest = root / "input_manifest.json"
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    meta["triple_counts"]["valid"] = 4
    for f in ("train.txt", "valid.txt"):
        meta["files_sha256"][f] = file_sha256(root / f)
    manifest.write_text(json.dumps(meta), encoding="utf-8")
    ds = load_frozen_dataset("test-graph", root)
    parts = tuple(tiny_partition(i, ds.train_triples[i::3].tolist()) for i in range(3))
    graph = FederatedKnowledgeGraphData(ds, parts, SEMANTIC_DOMAIN_GRAPH_LOCAL_BALANCED, 42, "fixture",
                                        partition_metadata={"domain_extractor": "relation_name",
                                                            "client_primary_domains": ["r"] * 3})
    args = ("test-graph", str(root), "metro", "", "", "test", 3, 2, "relation_name", "", "")
    cfg = replace(exp7.load_recipe(), rounds=3, embedding_dim=3, local_epochs=1, batch_size=3,
                  negative_sample_count=3, gradient_query_chunk=2, validation_max_triples=2,
                  query_batch_size=1, candidate_batch_size=3, seed=43)
    schedules = tuple(RoundTopology.from_groups({0: (0, 1), 1: (2,)}, i) for i in range(cfg.rounds))
    extra = (cfg, graph, schedules, exp7.audit_schedule(schedules, parts), {})
    return (exp6.PreparedExperiment(exp6.CaseConfig("v6", *args), *extra),
            exp7.PreparedExperiment(exp7.CaseConfig("v7", *args), *extra))


class ReplayTests(unittest.TestCase):
    """用可手算方向和完整的小图配对训练检验诊断。"""

    def setUp(self):
        """限制处理器测试并行度。"""
        torch.set_num_threads(2)

    def test_controls(self):
        """核验随机门控的两个矩、可行区间和逐实体门控多重集。"""
        ids = torch.arange(100).repeat(4)
        ids[-1] = 100
        degree = torch.bincount(ids)
        blocks = entity_blocks(ids, degree)
        shared = degree[ids] > 1
        gate = torch.linspace(0.5, 1.8, len(ids))
        gate[~shared] = 1
        rng = np.random.RandomState(9)
        noise = random_gates(gate, shared, rng)
        self.assertTrue(bool(((noise >= 0.5) & (noise <= 2)).all()))
        self.assertAlmostEqual(float(noise.std()), float(gate.std()), places=6)
        self.assertAlmostEqual(float(noise.mean()), float(gate.mean()), places=6)
        self.assertEqual(float(noise[-1]), 1.0)
        shuffled = shuffled_gates(gate, blocks, rng)
        for i in range(101):
            self.assertTrue(torch.equal(shuffled[ids == i].sort().values, gate[ids == i].sort().values))
        self.assertFalse(torch.equal(gate, shuffled))

    def test_directions(self):
        """反向更新的去自身余弦为负一，零向量的余弦应排除。"""
        parts = [tiny_partition(i, [[0, 0, 1 + i]]) for i in range(3)]
        active = EntityHypergraph(parts, 5).activate([0, 1, 2])
        ids = active.entities
        delta = torch.tensor([[1., 0], [1., 0], [-1., 0], [1., 0], [0., 0], [1., 0]])
        counts = torch.tensor([2., 1., 1., 1., 1., 1.])
        baseline, total = aggregate_delta(delta, ids, counts, 5)
        self.assertEqual(float(baseline[0, 0]), 0.25)
        self.assertTrue(torch.equal(baseline[4], torch.zeros(2)))
        result = directions(dict(delta=delta, counts=counts), active, entity_blocks(ids, active.degree),
                            baseline, total)
        self.assertEqual(result["pairs"], 3)
        self.assertEqual(result["pair_cosine"]["count"], 1)
        self.assertEqual(result["cosine_to_others"]["mean"], -1.0)
        self.assertEqual(result["norm"]["count"], 3)

    def test_capture_and_paired_evaluation(self):
        """真实执行两版小图训练、末轮重放及同口径独立评测，验证跳过完成项。"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            v6, v7 = tiny_pair(root)
            degree = EntityHypergraph(v7.federated_data.partitions, 8).degree
            device = torch.device("cpu")
            first = run_arm("v6", v6, root / "v6", degree, device)
            with patch("HFLSnF_KG_v7.paired_seeds.diagnose", wraps=short_diagnosis):
                second = run_arm("v7", v7, root / "v7", degree, device)
                rerun = run_arm("v7", v7, root / "v7", degree, device)
            self.assertEqual(second, rerun)
            self.assertEqual(first["metrics"].keys(), second["metrics"].keys())
            values = json.loads((root / "v7/diagnosis.json").read_text(encoding="utf-8"))
            self.assertEqual(values["metadata"]["mode"], "actual_last_round")
            self.assertEqual(values["valid_size"], 2)
            self.assertIn("as_used", values["scores"])
            self.assertEqual(values["scores"]["count"]["relative_update"], 0)
            self.assertEqual(values["metadata"]["binding"]["training"], asdict(v7.training))
            self.assertAlmostEqual(values["scores"]["random"]["gate_std"]["mean"],
                                   values["scores"]["learned"]["gate_std"], places=6)

    def test_seed_statistics(self):
        """每个种子只算一对，一对时不报虚假的零标准差。"""
        pairs = [{"seed": i, "v6": {"metrics": {"m": x}}, "v7": {"metrics": {"m": y}}}
                 for i, (x, y) in enumerate([(2, 4), (4, 3)])]
        self.assertIsNone(aggregate_pairs(pairs[:1])["summary"]["m"]["v6"]["std"])
        result = aggregate_pairs(pairs)["summary"]["m"]["v7_minus_v6"]
        self.assertEqual(result["mean"], 0.5)
        self.assertAlmostEqual(result["std"], 3 / np.sqrt(2))
        with self.assertRaises(ValueError):
            aggregate_pairs(pairs + pairs)


def short_diagnosis(prepared, directory):
    """缩短测试的随机重复次数，保留正式的方向与采集校验。"""
    return diagnose(prepared, directory, repeats=2)


if __name__ == "__main__":
    unittest.main()
