"""验证第五版严格过滤协议与独立完整测试的衔接。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from HFLSnF_KG_v5.experiment import build_transe, checkpoint_payload, load_configured_dataset
from HFLSnF_KG_v5.tasks.kge.data import load_dataset
from HFLSnF_KG_v5.tasks.kge.evaluator import FilteredRankingEvaluator
from HFLSnF_KG_v5.tasks.kge.negative_sampling import VectorizedFilteredNegativeSampler
from HFLSnF_KG_v5.tasks.kge.official_evaluation import run_best_checkpoint_official_evaluation


class StrictTruthFilteringTest(unittest.TestCase):
    """使用含测试独有实体的小图检查各阶段的过滤边界。"""

    def setUp(self):
        """准备训练事实、验证事实与冻结编号，暂不创建测试文件。"""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        mapping = self.directory / "id_mapping.json"
        mapping.write_text(json.dumps({
            "entity_to_id": {name: index for index, name in enumerate("abcde")},
            "relation_to_id": {"r": 0},
        }), encoding="utf-8")
        (self.directory / "train.txt").write_text("a r b\n", encoding="utf-8")
        (self.directory / "valid.txt").write_text("a r c\na r d\n", encoding="utf-8")
        self.args = SimpleNamespace(
            dataset="fb15k-237",
            data_dir=self.directory,
            frozen_id_mapping_file=mapping,
            truth_filter_protocol="strict_splits",
            evaluate_test_after_training=False,
            embedding_dim=1,
        )

    def test_training_and_validation_use_separate_truth_sets(self):
        """验证缺少测试文件时能加载、采样并执行验证排名。"""
        dataset = load_configured_dataset(self.args)
        self.assertEqual(tuple(dataset.test_triples.shape), (0, 3))
        self.assertEqual(dataset.training_filter_triples(), {(0, 0, 1)})
        sampler = VectorizedFilteredNegativeSampler(
            dataset.num_entities, dataset.training_filter_triples(), seed=42,
        )
        negatives = sampler.sample(dataset.train_triples, 128, "tail")
        self.assertEqual(set(negatives[:, 2].tolist()), {0, 2, 3, 4})

        model = build_transe(self.args, dataset.num_entities, dataset.num_relations)
        with torch.no_grad():
            model.entity_embeddings.weight[:, 0].copy_(torch.tensor([0., 0., 3., 1., 2.]))
            model.relation_embeddings.weight.zero_()
        # 过滤其他训练和验证答案，仍保留测试答案作为候选。
        query = (0, 0, 2)
        rank = FilteredRankingEvaluator(dataset).rank_query(model, query, False, torch.device("cpu"))
        self.assertEqual(rank, 3)

        (self.directory / "test.txt").write_text("a r e\n", encoding="utf-8")
        del self.args.truth_filter_protocol
        legacy = load_configured_dataset(self.args)
        self.assertEqual(legacy.training_filter_triples(), {(0, 0, 1), (0, 0, 2), (0, 0, 3), (0, 0, 4)})
        rank = FilteredRankingEvaluator(legacy).rank_query(model, query, False, torch.device("cpu"))
        self.assertEqual(rank, 2)

    def test_independent_full_test_accepts_the_frozen_checkpoint(self):
        """在训练阶段保存检查点后补入测试事实，并验证完整头尾排名。"""
        dataset = load_configured_dataset(self.args)
        model = build_transe(self.args, dataset.num_entities, dataset.num_relations)
        summary = {
            "dataset": dataset.dataset_name,
            "best_round": 1,
            "best_validation_mrr_during_training": 0.5,
            "final_test_metrics": None,
        }
        (self.directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (self.directory / "config_snapshot.json").write_text('{"distance_norm": 1}', encoding="utf-8")
        torch.save(checkpoint_payload(model.state_dict(), dataset, summary), self.directory / "model_best.pt")

        (self.directory / "test.txt").write_text("a r e\n", encoding="utf-8")
        full_dataset = load_dataset(dataset.dataset_name, self.directory)
        output = self.directory / "full_official_evaluation"
        contract = run_best_checkpoint_official_evaluation(
            full_dataset, self.directory, output, torch.device("cpu"),
            query_batch_size=2, candidate_batch_size=4, progress_every=0,
        )
        self.assertEqual(contract["official_test_query_count"], 2)
        self.assertTrue((output / "query_ranks.csv").is_file())
