"""使用合成知识图谱检查两级传输和本地训练等价性。"""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from HFLSnF_KG_v5_sparse.core.row_wire import (
    DOWNLOAD, ENTITY, RELATION, REQUEST, Address, RowWire,
)
from HFLSnF_KG_v5_sparse.core.topology import StaticTopologyProvider
from HFLSnF_KG_v5_sparse.fedml_kge.dynamic_trainer import FedMLDynamicTopologyTransETrainer
from HFLSnF_KG_v5_sparse.fedml_kge.model_trainer import FedMLTransEModelTrainer
from HFLSnF_KG_v5_sparse.fedml_kge.row_communication import RoundCommunication
from HFLSnF_KG_v5_sparse.tasks.kge import (
    TransE, build_knowledge_graph_dataset, partition_train_triples_by_head,
)


class RowCommunicationTest(unittest.TestCase):
    """覆盖模型传输、负采样重放及稀疏包错误。"""

    def make_trainer(self, mode):
        """构造两个 MA 和三个 WA，保留足够的全局负样本候选。"""
        train = [("h{}".format(i), "r", "t") for i in range(12)]
        valid = [("u{}".format(i), "r", "v") for i in range(96)]
        dataset = build_knowledge_graph_dataset("synthetic", train, valid, [("h0", "r", "v")])
        data = partition_train_triples_by_head(dataset, 3, 42)
        args = SimpleNamespace(
            communication_mode=mode, aggregation_mode="row_count_weighted",
            topology_architecture="hfl", topology_snf=True,
            comm_round=3, eval_every=1, federated_optimizer="DynamicTopologyTransE",
            epochs=2, batch_size=2, negative_sample_count=2, random_seed=42,
            local_objective="bidirectional_self_adversarial", evaluate_test_after_training=False,
        )
        torch.manual_seed(7)
        model = TransE(dataset.num_entities, dataset.num_relations, embedding_dim=8)
        local = FedMLTransEModelTrainer(model, args, dataset)
        topology = StaticTopologyProvider({0: (0, 2), 1: (1,)})
        return FedMLDynamicTopologyTransETrainer(args, torch.device("cpu"), data, local, topology)

    def test_three_modes_match_for_multiple_rounds(self):
        """核对实际样本、行计数、客户端更新、云端模型和链路字节。"""
        dense, upload, both = [
            self.make_trainer(mode) for mode in ("dense", "sparse_upload", "sparse_both")
        ]
        initial = dense.get_global_state()
        for round_index in range(3):
            snapshots = []
            for trainer in (dense, upload, both):
                batches = {}
                local = trainer.model_trainer
                sample = local._sample_negatives

                def trace(*args):
                    """保留正负样本 ID，以便逐批核对预扫描与训练。"""
                    negatives = sample(*args)
                    batches.setdefault(local.id, []).append((args[1].clone(), negatives.clone()))
                    return negatives

                with patch.object(local, "_sample_negatives", side_effect=trace):
                    updates, details = trainer._train_dynamic_round(
                        round_index, trainer.topology_provider.get_round(round_index),
                    )
                snapshots.append((updates, details["communication"], batches))

            expected, dense_bytes, dense_batches = snapshots[0]
            expected_state = dense.get_global_state()
            for trainer, (updates, report, batches) in zip((upload, both), snapshots[1:]):
                for name, value in trainer.get_global_state().items():
                    torch.testing.assert_close(value, expected_state[name], rtol=1e-6, atol=1e-7)
                for actual, reference in zip(updates, expected):
                    self.assertEqual(actual.client_id, reference.client_id)
                    self.assertAlmostEqual(
                        actual.local_metrics["train_loss"], reference.local_metrics["train_loss"], places=6,
                    )
                    for name, counts in reference.row_counts.items():
                        self.assertTrue(torch.equal(actual.row_counts[name], counts))
                        torch.testing.assert_close(
                            actual.state_dict[name][counts > 0], reference.state_dict[name][counts > 0],
                            rtol=1e-6, atol=1e-7,
                        )
                for client_id, expected_batches in dense_batches.items():
                    actual_batches = batches[client_id]
                    if trainer is both:
                        self.assertEqual(len(actual_batches), 2 * len(expected_batches))
                        for observed in (actual_batches[:len(expected_batches)], actual_batches[len(expected_batches):]):
                            self.assert_batches_equal(observed, expected_batches)
                    else:
                        self.assert_batches_equal(actual_batches, expected_batches)
                for link in ("wa_ma", "ma_ga"):
                    self.assertLess(report[f"{link}_upload_bytes"], dense_bytes[f"{link}_upload_bytes"])
                    if trainer is both:
                        self.assertGreater(report[f"{link}_request_bytes"], 0)
                        self.assertLess(
                            report[f"{link}_download_bytes"] + report[f"{link}_request_bytes"],
                            dense_bytes[f"{link}_download_bytes"],
                        )
            # 测试集中出现、训练事实从不贡献的实体沿用原向量。
            unowned = dense.dataset.entity_to_id["v"]
            torch.testing.assert_close(expected_state[ENTITY][unowned], initial[ENTITY][unowned])

    def assert_batches_equal(self, observed, expected):
        """逐批比较正负样本，不允许只匹配集合。"""
        self.assertEqual(len(observed), len(expected))
        for (pos, neg), (ref_pos, ref_neg) in zip(observed, expected):
            self.assertTrue(torch.equal(pos, ref_pos))
            self.assertTrue(torch.equal(neg, ref_neg))

    def test_download_fallback_and_corrupted_packets(self):
        """整表回退可计量，错轮、越界、重复行和截断消息被拒绝。"""
        state = self.make_trainer("dense").get_global_state()
        comm = RoundCommunication("sparse_both", 1, state)
        rows = {name: torch.arange(value.shape[0]) for name, value in state.items()}
        self.assertIsNone(comm._request("wa_ma", 2, 3, rows))
        self.assertEqual(comm.report()["wa_ma_fallback_count"], 1)
        self.assertGreater(comm.report()["wa_ma_request_bytes"], 0)

        wire = RowWire(state)
        address = Address(REQUEST, 1, 3, 2)
        payload = wire.encode(address, rows=rows)
        for wrong_address, wrong_payload in (
            (Address(REQUEST, 0, 3, 2), payload),
            (Address(REQUEST, 1, 4, 2), payload),
            (Address(DOWNLOAD, 1, 3, 2), payload),
            (address, payload[:-1]),
            (address, wire.encode(address, rows={**rows, ENTITY: torch.tensor([0, 0])})),
            (address, wire.encode(address, rows={**rows, ENTITY: torch.tensor([999])})),
        ):
            with self.assertRaises(ValueError):
                wire.decode(wrong_payload, wrong_address)

    def test_missing_row_fails_before_scoring(self):
        """缺少负样本实体时立即报错，即使正样本的行都已下载。"""
        positives = torch.tensor([[0, 0, 1]])
        negatives = torch.tensor([[0, 0, 2]])
        available = {
            ENTITY: torch.tensor([True, True, False]), RELATION: torch.tensor([True]),
        }
        with self.assertRaisesRegex(ValueError, "未下发"):
            FedMLTransEModelTrainer._verify_download_rows(available, positives, negatives)

    def test_full_fallback_runs_the_same_training(self):
        """负样本覆盖全表时，两级下发回退，聚合仍与稠密路径等价。"""
        dense, both = [self.make_trainer(mode) for mode in ("dense", "sparse_both")]
        for trainer in (dense, both):
            trainer.args.negative_sample_count = 256
            _, details = trainer._train_dynamic_round(0, trainer.topology_provider.get_round(0))
        report = details["communication"]
        self.assertEqual(report["wa_ma_fallback_rate"], 1.0)
        self.assertEqual(report["ma_ga_fallback_rate"], 1.0)
        for name, value in both.get_global_state().items():
            torch.testing.assert_close(value, dense.get_global_state()[name], rtol=1e-6, atol=1e-7)

    def test_training_writes_two_link_metrics(self):
        """经过正式训练器的输出路径检查逐轮通信列。"""
        trainer = self.make_trainer("sparse_both")
        with TemporaryDirectory() as directory:
            trainer.train(Path(directory))
            with (Path(directory) / "metrics.csv").open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row["communication_mode"], "sparse_both")
            for link in ("wa_ma", "ma_ga"):
                for field in ("upload_bytes", "download_bytes", "request_bytes"):
                    self.assertGreater(int(row[f"communication_{link}_{field}"]), 0)


if __name__ == "__main__":
    unittest.main()
