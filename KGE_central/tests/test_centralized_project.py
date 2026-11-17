"""验证集中式正式配置和无需FedML的CPU冒烟链路。"""

from __future__ import annotations

import csv
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import yaml

from KGE_central.configuration import PACKAGE_DIR, load_flat_config
from KGE_central.experiment import run_experiment
from KGE_central.runtime import should_run_selection_evaluation
from KGE_central.trainer import CentralizedTransETrainer


class CentralizedProjectTest(unittest.TestCase):
    """检查历史强配方合同和集中式输出产物。"""

    def test_strong_cuda_config_matches_runtime_recipe(self) -> None:
        """确认正式YAML保留核心配方并使用当前评估间隔。"""

        config = load_flat_config(
            PACKAGE_DIR
            / "configs"
            / "centralized_fb15k237_strong_transe_cuda.yaml"
        )
        expected = {
            "random_seed": 42,
            "dataset": "fb15k-237",
            "embedding_dim": 256,
            "distance_norm": 1,
            "local_objective": "bidirectional_self_adversarial",
            "fede_gamma": 9.0,
            "adversarial_temperature": 1.0,
            "epochs": 450,
            "batch_size": 1024,
            "learning_rate": 0.00005,
            "negative_sample_count": 256,
            "eval_every": 3,
            "validation_max_triples": 4096,
            "validation_selection": "relation_stratified",
            "final_validation_max_triples": 0,
            "test_max_triples": 0,
            "evaluation_query_batch_size": 64,
            "evaluation_candidate_batch_size": 8192,
            "using_gpu": True,
            "require_cuda": True,
            "gpu_id": 0,
        }
        for field, value in expected.items():
            self.assertEqual(config[field], value)

    def test_selection_schedule_uses_150_aligned_points(self) -> None:
        """确认450轮训练只在3的倍数epoch执行150次验证选模。"""

        evaluation_epochs = [
            epoch
            for epoch in range(1, 451)
            if should_run_selection_evaluation(epoch, 3)
        ]
        self.assertEqual(evaluation_epochs, list(range(3, 451, 3)))
        self.assertNotIn(1, evaluation_epochs)
        self.assertEqual(evaluation_epochs[-1], 450)
        self.assertEqual(len(evaluation_epochs), 150)

    def test_periodic_testing_evaluates_at_multiples_and_reuses_final_test(
        self,
    ) -> None:
        """用合成图谱验证全部四百五十个周期的测试和验证时点。"""

        config_path = (
            PACKAGE_DIR
            / "configs"
            / "centralized_pykeen_default_hparams_cuda.yaml"
        )
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.assertEqual(config["train_args"]["epochs"], 450)
        self.assertEqual(config["train_args"]["eval_every"], 450)
        self.assertEqual(config["train_args"]["test_eval_every"], 3)
        self.assertEqual(config["train_args"]["test_max_triples"], 0)

        # 只替换数据和设备，使用服务器配置中的实际训练及评估间隔。
        config["data_args"]["dataset"] = "synthetic-kg"
        config["device_args"].update(using_gpu=False, require_cuda=False)
        with tempfile.TemporaryDirectory() as temp_dir:
            smoke_path = Path(temp_dir) / "config.yaml"
            smoke_path.write_text(yaml.safe_dump(config), encoding="utf-8")

            with patch.object(
                CentralizedTransETrainer,
                "_evaluate_test",
                autospec=True,
                side_effect=CentralizedTransETrainer._evaluate_test,
            ) as evaluate_test, redirect_stdout(StringIO()):
                result_dir, summary = run_experiment(
                    smoke_path, result_root_override=Path(temp_dir)
                )
            self.assertEqual(evaluate_test.call_count, 150)

            with (result_dir / "metrics.csv").open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(row["epoch"]) for row in rows], list(range(1, 451)))
            test_rows = [row for row in rows if row["test_mrr"]]
            self.assertEqual(
                [int(row["epoch"]) for row in test_rows], list(range(3, 451, 3))
            )
            self.assertEqual(
                [float(row["test_evaluated_query_count"]) for row in test_rows],
                [4.0] * 150,
            )
            validation_epochs = [
                int(row["epoch"]) for row in rows if row["val_mrr"] != "nan"
            ]
            self.assertEqual(validation_epochs, [450])
            self.assertEqual(summary["best_epoch"], 450)
            self.assertEqual(
                float(test_rows[-1]["test_mrr"]),
                summary["final_test_metrics"]["mrr"],
            )

    def test_cpu_smoke_writes_complete_centralized_artifacts(self) -> None:
        """确认合成数据训练能够保存最佳模型和完整结果合同。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            result_dir, summary = run_experiment(
                PACKAGE_DIR
                / "configs"
                / "smoke_synthetic_cpu.yaml",
                result_root_override=Path(temp_dir),
            )
            self.assertEqual(summary["device"], "cpu")
            self.assertEqual(
                summary["runtime"],
                "standalone_centralized_transe",
            )
            self.assertEqual(summary["epochs_ran"], 2)
            self.assertEqual(
                summary["final_test_metrics"][
                    "evaluated_triple_count"
                ],
                2.0,
            )
            for filename in (
                "config_snapshot.json",
                "dataset_summary.json",
                "entity2id.json",
                "relation2id.json",
                "metrics.csv",
                "summary.json",
                "model_best.pt",
            ):
                self.assertTrue((result_dir / filename).is_file())


if __name__ == "__main__":
    unittest.main()
