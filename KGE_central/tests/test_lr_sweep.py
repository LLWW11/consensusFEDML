"""验证扫描配方、验证集选模与 V5 官方测试对照。"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from KGE_central import run_lr_sweep
from KGE_central.configuration import PACKAGE_DIR, load_flat_config


class LearningRateSweepTest(unittest.TestCase):
    """保护两套数据的单因素对照和批次选模规则。"""

    def test_shipped_configs_match_the_existing_strong_recipes(self) -> None:
        """两数据集沿用各自强基线，仅替换学习率和结果标识。"""
        recipes = {
            "fb15k-237": "centralized_fb15k237_strong_transe_cuda.yaml",
            "wn18rr": "centralized_wn18rr_strong_transe_cuda.yaml",
        }
        tracking_keys = {"run_name", "result_root", "config_file"}
        for dataset, filename in recipes.items():
            original = load_flat_config(PACKAGE_DIR / "configs" / filename)
            for rate in run_lr_sweep.LEARNING_RATES:
                with self.subTest(dataset=dataset, rate=rate):
                    candidate = load_flat_config(
                        run_lr_sweep.CONFIG_DIR / ("lr" + rate + ".yaml"),
                        dataset_override=dataset,
                    )
                    expected = {**original, "learning_rate": float(rate), "lr": float(rate)}
                    self.assertEqual(
                        {key: value for key, value in candidate.items() if key not in tracking_keys},
                        {key: value for key, value in expected.items() if key not in tracking_keys},
                    )
                    self.assertIn(dataset, candidate["run_name"])
                    self.assertTrue(candidate["run_name"].endswith("lr" + rate))

    def test_batch_selection_and_official_comparison(self) -> None:
        """最高测试分数无法改变选型，验证子集也不能进入最终对照。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            configs = [
                (Path(rate), {"learning_rate": float(rate), "random_seed": 42, "result_root": root})
                for rate in run_lr_sweep.LEARNING_RATES
            ]
            # 测试最佳在第一档，验证选模应选择第二档。
            runs = [
                (
                    root / str(index),
                    {
                        "best_validation_mrr_during_training": validation,
                        "final_validation_metrics": {"mrr": validation},
                        "final_test_metrics": {
                            "mrr": test,
                            "evaluated_triple_count": 3134,
                            "evaluated_query_count": 6268,
                        },
                        "epochs_ran": 450,
                        "best_epoch": 447,
                    },
                )
                for index, (validation, test) in enumerate(
                    ((0.25, 0.28), (0.27, 0.23), (0.26, 0.24), (0.22, 0.20))
                )
            ]
            with mock.patch.object(run_lr_sweep, "load_sweep_configs", return_value=configs), \
                    mock.patch.object(run_lr_sweep, "run_experiment", side_effect=runs) as run, \
                    redirect_stdout(io.StringIO()):
                summary_path = run_lr_sweep.run_sweep("wn18rr")

            batch = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(len(batch["runs"]), 4)
            self.assertEqual(batch["selected"]["learning_rate"], 0.0001)
            self.assertEqual(batch["selected"]["final_test_metrics"]["mrr"], 0.23)
            for call in run.call_args_list:
                self.assertEqual(call[1]["dataset_override"], "wn18rr")
                self.assertEqual(call[1]["result_root_override"], summary_path.parent)

            official_path = root / "official_evaluation_summary.json"
            official = {
                "status": "passed",
                "dataset": "wn18rr",
                "full_official_test": True,
                "official_test_triple_count": 3134,
                "official_test_query_count": 6268,
                "combined_metrics": {"mrr": 0.24},
            }
            official_path.write_text(json.dumps(official), encoding="utf-8")
            with redirect_stdout(io.StringIO()) as output:
                run_lr_sweep.compare_v5(summary_path, [official_path])
            self.assertIn("+0.010000", output.getvalue())

            for wrong_fields in (
                {"dataset": "fb15k-237"},
                {"full_official_test": False},
                {"official_test_query_count": 200},
            ):
                official_path.write_text(json.dumps({**official, **wrong_fields}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "完整官方测试"):
                    run_lr_sweep.compare_v5(summary_path, [official_path])


if __name__ == "__main__":
    unittest.main()
