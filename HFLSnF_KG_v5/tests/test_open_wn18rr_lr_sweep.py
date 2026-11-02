"""验证九组学习率实验的控制变量、输入绑定和运行入口。"""

import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from HFLSnF_KG_v5 import run_open_wn18rr_lr_sweep as sweep


def fake_group(paths):
    """构造轻量预检结果，以隔离批次编排与真实图谱计算。"""

    entries = []
    for path in paths:
        sections = yaml.safe_load(path.read_text(encoding="utf-8"))
        config = {key: value for section in sections.values() for key, value in section.items()}
        entries.append({"configuration": config, "config_sha256": path.name,
                        "data_sha256": {"train": "t", "valid": "v", "test": "q"},
                        "mat_sha256": "m", "partition_hash": "p", "initial_model_hash": "i",
                        "schedule": {"schedule_hash": config["ablation_arm"]}})
    return {"status": "passed", "entries": entries, "partition_recomputations": 1}


class OpenWN18RRLearningRateTest(unittest.TestCase):
    """覆盖配方漂移拒绝、GPU门禁、固定顺序及报告验收。"""

    def test_nine_configs_keep_original_recipe(self):
        """九组仅改变指定学习率和输出身份，保持原始默认配置。"""

        for tag, _ in sweep.RATES:
            sweep.check_recipe(tag)
        self.assertEqual(len({path for tag, _ in sweep.RATES for path in sweep.configurations(tag)}), 9)
        for path in sweep.default_configurations("wn18rr"):
            original = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(original["train_args"]["learning_rate"], 5e-4)
        with self.assertRaises(ValueError):
            sweep.configurations("2.5e-4")

    def test_recipe_drift_is_rejected(self):
        """禁止学习率对照中悄悄改变本地训练轮数。"""

        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for source in sweep.configurations("2e-4"):
                sections = yaml.safe_load(source.read_text(encoding="utf-8"))
                sections["train_args"]["epochs"] = 4
                target = Path(directory) / source.name
                target.write_text(yaml.safe_dump(sections), encoding="utf-8")
                paths.append(target)
            with mock.patch.object(sweep, "configurations", return_value=paths):
                with self.assertRaisesRegex(ValueError, "发生变化"):
                    sweep.check_recipe("2e-4")

    def test_order_and_cross_rate_identity(self):
        """固定三学习率各三方案的顺序，并核对跨学习率共同输入。"""

        with mock.patch.object(sweep, "validate_configurations", side_effect=fake_group):
            validation = sweep.validate_sweep()
        self.assertEqual(validation["partition_recomputations"], 3)
        self.assertEqual([(entry["configuration"]["learning_rate"], entry["configuration"]["ablation_arm"])
                          for entry in validation["entries"]],
                         [(rate, arm) for _, rate in sweep.RATES for arm in sweep.ARMS])

    def test_cross_rate_schedule_drift_is_rejected(self):
        """即使单组预检通过，跨学习率的调度变化也应拒绝。"""

        def changed_group(paths):
            """仅篡改第二档学习率的预检调度身份。"""

            result = fake_group(paths)
            if "lr1e-4" in paths[0].name:
                result["entries"][0]["schedule"]["schedule_hash"] = "changed"
            return result

        with mock.patch.object(sweep, "validate_configurations", side_effect=changed_group):
            with self.assertRaisesRegex(ValueError, "不一致"):
                sweep.validate_sweep()

    def test_no_cuda_prevents_validation_and_batch_creation(self):
        """正式运行无CUDA时立即退出，不复算分区也不创建批次。"""

        with mock.patch.object(sweep.torch.cuda, "is_available", return_value=False), \
                mock.patch.object(sweep, "validate_sweep") as validate, \
                mock.patch.object(sweep, "run_batch") as run:
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                sweep.main(["formal9"])
            validate.assert_not_called()
            run.assert_not_called()

    def test_formal_resume_uses_existing_batch_runner(self):
        """CUDA模拟只检验恢复参数传递，不宣称GPU训练完成。"""

        validation = {"status": "passed"}
        with mock.patch.object(sweep.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(sweep.importlib, "import_module"), \
                mock.patch.object(sweep, "validate_sweep", return_value=validation), \
                mock.patch.object(sweep, "write_json"), \
                mock.patch.object(sweep, "run_batch", return_value=Path("batch.json")) as run, \
                mock.patch.object(sweep, "report_sweep") as report:
            self.assertEqual(sweep.main(["formal9", "--resume", "resume.json"]), 0)
            run.assert_called_once_with(validation, Path("resume.json"))
            report.assert_called_once_with(Path("batch.json"))

    def test_report_metrics_and_incomplete_rows(self):
        """报告正确计算峰后下降，未完成组留空且拒绝检查点变化。"""

        with mock.patch.object(sweep, "validate_configurations", side_effect=fake_group):
            validation = sweep.validate_sweep()
        states = [{"binding": sweep.binding(entry), "status": "pending"} for entry in validation["entries"]]
        states[0].update(status="passed", result_dir="mock-result", result={"checkpoint_sha256": "c"})
        metrics = [{"val_mrr": "0.15"} for _ in range(150)]
        result = {"checkpoint_sha256": "c", "best_round": 70, "best_validation_mrr": 0.2}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch_summary.json"
            path.write_text(json.dumps({"validation": validation, "entries": states}), encoding="utf-8")
            with mock.patch.object(sweep, "validate_result", return_value=result), \
                    mock.patch.object(sweep, "completed_metrics", return_value=metrics):
                rows = sweep.report_sweep(path)
                self.assertAlmostEqual(rows[0]["peak_to_final_drop"], 0.05)
                self.assertAlmostEqual(rows[0]["last30_mean_mrr"], 0.15)
                self.assertEqual(rows[1]["best_validation_mrr"], "")
                self.assertTrue(path.with_name("学习率对照.csv").is_file())
                changed = dict(result, checkpoint_sha256="tampered")
                with mock.patch.object(sweep, "validate_result", return_value=changed):
                    with self.assertRaisesRegex(ValueError, "哈希"):
                        sweep.report_sweep(path)
            wrong = copy.deepcopy(validation)
            wrong["suite"] = "another-suite"
            path.write_text(json.dumps({"validation": wrong, "entries": states}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "本入口"):
                sweep.report_sweep(path)


if __name__ == "__main__":
    unittest.main()
