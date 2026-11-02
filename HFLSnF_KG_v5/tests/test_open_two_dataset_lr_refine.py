"""检查双数据集十八组实验的身份隔离、旧入口兼容和报告验收。"""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import yaml

from HFLSnF_KG_v5 import multi_experiment
from HFLSnF_KG_v5 import run_open_two_dataset_lr_refine as sweep


def fake_validation(paths, group_by_learning_rate=False):
    """用数据集各异的分区和初始化构造十八组预检记录。"""

    entries = []
    for path in paths:
        sections = yaml.safe_load(path.read_text(encoding="utf-8"))
        config = {key: value for section in sections.values() for key, value in section.items()}
        dataset = config["dataset"]
        entries.append({"configuration": config, "config_sha256": path.name,
                        "data_sha256": {"train": dataset}, "mat_sha256": "mat",
                        "partition_hash": "partition-" + dataset,
                        "initial_model_hash": "init-" + dataset,
                        "schedule": {"schedule_hash": config["ablation_arm"]}})
    return {"status": "passed", "entries": entries, "partition_recomputations": 2}


def fake_partition(args, dataset):
    """提供轻量分区，允许真正的公共预检函数测试分组与缓存。"""

    result = mock.Mock()
    result.dataset = SimpleNamespace(num_entities=8, num_relations=2, train_triples=torch.zeros(4, 3))
    result.partition_hash = args.dataset
    result.partitions = []
    result.summary.return_value = {"dataset": args.dataset}
    return result


def fake_statistics(*args):
    """每次提供独立的调度统计，避免共享字典污染测试。"""

    return {"schedule_hash": "schedule", "scheduled_positive_triples_per_local_epoch": 4}


class TwoDatasetLearningRateTest(unittest.TestCase):
    """覆盖矩阵、变量约束、分区缓存、GPU门禁及报告恢复接线。"""

    def test_exact_matrix_and_preserved_recipe(self):
        """十八份配置保持各自原配方并精确采用用户指定矩阵。"""

        names = []
        for dataset, _ in sweep.DATASETS:
            for tag, _ in sweep.RATES:
                sweep.check_recipe(dataset, tag)
                names.extend(path.name for path in sweep.configurations(dataset, tag))
        self.assertEqual(len(set(names)), 18)
        self.assertEqual({rate for _, rate, _ in sweep.expected_order()}, {4e-4, 3e-4, 2.5e-4})
        with self.assertRaises(ValueError):
            sweep.configurations("fb15k237", "4e-4")

    def test_seed_or_epochs_drift_is_rejected(self):
        """拒绝单个配置改变种子或本地训练轮数。"""

        for section, field, value in (("common_args", "random_seed", 2024), ("train_args", "epochs", 4)):
            with tempfile.TemporaryDirectory() as directory:
                paths = []
                for original in sweep.configurations("wn18rr", "4e-4"):
                    config = yaml.safe_load(original.read_text(encoding="utf-8"))
                    config[section][field] = value
                    target = Path(directory) / original.name
                    target.write_text(yaml.safe_dump(config), encoding="utf-8")
                    paths.append(target)
                with mock.patch.object(sweep, "configurations", return_value=paths):
                    with self.assertRaisesRegex(ValueError, "配方发生变化"):
                        sweep.check_recipe("wn18rr", "4e-4")

    def test_order_and_dataset_identity_isolation(self):
        """允许两个数据集的分区和初始化不同，同时保证固定执行顺序。"""

        with mock.patch.object(sweep, "validate_configurations", side_effect=fake_validation) as validate:
            result = sweep.validate_sweep()
        self.assertTrue(validate.call_args[1]["group_by_learning_rate"])
        self.assertEqual(len(result["entries"]), 18)
        self.assertEqual(result["partition_recomputations"], 2)
        self.assertNotEqual(result["entries"][0]["partition_hash"], result["entries"][9]["partition_hash"])

    def test_common_input_drift_is_rejected(self):
        """同数据集跨学习率的分区和跨数据集的调度变化都应拒绝。"""

        paths = [path for dataset, _ in sweep.DATASETS for tag, _ in sweep.RATES
                 for path in sweep.configurations(dataset, tag)]
        for index, field in ((3, "partition_hash"), (9, "mat_sha256")):
            result = fake_validation(paths)
            result["entries"][index][field] = "tampered"
            with mock.patch.object(sweep, "validate_configurations", return_value=result):
                with self.assertRaisesRegex(ValueError, "不一致"):
                    sweep.validate_sweep()

    def test_public_validator_caches_two_partitions_and_keeps_old_strictness(self):
        """显式分组允许多学习率且仅复算两个分区，旧模式继续拒绝混用。"""

        paths = [path for dataset, _ in sweep.DATASETS for tag, _ in sweep.RATES
                 for path in sweep.configurations(dataset, tag)]
        load_original = multi_experiment.load_configuration

        def changed_config(path):
            """篡改同一学习率下一个方案的训练轮数，检查显式分组仍严格。"""

            args = load_original(path)
            if "hflnosnf" in path.name and "lr4e-4" in path.name:
                args.epochs = 4
            return args

        with mock.patch.object(multi_experiment, "file_sha256", return_value="sha"), \
                mock.patch.object(multi_experiment, "load_configured_dataset"), \
                mock.patch.object(multi_experiment, "build_federated_data", side_effect=fake_partition) as build, \
                mock.patch.object(multi_experiment, "build_provider"), \
                mock.patch.object(multi_experiment, "schedule_statistics", side_effect=fake_statistics), \
                mock.patch.object(multi_experiment, "build_transe"), \
                mock.patch.object(multi_experiment, "model_hash", return_value="init"):
            result = multi_experiment.validate_configurations(paths, group_by_learning_rate=True)
            self.assertEqual(result["partition_recomputations"], 2)
            self.assertEqual(build.call_count, 2)
            with self.assertRaisesRegex(ValueError, "共同训练参数不一致"):
                multi_experiment.validate_configurations(paths)
            with mock.patch.object(multi_experiment, "load_configuration", side_effect=changed_config):
                with self.assertRaisesRegex(ValueError, "共同训练参数不一致"):
                    multi_experiment.validate_configurations(paths, group_by_learning_rate=True)

    def test_no_cuda_does_not_create_batch(self):
        """没有CUDA时在预检和批次创建之前拒绝正式训练。"""

        with mock.patch.object(sweep.torch.cuda, "is_available", return_value=False), \
                mock.patch.object(sweep, "validate_sweep") as validate, \
                mock.patch.object(sweep, "run_batch") as run:
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                sweep.main(["formal18"])
            validate.assert_not_called()
            run.assert_not_called()

    def test_resume_wiring_and_report_dispatch(self):
        """模拟GPU门禁后核对恢复参数和自动报告，不执行真实训练。"""

        validation = {"status": "passed"}
        with mock.patch.object(sweep.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(sweep.importlib, "import_module"), \
                mock.patch.object(sweep, "validate_sweep", return_value=validation), \
                mock.patch.object(sweep, "write_json"), \
                mock.patch.object(sweep, "run_batch", return_value=Path("batch.json")) as run, \
                mock.patch.object(sweep, "report_sweep") as report:
            self.assertEqual(sweep.main(["formal18", "--resume", "resume.json"]), 0)
            run.assert_called_once_with(validation, Path("resume.json"))
            report.assert_called_once_with(Path("batch.json"))

    def test_report_separates_datasets_and_rejects_tampering(self):
        """报告标注数据集并正确留空；检查点或十八组身份被改写时拒绝。"""

        with mock.patch.object(sweep, "validate_configurations", side_effect=fake_validation):
            validation = sweep.validate_sweep()
        states = [{"binding": sweep.binding(entry), "status": "pending"} for entry in validation["entries"]]
        states[0].update(status="passed", result_dir="mock-result", result={"checkpoint_sha256": "c"})
        payload = {"validation": validation, "entries": states}
        result = {"checkpoint_sha256": "c", "best_round": 80, "best_validation_mrr": 0.2}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch_summary.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with mock.patch.object(sweep, "validate_result", return_value=result), \
                    mock.patch.object(sweep, "completed_metrics", return_value=[{"val_mrr": "0.15"}] * 150):
                rows = sweep.report_sweep(path)
                self.assertEqual(rows[0]["dataset"], "wn18rr")
                self.assertEqual(rows[9]["dataset"], "fb15k-237")
                self.assertEqual(rows[9]["best_validation_mrr"], "")
                self.assertAlmostEqual(rows[0]["peak_to_final_drop"], 0.05)
                self.assertAlmostEqual(rows[0]["last30_mean_mrr"], 0.15)
                text = path.with_name("双数据集学习率对照.md").read_text(encoding="utf-8")
                self.assertIn("## wn18rr", text)
                self.assertIn("## fb15k-237", text)
                with mock.patch.object(sweep, "validate_result", return_value=dict(result, checkpoint_sha256="x")):
                    with self.assertRaisesRegex(ValueError, "哈希"):
                        sweep.report_sweep(path)
            wrong = copy.deepcopy(payload)
            wrong["validation"]["entries"][9]["configuration"]["dataset"] = "wn18rr"
            path.write_text(json.dumps(wrong), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "十八组有序批次"):
                sweep.report_sweep(path)


if __name__ == "__main__":
    unittest.main()
