"""核验批次配置，并使用小图测试平层聚合及断点恢复。"""

import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from HFLSnF_KG_v6.batch import load_batch_manifest, lock_batch, run_batch
from HFLSnF_KG_v6.core.result_writer import ExperimentResultWriter
from HFLSnF_KG_v6.core.topology import RoundTopology
from HFLSnF_KG_v6.experiment import (
    METRO_FB15K237_METIS_SUITE, METRO_WN18RR_METIS_SUITE, METRO_WN18RR_SUITE,
    METRO_YAGO3_10_METIS_SUITE,
    METRO_YAGO3_10_100ROUND_SUITE, METRO_YAGO3_10_GAMMA24_150ROUND_SUITE,
    METRO_YAGO3_10_SUITE, OPEN_LOCAL_EPOCH1_SUITE,
    OPEN_RANDOM_CLIENTS_SUITE, RESUMABLE_SUITE, SUITE_CASES,
    PreparedExperiment, audit_schedule, load_case, load_recipe, prepare_case,
    random_client_topologies, schedule_record,
)
from HFLSnF_KG_v6.run_rotate import main
from HFLSnF_KG_v6.tasks.kge.data import load_frozen_dataset
from HFLSnF_KG_v6.tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local
from HFLSnF_KG_v6.tests.test_rotate import write_test_data
from HFLSnF_KG_v6.training import train_client


def read_metrics(path: Path) -> list:
    """读取持续写入和恢复重建共用的逐轮指标。"""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class RotateBatchTests(unittest.TestCase):
    """覆盖不同聚合路径及中断点的批次状态。"""

    def test_dim256_suite_matrix(self):
        """核对新批次只改模型维度，同时为每个数据集提供三种拓扑。"""
        new_recipe = load_recipe(RESUMABLE_SUITE)
        self.assertEqual(new_recipe, replace(load_recipe(), embedding_dim=256))
        cases = [load_case(name) for name in SUITE_CASES[RESUMABLE_SUITE]]
        self.assertEqual([case.method for case in cases], ["HFLSnF", "HFLnoSnF", "FLnoSnF"] * 2)
        self.assertEqual([case.edge_slots for case in cases], [6, 6, 0, 4, 4, 0])
        self.assertEqual(len({case.schedule_hash for case in cases}), 6)
        for group in (cases[:3], cases[3:]):
            self.assertEqual(len({case.partition_hash for case in group}), 1)

    def test_metro_wn18rr_uses_original_recipe_and_metro_schedules(self):
        """核对三种方法复用 Metro 调度并共用 37 客户端 WN18RR 划分。"""
        self.assertEqual(load_recipe(METRO_WN18RR_SUITE), load_recipe(RESUMABLE_SUITE))
        cases = [load_case(name) for name in SUITE_CASES[METRO_WN18RR_SUITE]]
        self.assertEqual([case.method for case in cases], ["HFLSnF", "HFLnoSnF", "FLnoSnF"])
        self.assertEqual(len({case.partition_hash for case in cases}), 1)
        for case in cases:
            metro = load_case(case.name.replace("wn18rr", "fb15k237"))
            open_case = load_case(case.name.replace("metro-", "open-"))
            self.assertNotEqual(case.partition_hash, open_case.partition_hash)
            self.assertEqual(case, replace(
                metro, name=case.name, dataset=open_case.dataset, data_directory=open_case.data_directory,
                domain_extractor=open_case.domain_extractor, partition_hash=case.partition_hash,
            ))

    def test_metro_yago3_10_keeps_original_metro_recipe_and_schedules(self):
        """核对三种方法共用 YAGO3-10 划分并继承对应的 Metro 调度。"""
        self.assertEqual(load_recipe(METRO_YAGO3_10_SUITE), load_recipe(RESUMABLE_SUITE))
        cases = [load_case(name) for name in SUITE_CASES[METRO_YAGO3_10_SUITE]]
        self.assertEqual([case.method for case in cases], ["HFLSnF", "HFLnoSnF", "FLnoSnF"])
        self.assertEqual(len({case.partition_hash for case in cases}), 1)
        for case in cases:
            baseline = load_case(case.name.replace("yago3-10", "fb15k237"))
            self.assertNotEqual(case.partition_hash, baseline.partition_hash)
            self.assertEqual(case, replace(
                baseline, name=case.name, dataset="yago3-10", data_directory="data/YAGO3-10",
                domain_extractor="relation_name", partition_hash=case.partition_hash,
            ))

    def test_metro_yago3_10_100_round_uses_frozen_schedule_prefixes(self):
        """核对新执行顺序、训练配方、逐轮调度及全部客户端覆盖。"""
        original_recipe = load_recipe(METRO_YAGO3_10_SUITE)
        recipe = load_recipe(METRO_YAGO3_10_100ROUND_SUITE)
        self.assertEqual(original_recipe.rounds, 150)
        self.assertEqual(recipe, replace(original_recipe, rounds=100))
        cases = [load_case(name) for name in SUITE_CASES[METRO_YAGO3_10_100ROUND_SUITE]]
        self.assertEqual([case.method for case in cases], ["FLnoSnF", "HFLnoSnF", "HFLSnF"])
        for case in cases:
            with self.subTest(method=case.method):
                original = load_case(case.name.replace("-100r-", "-"))
                self.assertNotEqual(case.schedule_hash, original.schedule_hash)
                self.assertEqual(case, replace(original, name=case.name, schedule_hash=case.schedule_hash))
                data = SimpleNamespace(
                    dataset=SimpleNamespace(dataset_name=case.dataset), client_count=case.client_count,
                    partition_hash=case.partition_hash,
                    partitions=[SimpleNamespace(client_id=index, triple_count=1)
                                for index in range(case.client_count)],
                )
                prior = prepare_case(original, original_recipe, data)
                prepared = prepare_case(case, recipe, data)
                self.assertEqual(prepared.schedule["rounds"], 100)
                self.assertEqual(len(prepared.schedule["selection_counts"]), 37)
                self.assertTrue(all(prepared.schedule["selection_counts"].values()))
                self.assertEqual(
                    [schedule_record(item) for item in prepared.topologies],
                    [schedule_record(item) for item in prior.topologies[:100]],
                )

    def test_metro_yago3_10_150_round_gamma24_changes_only_gamma(self):
        """核对三方法顺序、完整调度合同和唯一训练参数变化。"""
        control = load_recipe(METRO_YAGO3_10_SUITE)
        suite = METRO_YAGO3_10_GAMMA24_150ROUND_SUITE
        self.assertEqual((control.rounds, control.gamma), (150, 9.0))
        self.assertEqual(load_recipe(suite), replace(control, gamma=24.0))
        cases = [load_case(name) for name in SUITE_CASES[suite]]
        self.assertEqual([case.method for case in cases], ["HFLSnF", "HFLnoSnF", "FLnoSnF"])
        for name, case in zip(SUITE_CASES[METRO_YAGO3_10_SUITE], cases):
            self.assertEqual(case, replace(load_case(name), name=case.name))

    def test_entry_dispatches_all_cases_in_suite_order(self):
        """统一训练入口在未指定单组时按配置顺序交付整个批次。"""
        for suite in (
            RESUMABLE_SUITE, METRO_WN18RR_SUITE, METRO_WN18RR_METIS_SUITE,
            METRO_FB15K237_METIS_SUITE, METRO_YAGO3_10_METIS_SUITE,
            METRO_YAGO3_10_SUITE, METRO_YAGO3_10_100ROUND_SUITE,
            METRO_YAGO3_10_GAMMA24_150ROUND_SUITE,
        ):
            with self.subTest(suite=suite), \
                    patch("HFLSnF_KG_v6.run_rotate.cuda_device", return_value=torch.device("cpu")), \
                    patch("HFLSnF_KG_v6.run_rotate.prepare_cases", return_value=[]) as prepare, \
                    patch("HFLSnF_KG_v6.run_rotate.run_batch") as launch:
                main(["train", "--suite", suite])
                prepare.assert_called_once_with(SUITE_CASES[suite], load_recipe(suite))
                launch.assert_called_once()
                self.assertEqual(launch.call_args[0][0].parent.name, suite)
                self.assertEqual(launch.call_args[1]["suite"], suite)
                self.assertFalse(launch.call_args[1]["resume"])

    def test_open_local_epoch1_keeps_original_open_cases(self):
        """逐项对照原批次，确认只改本地周期、场景名和结果目录。"""
        self.assertEqual(load_recipe(OPEN_LOCAL_EPOCH1_SUITE), replace(load_recipe(RESUMABLE_SUITE), local_epochs=1))
        for name in SUITE_CASES[OPEN_LOCAL_EPOCH1_SUITE]:
            baseline = load_case(name.replace("-e1-", "-"))
            self.assertEqual(load_case(name), replace(baseline, name=name))

    def test_open_random_cases_use_frozen_nested_client_samples(self):
        """核对 150 轮无放回嵌套样本、完整覆盖和冻结哈希。"""
        training = load_recipe(OPEN_RANDOM_CLIENTS_SUITE)
        self.assertEqual(training, load_recipe(RESUMABLE_SUITE))
        previous = None
        for count, name in zip((3, 6, 9, 12, 15, 18), SUITE_CASES[OPEN_RANDOM_CLIENTS_SUITE]):
            case = load_case(name)
            data = SimpleNamespace(
                dataset=SimpleNamespace(dataset_name="wn18rr"), client_count=18,
                partition_hash=case.partition_hash,
                partitions=[SimpleNamespace(client_id=index, triple_count=1) for index in range(18)],
            )
            with patch("HFLSnF_KG_v6.experiment._mat_topologies", side_effect=AssertionError("随机场景读取 MAT")):
                prepared = prepare_case(case, training, data)
            self.assertEqual(case.random_participant_count, count)
            self.assertEqual(len(prepared.topologies), 150)
            current = [set(item.active_client_indexes) for item in prepared.topologies]
            self.assertTrue(all(len(clients) == count for clients in current))
            self.assertTrue(all(not item.edge_node_ids for item in prepared.topologies))
            self.assertTrue(all(prepared.schedule["selection_counts"].values()))
            if previous is not None:
                self.assertTrue(all(small < large for small, large in zip(previous, current)))
            previous = current

    def test_random_batch_trains_resumes_and_evaluates(self):
        """用三客户端抽样的小图验证新批次训练、恢复和独立测试入口。"""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            held_out = write_test_data(root)
            dataset = load_frozen_dataset("test-graph", root)
            recipe = replace(load_recipe(OPEN_RANDOM_CLIENTS_SUITE), rounds=6, embedding_dim=3,
                             batch_size=2, negative_sample_count=4, gradient_query_chunk=2,
                             query_batch_size=1, candidate_batch_size=4)
            parts = partition_train_triples_by_semantic_domain_graph_local(
                dataset, 4, recipe.seed, search_restarts=2, domain_extractor="relation_name",
            )
            name = SUITE_CASES[OPEN_RANDOM_CLIENTS_SUITE][0]
            schedule = random_client_topologies(4, 3, recipe.rounds, recipe.seed)
            case = replace(load_case(name), data_directory=str(root), dataset="test-graph", client_count=4,
                           partition_hash=parts.partition_hash,
                           schedule_hash=audit_schedule(schedule, parts.partitions)["schedule_hash"])
            prepared = prepare_case(case, recipe, parts)
            directory = root / "batch"
            device = torch.device("cpu")
            run_batch(directory, [prepared], device, suite=OPEN_RANDOM_CLIENTS_SUITE)
            manifest = load_batch_manifest(directory)
            self.assertEqual(manifest["suite"], OPEN_RANDOM_CLIENTS_SUITE)
            self.assertEqual(manifest["contracts"][name]["audit"]["random_participant_count"], 3)
            self.assertEqual([row["participant_count"] for row in read_metrics(directory / name / "metrics.csv")],
                             ["3"] * recipe.rounds)
            self.assertFalse((root / "test.txt").exists())
            (root / "test.txt").write_bytes(held_out)
            with patch("HFLSnF_KG_v6.run_rotate.cuda_device", return_value=device), \
                    patch("HFLSnF_KG_v6.run_rotate.prepare_cases", return_value=[prepared]) as prepare, \
                    patch("HFLSnF_KG_v6.batch.train_experiment") as train, \
                    patch("HFLSnF_KG_v6.run_rotate.load_case", return_value=case):
                main(["train", "--resume", str(directory)])
                prepare.assert_called_once_with((name,), load_recipe(OPEN_RANDOM_CLIENTS_SUITE))
                train.assert_not_called()
                main(["evaluate", "--batch-dir", str(directory)])
            result = directory / name / "full_official_evaluation" / "official_evaluation_summary.json"
            self.assertEqual(json.loads(result.read_text(encoding="utf-8"))["official_test_query_count"], 4)

    def test_resume_through_entry_replays_records_and_preserves_model(self):
        """中断于已提交轮的日志写入前，恢复时跳过完成组并从下一轮继续。"""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            held_out = write_test_data(root)
            dataset = load_frozen_dataset("test-graph", root)
            recipe = replace(load_recipe(RESUMABLE_SUITE), rounds=3, embedding_dim=3, local_epochs=1,
                             batch_size=3, negative_sample_count=8, gradient_query_chunk=2,
                             query_batch_size=1, candidate_batch_size=3)
            parts = partition_train_triples_by_semantic_domain_graph_local(
                dataset, 2, recipe.seed, search_restarts=2, domain_extractor="relation_name",
            )
            hfl = replace(load_case("metro-fb15k237-hflsnf"), data_directory=str(root), dataset="test-graph")
            fl = replace(load_case("metro-fb15k237-flnosnf"), data_directory=str(root), dataset="test-graph")
            hfl_rounds = tuple(RoundTopology.from_groups({0: (0,), 1: (1,)}, index) for index in range(3))
            fl_rounds = tuple(RoundTopology.from_groups({0: (0, 1)}, index, {}) for index in range(3))
            prepared = [
                PreparedExperiment(case, recipe, parts, rounds, audit_schedule(rounds, parts.partitions), {})
                for case, rounds in ((hfl, hfl_rounds), (fl, fl_rounds))
            ]
            destination = root / "interrupted"
            reference = root / "uninterrupted"
            device = torch.device("cpu")
            names = [hfl.name, fl.name]
            original_write = ExperimentResultWriter.write_metrics

            def interrupt_metrics(writer, row):
                """模拟本轮检查点提交后、逐轮日志写入前的进程中断。"""
                if writer.result_dir.name == fl.name and row["round"] == 1:
                    raise KeyboardInterrupt
                return original_write(writer, row)

            with patch.object(ExperimentResultWriter, "write_metrics", interrupt_metrics):
                with self.assertRaises(KeyboardInterrupt):
                    run_batch(destination, prepared, device)
            manifest = load_batch_manifest(destination)
            self.assertEqual(manifest["cases"], names)
            self.assertTrue((destination / hfl.name / "summary.json").is_file())
            self.assertTrue((destination / fl.name / "model_latest.pt").is_file())
            self.assertFalse((destination / fl.name / "metrics.csv").exists())
            self.assertFalse((destination / fl.name / "summary.json").exists())
            modified = [replace(prepared[0], training=replace(recipe, learning_rate=1e-4)), prepared[1]]
            with self.assertRaisesRegex(ValueError, "原清单不一致"):
                run_batch(destination, modified, device, resume=True)

            with patch("HFLSnF_KG_v6.run_rotate.cuda_device", return_value=device), \
                    patch("HFLSnF_KG_v6.run_rotate.prepare_cases", return_value=prepared) as prepare, \
                    patch("HFLSnF_KG_v6.training.train_client", wraps=train_client) as client:
                main(["train", "--resume", str(destination)])
                prepare.assert_called_once_with(tuple(names), load_recipe(RESUMABLE_SUITE))
                self.assertEqual([call[0][-2] for call in client.call_args_list], [1, 1, 2, 2])

            run_batch(reference, prepared, device)
            for filename in ("model_latest.pt", "model_best.pt"):
                left = torch.load(str(destination / fl.name / filename), weights_only=True)
                right = torch.load(str(reference / fl.name / filename), weights_only=True)
                for key in left.keys() - {"schema_version", "metadata_json"}:
                    for name in left[key]:
                        torch.testing.assert_close(left[key][name], right[key][name], atol=0, rtol=0)
            rows = read_metrics(destination / fl.name / "metrics.csv")
            straight = read_metrics(reference / fl.name / "metrics.csv")
            self.assertEqual([row["round"] for row in rows], ["1", "2", "3"])
            self.assertEqual([row["edge_group_count"] for row in rows], ["0", "0", "0"])
            self.assertEqual([row["val_mrr"] for row in rows], [row["val_mrr"] for row in straight])
            schedule_path = destination / fl.name / "dynamic_topology_schedule.jsonl"
            schedule = [json.loads(line) for line in schedule_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([item["round"] for item in schedule], [1, 2, 3])
            self.assertTrue(all(item["edge_node_ids"] == {} for item in schedule))

            (root / "test.txt").write_bytes(held_out)
            with patch("HFLSnF_KG_v6.run_rotate.cuda_device", return_value=device), \
                    patch("HFLSnF_KG_v6.run_rotate.load_case", side_effect={case.name: case for case in (hfl, fl)}.__getitem__):
                main(["evaluate", "--batch-dir", str(destination)])
            for name in names:
                path = destination / name / "full_official_evaluation" / "official_evaluation_summary.json"
                self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["official_test_query_count"], 4)

    def test_batch_lock_releases_when_context_exits(self):
        """拒绝并发写入同一目录，退出后允许重新获取。"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            with lock_batch(path):
                with self.assertRaisesRegex(RuntimeError, "另一进程"):
                    with lock_batch(path):
                        self.fail("同一批次出现了两个写入者")
            with lock_batch(path):
                self.assertTrue((path / ".batch.lock").is_file())


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
