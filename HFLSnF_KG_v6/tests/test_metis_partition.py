"""覆盖 METIS 训练行归属、冻结完整性和批次配置。"""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from HFLSnF_KG_v6.experiment import (
    METRO_FB15K237_METIS_SUITE, METRO_WN18RR_METIS_SUITE, METRO_WN18RR_SUITE,
    METRO_YAGO3_10_GAMMA24_150ROUND_SUITE, METRO_YAGO3_10_METIS_SUITE, PACKAGE_DIR, RESUMABLE_SUITE,
    SUITE_CASES, load_case, load_recipe,
)
from HFLSnF_KG_v6.metro_metis import _baseline_cases
from HFLSnF_KG_v6.tasks.kge.data import file_sha256, load_frozen_dataset
from HFLSnF_KG_v6.tasks.kge.federated_data import (
    METIS_BALANCED, _build_partitions_from_row_indices, _partition_hash,
)
from HFLSnF_KG_v6.tasks.kge.graph_semantic_partition import _largest_component_fraction
from HFLSnF_KG_v6.tasks.kge.metis_partition import (
    _assign_training_rows, _weighted_entity_graph, load_frozen_metis_partition,
)
from HFLSnF_KG_v6.tests.test_rotate import write_test_data


class MetisPartitionTests(unittest.TestCase):
    """验证实质不同的 METIS 分区可以接入原 Metro 调度。"""

    def test_long_component_parent_chain(self):
        """统计深父链和独立小分量，避免大分区触发 Python 递归限制。"""
        rows = [(index + 1, 0, index) for index in range(1500)]
        rows.extend([(0, 0, 1501), (1502, 0, 1503)])
        self.assertAlmostEqual(_largest_component_fraction(torch.tensor(rows)), 1502 / 1504)

    def test_weighted_graph_and_repair(self):
        """按多重边计权，保留自环对应训练行，并确定性修复负载。"""
        endpoints = [(0, 1), (1, 0), (0, 0), (2, 3)]
        self.assertEqual(
            _weighted_entity_graph(endpoints),
            ([0, 1, 2, 3], [0, 1, 2, 3, 4], [1, 0, 3, 2], [4, 2, 1, 1], [2, 2, 1, 1]),
        )
        owners = {0: 0, 1: 0, 2: 1, 3: 1}
        self.assertEqual(_assign_training_rows(endpoints, owners, 2, (2, 2)), ([[0, 1], [2, 3]], 0, 1))
        endpoints.append((0, 2))
        self.assertEqual(_assign_training_rows(endpoints, owners, 2, (2, 3)), ([[0, 1, 2], [3, 4]], 1, 0))

    def test_reject_invalid_frozen_partition(self):
        """用小图覆盖分区指纹、训练行完整性和文件篡改。"""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_test_data(directory)
            dataset = load_frozen_dataset("test-graph", directory)
            input_hash = file_sha256(directory / "input_manifest.json")
            path = directory / "partition.json"
            rows = [[0, 1, 2, 3], [4, 5, 6, 7]]
            artifact = {
                "schema_version": 1, "strategy": METIS_BALANCED, "dataset": dataset.dataset_name,
                "data_manifest_sha256": input_hash, "train_row_count": 8, "client_count": 2,
                "seed": 42, "load_tolerance": 0.0, "generation": {}, "client_rows": rows,
                "partition_hash": _partition_hash(_build_partitions_from_row_indices(dataset, rows)),
            }

            def load(candidate, *, tamper=False):
                """写入测试用合同并调用生产读取入口。"""
                contents = json.dumps(candidate).encode("utf-8")
                path.write_bytes(contents + (b" " if tamper else b""))
                return load_frozen_metis_partition(
                    path, hashlib.sha256(contents).hexdigest(), dataset, input_hash, 2, 42, 0.0,
                    "relation_name",
                )

            loaded = load(artifact)
            self.assertEqual(loaded.partition_hash, artifact["partition_hash"])
            self.assertNotIn("client_primary_domains", loaded.partition_metadata)
            for name, changed_rows, message in (
                ("重复", [[0, 1, 2, 3], [3, 5, 6, 7]], "训练行"),
                ("缺失", [[0, 1, 2, 3], [5, 6, 7]], "训练行"),
                ("越界", [[0, 1, 2, 3], [4, 5, 6, 8]], "训练行"),
                ("布尔值", [[False, 1, 2, 3], [4, 5, 6, 7]], "训练行"),
                ("超负载", [[0, 1, 2], [3, 4, 5, 6, 7]], "负载容差"),
                ("换归属", [[0, 1, 2, 4], [3, 5, 6, 7]], "训练内容哈希"),
            ):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                    load(dict(artifact, client_rows=changed_rows))
            with self.assertRaisesRegex(ValueError, "数据或训练配方"):
                load(dict(artifact, data_manifest_sha256="0" * 64))
            with self.assertRaisesRegex(ValueError, "文件的 SHA-256"):
                load(artifact, tamper=True)

    def test_batch_changes_only_partition(self):
        """逐组比较训练配方和场景，核对三组共用资产及文件指纹。"""
        for suite, control in (
            (METRO_WN18RR_METIS_SUITE, METRO_WN18RR_SUITE),
            (METRO_FB15K237_METIS_SUITE, RESUMABLE_SUITE),
            (METRO_YAGO3_10_METIS_SUITE, METRO_YAGO3_10_GAMMA24_150ROUND_SUITE),
        ):
            with self.subTest(suite=suite):
                self.assertEqual(load_recipe(suite), load_recipe(control))
                cases = [load_case(name) for name in SUITE_CASES[suite]]
                self.assertEqual([case.method for case in cases], ["HFLSnF", "HFLnoSnF", "FLnoSnF"])
                assets = {(case.partition_file, case.partition_file_sha256, case.partition_hash) for case in cases}
                self.assertEqual(len(assets), 1)
                asset, asset_hash, _ = next(iter(assets))
                self.assertEqual(file_sha256(PACKAGE_DIR / asset), asset_hash)
                originals = tuple(name for name in SUITE_CASES[control] if name.startswith("metro-"))
                self.assertEqual(_baseline_cases(suite), originals)
                for original_name, case in zip(originals, cases):
                    original = load_case(original_name)
                    self.assertNotEqual(case.partition_hash, original.partition_hash)
                    self.assertEqual(case, replace(
                        original, name=case.name, partition_hash=case.partition_hash,
                        partition_file=case.partition_file, partition_file_sha256=case.partition_file_sha256,
                    ))


if __name__ == "__main__":
    unittest.main()
