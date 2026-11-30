"""验证按语义域分解MRR的配对、恒等式与分账契约。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from HFLSnF_KG_v5.tasks.kge.domain_metrics import (
    annotate_specialist_coverage,
    build_paired_query_table,
    cluster_bootstrap_mean,
    domain_decomposition,
    domain_metrics,
    load_query_rank_records,
    weighted_mean,
)


def _records(ranks):
    """构造两条三元组的头尾查询记录。"""

    records = []
    for triple_index, (head, relation, tail, head_rank, tail_rank) in enumerate(ranks):
        for direction, rank in (("head", head_rank), ("tail", tail_rank)):
            records.append(
                {
                    "triple_index": triple_index,
                    "head_id": head,
                    "relation_id": relation,
                    "tail_id": tail,
                    "direction": direction,
                    "rank": rank,
                }
            )
    return records


class DomainMetricsTest(unittest.TestCase):
    """检查按域聚合、配对分账与覆盖度标注。"""

    def test_domain_metrics_aggregates_per_domain(self) -> None:
        """确认按域聚合并保持查询数与MRR定义。"""

        records = _records([(0, 0, 1, 1, 2), (2, 1, 3, 4, 1)])
        rows = domain_metrics(records, {0: "film", 1: "music"})
        by_domain = {row["semantic_domain"]: row for row in rows}
        self.assertEqual(by_domain["film"]["query_count"], 2)
        self.assertAlmostEqual(by_domain["film"]["mrr"], (1.0 + 0.5) / 2.0)
        self.assertAlmostEqual(by_domain["music"]["mrr"], (0.25 + 1.0) / 2.0)
        self.assertEqual(by_domain["film"]["triple_count"], 1)

    def test_decomposition_identity_holds(self) -> None:
        """确认各域贡献之和严格等于全局配对增益。"""

        new_records = _records([(0, 0, 1, 1, 1), (2, 1, 3, 2, 5)])
        base_records = _records([(0, 0, 1, 4, 3), (2, 1, 3, 8, 5)])
        paired = build_paired_query_table(new_records, base_records, {0: "film", 1: "music"})
        rows, audit = domain_decomposition(paired)
        self.assertTrue(audit["contribution_identity_passed"])
        self.assertAlmostEqual(
            sum(row["mrr_delta_contribution"] for row in rows),
            audit["global_delta"],
            places=12,
        )
        self.assertAlmostEqual(
            audit["global_delta"],
            float(np.mean([row["delta_reciprocal_rank"] for row in paired])),
            places=12,
        )

    def test_decomposition_rejects_mismatched_keys(self) -> None:
        """确认查询主键不一致时直接报错而不是静默配对。"""

        new_records = _records([(0, 0, 1, 1, 1)])
        base_records = _records([(0, 0, 1, 1, 1)])[1:]
        with self.assertRaises(ValueError):
            build_paired_query_table(new_records, base_records, {0: "film"})

    def test_missing_domain_mapping_raises(self) -> None:
        """确认关系缺少语义域映射时不会被静默丢弃。"""

        records = _records([(0, 0, 1, 1, 1)])
        with self.assertRaises(ValueError):
            domain_metrics(records, {})

    def test_specialist_coverage_annotation(self) -> None:
        """确认按主域客户端数量标注域内覆盖。"""

        rows = domain_metrics(_records([(0, 0, 1, 1, 1)]), {0: "film"})
        annotated = annotate_specialist_coverage(rows, ["film", "film", "music"])
        self.assertEqual(annotated[0]["specialist_client_count"], 2)
        self.assertTrue(annotated[0]["has_specialist_client"])

    def test_weighted_mean_and_bootstrap(self) -> None:
        """确认加权均值和簇自助置信区间的基本性质。"""

        self.assertAlmostEqual(weighted_mean([0.2, 0.4], [1, 3]), 0.35)
        result = cluster_bootstrap_mean(
            [0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1], iterations=50, seed=1
        )
        self.assertAlmostEqual(result["mean"], 0.5)
        self.assertLessEqual(result["lower"], result["mean"])
        self.assertGreaterEqual(result["upper"], result["mean"])
        self.assertEqual(result["cluster_count"], 2)

    def test_loader_rejects_non_positive_rank(self) -> None:
        """确认读取逐查询排名时拒绝非正排名。"""

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "query_ranks.csv"
            path.write_text(
                "triple_index,head_id,relation_id,tail_id,direction,rank\n"
                "0,0,0,1,head,0\n0,0,0,1,tail,1\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_query_rank_records(path)

    def test_loader_rejects_duplicate_query_key(self) -> None:
        """确认同一查询方向出现两次时直接报错。"""

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "query_ranks.csv"
            path.write_text(
                "triple_index,head_id,relation_id,tail_id,direction,rank\n"
                "0,0,0,1,head,3\n0,0,0,1,head,4\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_query_rank_records(path)


if __name__ == "__main__":
    unittest.main()
