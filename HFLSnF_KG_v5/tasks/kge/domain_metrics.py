"""按语义域分解filtered排名指标，并对配对运行做域级增益分账。"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .data import KnowledgeGraphDataset
from .graph_semantic_partition import relation_domains


RANK_KEY_COLUMNS = (
    "triple_index",
    "head_id",
    "relation_id",
    "tail_id",
    "direction",
)
REQUIRED_RANK_COLUMNS = RANK_KEY_COLUMNS + ("rank",)


def load_query_rank_records(path: Path) -> List[Dict[str, object]]:
    """读取逐查询排名文件，并校验主键、方向和查询三元组一致性。"""

    normalized = Path(path).expanduser().resolve()
    if not normalized.is_file():
        raise FileNotFoundError("找不到逐查询排名文件：{}".format(normalized))
    with normalized.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        field_names = list(reader.fieldnames or [])
        missing = [name for name in REQUIRED_RANK_COLUMNS if name not in field_names]
        if missing:
            raise ValueError("排名文件缺少列{}：{}".format(sorted(missing), normalized))
        records = []
        for row_index, row in enumerate(reader):
            direction = str(row["direction"]).strip().lower()
            if direction not in {"head", "tail"}:
                raise ValueError(
                    "第{}行direction不是head或tail：{}".format(row_index + 2, direction)
                )
            rank = int(row["rank"])
            if rank < 1:
                raise ValueError("第{}行rank必须为正整数".format(row_index + 2))
            records.append(
                {
                    "triple_index": int(row["triple_index"]),
                    "head_id": int(row["head_id"]),
                    "relation_id": int(row["relation_id"]),
                    "tail_id": int(row["tail_id"]),
                    "direction": direction,
                    "rank": rank,
                }
            )
    if not records:
        raise ValueError("逐查询排名文件为空：{}".format(normalized))
    _validate_query_identity(records)
    return records


def _validate_query_identity(records: Sequence[Mapping[str, object]]) -> None:
    """确认同一三元组的头预测与尾预测共享同一组编号，且主键不重复。"""

    seen = set()
    triple_identity: Dict[int, Tuple[int, int, int]] = {}
    for record in records:
        key = (int(record["triple_index"]), str(record["direction"]))
        if key in seen:
            raise ValueError("逐查询排名主键重复：{}".format(key))
        seen.add(key)
        identity = (
            int(record["head_id"]),
            int(record["relation_id"]),
            int(record["tail_id"]),
        )
        triple_index = int(record["triple_index"])
        previous = triple_identity.get(triple_index)
        if previous is None:
            triple_identity[triple_index] = identity
        elif previous != identity:
            raise ValueError(
                "三元组{}在头尾两个方向的编号不一致".format(triple_index)
            )


def relation_domain_lookup(
    dataset: KnowledgeGraphDataset,
    extractor: Optional[str] = None,
) -> Dict[int, str]:
    """返回关系编号到语义域的完整映射，缺失关系编号时直接报错。"""

    mapping = {
        int(relation_id): str(domain)
        for relation_id, domain in relation_domains(dataset, extractor).items()
    }
    expected = set(range(int(dataset.num_relations)))
    if set(mapping) != expected:
        raise ValueError("关系编号必须从0开始连续覆盖全部关系")
    return mapping


def _hits(values: np.ndarray, threshold: int) -> float:
    """返回排名不超过阈值的比例。"""

    return float(np.mean(values <= float(threshold)))


def domain_metrics(
    records: Sequence[Mapping[str, object]],
    relation_to_domain: Mapping[int, str],
) -> List[Dict[str, object]]:
    """按语义域汇总MRR、Mean Rank与Hits@K以及关系数和三元组数。"""

    grouped: Dict[str, List[int]] = defaultdict(list)
    triples: Dict[str, set] = defaultdict(set)
    relations: Dict[str, set] = defaultdict(set)
    unknown = []
    for record in records:
        relation_id = int(record["relation_id"])
        domain = relation_to_domain.get(relation_id)
        if domain is None:
            unknown.append(relation_id)
            continue
        grouped[domain].append(int(record["rank"]))
        triples[domain].add(int(record["triple_index"]))
        relations[domain].add(relation_id)
    if unknown:
        raise ValueError("关系编号缺少语义域映射：{}".format(sorted(set(unknown))))

    rows = []
    for domain in sorted(grouped):
        ranks = np.asarray(grouped[domain], dtype=np.float64)
        rows.append(
            {
                "semantic_domain": domain,
                "relation_count": int(len(relations[domain])),
                "triple_count": int(len(triples[domain])),
                "query_count": int(ranks.size),
                "mrr": float(np.mean(1.0 / ranks)),
                "mean_rank": float(np.mean(ranks)),
                "hits_at_1": _hits(ranks, 1),
                "hits_at_3": _hits(ranks, 3),
                "hits_at_10": _hits(ranks, 10),
            }
        )
    rows.sort(key=lambda row: (-row["query_count"], row["semantic_domain"]))
    return rows


def build_paired_query_table(
    new_records: Sequence[Mapping[str, object]],
    base_records: Sequence[Mapping[str, object]],
    relation_to_domain: Mapping[int, str],
) -> List[Dict[str, object]]:
    """按查询主键配对两组排名，返回逐查询的语义域与倒数排名差。"""

    def _index(records: Sequence[Mapping[str, object]]) -> Dict[Tuple[int, str], Mapping]:
        return {
            (int(record["triple_index"]), str(record["direction"])): record
            for record in records
        }

    new_index = _index(new_records)
    base_index = _index(base_records)
    if set(new_index) != set(base_index):
        only_new = len(set(new_index).difference(base_index))
        only_base = len(set(base_index).difference(new_index))
        raise ValueError(
            "两组排名的查询主键不一致：仅新{}条，仅基准{}条".format(only_new, only_base)
        )

    paired = []
    for key in sorted(new_index):
        new_record = new_index[key]
        base_record = base_index[key]
        for field_name in ("head_id", "relation_id", "tail_id"):
            if int(new_record[field_name]) != int(base_record[field_name]):
                raise ValueError("查询{}的{}不一致".format(key, field_name))
        relation_id = int(new_record["relation_id"])
        domain = relation_to_domain.get(relation_id)
        if domain is None:
            raise ValueError("关系编号缺少语义域映射：{}".format(relation_id))
        new_rr = 1.0 / float(new_record["rank"])
        base_rr = 1.0 / float(base_record["rank"])
        paired.append(
            {
                "triple_index": int(new_record["triple_index"]),
                "direction": str(new_record["direction"]),
                "head_id": int(new_record["head_id"]),
                "tail_id": int(new_record["tail_id"]),
                "relation_id": relation_id,
                "semantic_domain": domain,
                "new_rank": int(new_record["rank"]),
                "base_rank": int(base_record["rank"]),
                "new_reciprocal_rank": new_rr,
                "base_reciprocal_rank": base_rr,
                "delta_reciprocal_rank": new_rr - base_rr,
            }
        )
    return paired


def domain_decomposition(
    paired: Sequence[Mapping[str, object]],
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """把全局配对MRR增益按语义域分账，并校验各域贡献之和等于全局增益。"""

    if not paired:
        raise ValueError("配对查询不能为空")
    total = float(len(paired))
    new_mrr = float(np.mean([float(row["new_reciprocal_rank"]) for row in paired]))
    base_mrr = float(np.mean([float(row["base_reciprocal_rank"]) for row in paired]))
    global_delta = new_mrr - base_mrr

    grouped: Dict[str, List[Mapping[str, object]]] = defaultdict(list)
    for row in paired:
        grouped[str(row["semantic_domain"])].append(row)

    rows = []
    for domain in grouped:
        group = grouped[domain]
        delta_sum = float(
            sum(float(row["delta_reciprocal_rank"]) for row in group)
        )
        contribution = delta_sum / total
        rows.append(
            {
                "semantic_domain": domain,
                "query_count": int(len(group)),
                "query_share": float(len(group)) / total,
                "base_mrr": float(
                    np.mean([float(row["base_reciprocal_rank"]) for row in group])
                ),
                "new_mrr": float(
                    np.mean([float(row["new_reciprocal_rank"]) for row in group])
                ),
                "delta": float(
                    np.mean([float(row["delta_reciprocal_rank"]) for row in group])
                ),
                "mrr_delta_contribution": contribution,
                "uplift_share": (
                    contribution / global_delta if global_delta != 0.0 else float("nan")
                ),
                "base_hits_at_1": _hits(
                    np.asarray([float(row["base_rank"]) for row in group]), 1
                ),
                "new_hits_at_1": _hits(
                    np.asarray([float(row["new_rank"]) for row in group]), 1
                ),
                "base_hits_at_10": _hits(
                    np.asarray([float(row["base_rank"]) for row in group]), 10
                ),
                "new_hits_at_10": _hits(
                    np.asarray([float(row["new_rank"]) for row in group]), 10
                ),
            }
        )
    rows.sort(key=lambda row: (-row["mrr_delta_contribution"], row["semantic_domain"]))

    contribution_sum = float(sum(row["mrr_delta_contribution"] for row in rows))
    identity_error = abs(contribution_sum - global_delta)
    audit = {
        "paired_query_count": int(total),
        "base_mrr": base_mrr,
        "new_mrr": new_mrr,
        "global_delta": global_delta,
        "contribution_sum": contribution_sum,
        "contribution_identity_error": identity_error,
        "contribution_identity_passed": bool(identity_error <= 1e-9),
        "domain_count": int(len(rows)),
    }
    if not audit["contribution_identity_passed"]:
        raise RuntimeError(
            "按域分账未通过恒等式校验：误差{}".format(identity_error)
        )
    return rows, audit


def annotate_specialist_coverage(
    domain_rows: Sequence[Mapping[str, object]],
    client_primary_domains: Sequence[str],
) -> List[Dict[str, object]]:
    """标注每个语义域有多少个以该域为主域的客户端。"""

    counts: Dict[str, int] = defaultdict(int)
    for domain in client_primary_domains:
        counts[str(domain)] += 1
    rows = []
    for row in domain_rows:
        domain = str(row["semantic_domain"])
        annotated = dict(row)
        annotated["specialist_client_count"] = int(counts.get(domain, 0))
        annotated["has_specialist_client"] = bool(counts.get(domain, 0) > 0)
        rows.append(annotated)
    return rows


def weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    """按查询数加权求均值，权重总和为0时返回NaN。"""

    total = float(sum(weights))
    if total <= 0.0:
        return float("nan")
    return float(sum(float(v) * float(w) for v, w in zip(values, weights)) / total)


def cluster_bootstrap_mean(
    values: Sequence[float],
    clusters: Sequence[object],
    iterations: int = 2000,
    seed: int = 20261126,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """按簇重采样估计均值置信区间，同一三元组的头尾查询落在同一簇。"""

    if len(values) != len(clusters):
        raise ValueError("数值与簇标记长度不一致")
    if iterations <= 0:
        raise ValueError("bootstrap迭代次数必须大于0")
    values_array = np.asarray(values, dtype=np.float64)
    cluster_index: Dict[object, int] = {}
    index_array = np.empty(len(clusters), dtype=np.int64)
    for position, cluster in enumerate(clusters):
        index_array[position] = cluster_index.setdefault(cluster, len(cluster_index))
    cluster_count = len(cluster_index)
    sums = np.bincount(index_array, weights=values_array, minlength=cluster_count)
    counts = np.bincount(index_array, minlength=cluster_count).astype(np.float64)
    rng = np.random.RandomState(int(seed))
    estimates = np.empty(int(iterations), dtype=np.float64)
    for iteration in range(int(iterations)):
        draw = rng.randint(0, cluster_count, cluster_count)
        denominator = counts[draw].sum()
        estimates[iteration] = sums[draw].sum() / denominator
    alpha = (1.0 - float(confidence)) / 2.0
    return {
        "mean": float(np.mean(values_array)),
        "lower": float(np.percentile(estimates, 100.0 * alpha)),
        "upper": float(np.percentile(estimates, 100.0 * (1.0 - alpha))),
        "cluster_count": int(cluster_count),
        "iterations": int(iterations),
    }


def write_rows_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """把同构字典列表写成带BOM的UTF-8 CSV，缺失键按并集补齐。"""

    normalized = Path(path).expanduser().resolve()
    normalized.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        normalized.write_text("", encoding="utf-8-sig")
        return
    field_names: List[str] = []
    for row in rows:
        for key in row:
            if key not in field_names:
                field_names.append(str(key))
    with normalized.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in field_names})
