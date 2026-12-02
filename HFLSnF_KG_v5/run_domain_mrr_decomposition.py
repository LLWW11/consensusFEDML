"""离线按语义域分解MRR：读取既有逐查询排名，不训练、不重新评测。"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .tasks.kge import load_dataset
from .tasks.kge.domain_metrics import (
    annotate_specialist_coverage,
    build_paired_query_table,
    cluster_bootstrap_mean,
    domain_decomposition,
    domain_metrics,
    load_query_rank_records,
    relation_domain_lookup,
    weighted_mean,
    write_rows_csv,
)
from .tasks.kge.graph_semantic_partition import (
    partition_train_triples_by_semantic_domain_graph_local,
)


PACKAGE_DIR = Path(__file__).resolve().parent
SEEDS = (42, 2024, 2025)

# 运行臂：名称 -> 相对于工作区根的目录匹配模板
ARM_PATTERNS = {
    "graph_semantic": (
        "HFLSnF_KG_v5/results/graph_semantic/"
        "hflsnf_kg_v5_graph_semantic_seed{seed}_150round_cuda_*"
    ),
    "graph_semantic_hflnosnf": (
        "HFLSnF_KG_v5/results/graph_semantic/"
        "hflsnf_kg_v5_graph_semantic_hflnosnf_seed{seed}_150round_cuda_*"
    ),
    "graph_semantic_flnosnf": (
        "HFLSnF_KG_v5/results/graph_semantic/"
        "hflsnf_kg_v5_graph_semantic_flnosnf_seed{seed}_150round_cuda_*"
    ),
    "mechanism_graph_only": (
        "HFLSnF_KG_v5/results/graph_semantic_mechanism_ablation/"
        "hflsnf_kg_v5_graph_only_seed{seed}_150round_cuda_*"
    ),
    "mechanism_semantic_only": (
        "HFLSnF_KG_v5/results/graph_semantic_mechanism_ablation/"
        "hflsnf_kg_v5_semantic_only_seed{seed}_150round_cuda_*"
    ),
}
BASELINE_PATTERN = (
    "HFLSnF_KG_v4/results/overelapTest/overlap_ablation_batch_*/official12/"
    "original_seed{seed}"
)
# 官方补跑目录（优先）与运行目录内的 full_official_evaluation（回退）
OFFICIAL_DIR_PATTERN = {
    "graph_semantic": (
        "HFLSnF_KG_v5/results/graph_semantic/graph_semantic_batch_*/official3/"
        "graph_semantic_seed{seed}"
    ),
    "mechanism_graph_only": (
        "HFLSnF_KG_v5/results/graph_semantic_mechanism_ablation/"
        "mechanism_ablation_batch_*/official6/graph_only_seed{seed}"
    ),
    "mechanism_semantic_only": (
        "HFLSnF_KG_v5/results/graph_semantic_mechanism_ablation/"
        "mechanism_ablation_batch_*/official6/semantic_only_seed{seed}"
    ),
}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """解析工作区、数据集与输出目录。"""

    parser = argparse.ArgumentParser(
        description="按Freebase语义域分解filtered MRR（离线，不训练）"
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=PACKAGE_DIR.parent,
        help="包含HFLSnF_KG_v4与HFLSnF_KG_v5的工作区根目录",
    )
    parser.add_argument("--dataset", default="fb15k-237")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PACKAGE_DIR / "results" / "domain_mrr_decomposition",
    )
    parser.add_argument(
        "--bootstrap-iterations", type=int, default=2000
    )
    parser.add_argument("--bootstrap-seed", type=int, default=20261126)
    parser.add_argument(
        "--skip-partition-replay",
        action="store_true",
        help="跳过分区重放（则不做域内/域外对照，只出按域分解）",
    )
    return parser.parse_args(argv)


def _latest(pattern: str, workspace_root: Path) -> Optional[Path]:
    """返回匹配模板的最新目录，找不到返回None。"""

    matches = sorted(Path(workspace_root).glob(pattern))
    directories = [path for path in matches if path.is_dir()]
    return directories[-1] if directories else None


def locate_rank_file(
    workspace_root: Path,
    arm: str,
    seed: int,
) -> Optional[Path]:
    """定位一个实验臂的逐查询排名文件，优先官方补跑目录。"""

    official_pattern = OFFICIAL_DIR_PATTERN.get(arm)
    if official_pattern is not None:
        official_dir = _latest(official_pattern.format(seed=seed), workspace_root)
        if official_dir is not None:
            candidate = official_dir / "query_ranks.csv"
            if candidate.is_file():
                return candidate
    run_dir = _latest(ARM_PATTERNS[arm].format(seed=seed), workspace_root)
    if run_dir is None:
        return None
    candidate = run_dir / "full_official_evaluation" / "query_ranks.csv"
    return candidate if candidate.is_file() else None


def locate_baseline_rank_file(workspace_root: Path, seed: int) -> Optional[Path]:
    """定位冻结V4官方原始划分的逐查询排名文件。"""

    path = _latest(BASELINE_PATTERN.format(seed=seed), workspace_root)
    if path is None:
        return None
    candidate = path / "query_ranks.csv"
    return candidate if candidate.is_file() else None


def load_primary_domains(run_dir: Path) -> Optional[List[str]]:
    """读取语义分区摘要中的客户端主域列表。"""

    summary_path = run_dir / "client_partition_summary.json"
    if not summary_path.is_file():
        return None
    with summary_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    domains = payload.get("client_primary_domains")
    if not isinstance(domains, list):
        return None
    return [str(value) for value in domains]


def replay_ownership(
    dataset,
    seed: int,
    expected_partition_hash: str,
    client_count: int,
    load_tolerance: float,
    search_restarts: int,
) -> Tuple[Dict[int, set], Dict[int, set]]:
    """重放语义分区，返回头实体与全实体两套归属表，并校验分区哈希。"""

    federated = partition_train_triples_by_semantic_domain_graph_local(
        dataset,
        client_count=client_count,
        seed=seed,
        load_tolerance=load_tolerance,
        search_restarts=search_restarts,
    )
    if federated.partition_hash != expected_partition_hash:
        raise RuntimeError(
            "分区重放哈希不一致：seed={} 重放={} 记录={}".format(
                seed, federated.partition_hash, expected_partition_hash
            )
        )
    head_owners: Dict[int, set] = {}
    entity_owners: Dict[int, set] = {}
    for partition in federated.partitions:
        client_id = int(partition.client_id)
        for head_id in partition.head_entity_ids.tolist():
            head_owners.setdefault(int(head_id), set()).add(client_id)
        for entity_id in partition.entity_ids.tolist():
            entity_owners.setdefault(int(entity_id), set()).add(client_id)
    return head_owners, entity_owners


def _query_domain_masks(
    paired: Sequence[Mapping[str, object]],
    primary_domains: Sequence[str],
    head_owners: Mapping[int, set],
    entity_owners: Mapping[int, set],
) -> Tuple[List[bool], List[bool]]:
    """返回两条域内标记：证据实体域内、头实体域内。"""

    evidence_flags: List[bool] = []
    head_flags: List[bool] = []
    for row in paired:
        domain = str(row["semantic_domain"])
        is_head_prediction = str(row["direction"]) == "head"
        evidence_entity = int(row["tail_id"]) if is_head_prediction else int(row["head_id"])
        head_entity = int(row["head_id"])

        def _owned(entity_id: int, owners: Mapping[int, set]) -> bool:
            return any(
                primary_domains[client] == domain
                for client in owners.get(entity_id, ())
            )

        evidence_flags.append(_owned(evidence_entity, entity_owners))
        head_flags.append(_owned(head_entity, head_owners))
    return evidence_flags, head_flags


def _masked_delta(
    paired: Sequence[Mapping[str, object]],
    mask: Sequence[bool],
) -> Optional[float]:
    """返回掩码子集上的平均倒数排名差。"""

    values = [
        float(row["delta_reciprocal_rank"])
        for row, selected in zip(paired, mask)
        if selected
    ]
    if not values:
        return None
    return float(np.mean(values))


def _masked_delta_ci(
    paired: Sequence[Mapping[str, object]],
    mask: Sequence[bool],
    iterations: int,
    seed: int,
) -> Optional[Dict[str, float]]:
    """返回掩码子集平均倒数排名差的簇自助置信区间。"""

    values = [
        float(row["delta_reciprocal_rank"])
        for row, selected in zip(paired, mask)
        if selected
    ]
    clusters = [
        int(row["triple_index"])
        for row, selected in zip(paired, mask)
        if selected
    ]
    if not values:
        return None
    return cluster_bootstrap_mean(
        values, clusters, iterations=iterations, seed=seed
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """执行按域分解并把全部产物写入输出目录。"""

    args = parse_args(argv)
    workspace_root = Path(args.workspace_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(args.dataset)
    relation_to_domain = relation_domain_lookup(dataset)

    arms = [name for name in ARM_PATTERNS if name != "graph_semantic_flnosnf"]
    rank_files: Dict[Tuple[str, int], Path] = {}
    missing = []
    for arm in arms:
        for seed in SEEDS:
            path = locate_rank_file(workspace_root, arm, seed)
            if path is None:
                missing.append("{} seed{}".format(arm, seed))
            else:
                rank_files[(arm, seed)] = path
    for seed in SEEDS:
        path = locate_baseline_rank_file(workspace_root, seed)
        if path is None:
            missing.append("baseline seed{}".format(seed))
        else:
            rank_files[("baseline", seed)] = path
    if missing:
        raise FileNotFoundError("缺少逐查询排名：{}".format(missing))

    # 1) 每个运行、每个语义域的绝对指标
    per_run_rows: List[Dict[str, object]] = []
    records_cache: Dict[Tuple[str, int], List[Dict[str, object]]] = {}
    for (arm, seed), path in sorted(rank_files.items()):
        records = load_query_rank_records(path)
        records_cache[(arm, seed)] = records
        for row in domain_metrics(records, relation_to_domain):
            enriched = dict(row)
            enriched["arm"] = arm
            enriched["seed"] = int(seed)
            enriched["rank_file"] = str(path)
            per_run_rows.append(enriched)
    write_rows_csv(output_dir / "domain_metrics_by_run.csv", per_run_rows)

    # 2) 每个对照、每个语义域的配对分账（三种子汇总）
    comparisons = [
        ("graph_semantic_vs_baseline", "graph_semantic", "baseline"),
        ("graph_only_vs_baseline", "mechanism_graph_only", "baseline"),
        ("semantic_only_vs_baseline", "mechanism_semantic_only", "baseline"),
        ("semantic_marginal_full_vs_graph_only", "graph_semantic", "mechanism_graph_only"),
        ("graph_marginal_full_vs_semantic_only", "graph_semantic", "mechanism_semantic_only"),
    ]
    decomposition_rows: List[Dict[str, object]] = []
    audit_blocks: Dict[str, object] = {}
    for label, new_arm, base_arm in comparisons:
        pooled: Dict[str, List[Dict[str, object]]] = {}
        audits = []
        for seed in SEEDS:
            paired = build_paired_query_table(
                records_cache[(new_arm, seed)],
                records_cache[(base_arm, seed)],
                relation_to_domain,
            )
            rows, audit = domain_decomposition(paired)
            audits.append(audit)
            for row in rows:
                pooled.setdefault(str(row["semantic_domain"]), []).append(row)
        merged = []
        for domain in pooled:
            group = pooled[domain]
            weights = [float(row["query_count"]) for row in group]
            merged.append(
                {
                    "comparison": label,
                    "semantic_domain": domain,
                    "query_count": int(sum(weights)),
                    "base_mrr": weighted_mean([row["base_mrr"] for row in group], weights),
                    "new_mrr": weighted_mean([row["new_mrr"] for row in group], weights),
                    "delta": weighted_mean([row["delta"] for row in group], weights),
                    "mrr_delta_contribution": float(
                        np.mean([row["mrr_delta_contribution"] for row in group])
                    ),
                    "base_hits_at_1": weighted_mean(
                        [row["base_hits_at_1"] for row in group], weights
                    ),
                    "new_hits_at_1": weighted_mean(
                        [row["new_hits_at_1"] for row in group], weights
                    ),
                    "seed_count": int(len(group)),
                }
            )
        merged.sort(key=lambda row: (-row["mrr_delta_contribution"], row["semantic_domain"]))
        decomposition_rows.extend(merged)
        audit_blocks[label] = {
            "per_seed": audits,
            "pooled_global_delta": float(
                np.mean([audit["global_delta"] for audit in audits])
            ),
        }
    write_rows_csv(output_dir / "domain_decomposition.csv", decomposition_rows)

    # 3) 专属客户端覆盖标注
    coverage_rows = []
    coverage_notes = {}
    for arm in ("graph_semantic", "mechanism_semantic_only"):
        run_dir = _latest(ARM_PATTERNS[arm].format(seed=42), workspace_root)
        if run_dir is None:
            continue
        primary = load_primary_domains(run_dir)
        if primary is None:
            continue
        coverage_notes[arm] = dict(Counter(primary))
        subset = [
            row
            for row in decomposition_rows
            if row["comparison"] == "graph_semantic_vs_baseline"
        ]
        for row in annotate_specialist_coverage(subset, primary):
            enriched = dict(row)
            enriched["partition_arm"] = arm
            coverage_rows.append(enriched)
    write_rows_csv(output_dir / "specialist_coverage.csv", coverage_rows)

    coverage_contrast = []
    for arm, subset in (
        ("graph_semantic_vs_baseline", [r for r in coverage_rows if r["partition_arm"] == "graph_semantic"]),
    ):
        total_queries = float(sum(float(r["query_count"]) for r in subset))
        for flag in (True, False):
            group = [r for r in subset if bool(r["has_specialist_client"]) is flag]
            if not group:
                continue
            weights = [float(r["query_count"]) for r in group]
            coverage_contrast.append(
                {
                    "comparison": arm,
                    "has_specialist_client": flag,
                    "domain_count": len(group),
                    "query_count": int(sum(weights)),
                    "query_share": float(sum(weights)) / total_queries,
                    "weighted_base_mrr": weighted_mean([r["base_mrr"] for r in group], weights),
                    "weighted_new_mrr": weighted_mean([r["new_mrr"] for r in group], weights),
                    "weighted_delta": weighted_mean([r["delta"] for r in group], weights),
                    "unweighted_mean_delta": float(np.mean([r["delta"] for r in group])),
                }
            )
    write_rows_csv(output_dir / "coverage_contrast.csv", coverage_contrast)

    # 4) 域内查询 vs 域外查询的双重差分
    did_rows: List[Dict[str, object]] = []
    replay_audit = []
    if not args.skip_partition_replay:
        for seed in SEEDS:
            run_dir = _latest(ARM_PATTERNS["graph_semantic"].format(seed=seed), workspace_root)
            if run_dir is None:
                raise FileNotFoundError("找不到语义分区运行目录：seed={}".format(seed))
            with (run_dir / "client_partition_summary.json").open(
                "r", encoding="utf-8"
            ) as handle:
                partition_summary = json.load(handle)
            primary_domains = [str(v) for v in partition_summary["client_primary_domains"]]
            head_owners, entity_owners = replay_ownership(
                dataset,
                seed=seed,
                expected_partition_hash=str(partition_summary["partition_hash"]),
                client_count=int(partition_summary["client_count"]),
                load_tolerance=float(partition_summary["load_tolerance"]),
                search_restarts=int(partition_summary["search_restarts"]),
            )
            replay_audit.append(
                {
                    "seed": int(seed),
                    "partition_hash": str(partition_summary["partition_hash"]),
                    "replay_passed": True,
                    "client_count": int(partition_summary["client_count"]),
                }
            )
            paired_by_arm = {}
            for arm in ("graph_semantic", "mechanism_graph_only", "mechanism_semantic_only"):
                paired_by_arm[arm] = build_paired_query_table(
                    records_cache[(arm, seed)],
                    records_cache[("baseline", seed)],
                    relation_to_domain,
                )
            masks = {}
            for arm, paired in paired_by_arm.items():
                evidence_mask, head_mask = _query_domain_masks(
                    paired, primary_domains, head_owners, entity_owners
                )
                masks[arm] = (evidence_mask, head_mask)
            for definition, index in (("evidence_entity", 0), ("head_entity", 1)):
                for arm in ("graph_semantic", "mechanism_graph_only", "mechanism_semantic_only"):
                    paired = paired_by_arm[arm]
                    mask = masks[arm][index]
                    inverse = [not value for value in mask]
                    delta_in = _masked_delta(paired, mask)
                    delta_out = _masked_delta(paired, inverse)
                    ci_in = _masked_delta_ci(
                        paired, mask, args.bootstrap_iterations, args.bootstrap_seed
                    )
                    ci_out = _masked_delta_ci(
                        paired, inverse, args.bootstrap_iterations, args.bootstrap_seed
                    )
                    did_rows.append(
                        {
                            "definition": definition,
                            "seed": int(seed),
                            "arm": arm,
                            "in_domain_queries": int(sum(mask)),
                            "out_domain_queries": int(sum(inverse)),
                            "in_domain_delta": delta_in,
                            "out_domain_delta": delta_out,
                            "in_domain_ci_lower": ci_in["lower"] if ci_in else None,
                            "in_domain_ci_upper": ci_in["upper"] if ci_in else None,
                            "out_domain_ci_lower": ci_out["lower"] if ci_out else None,
                            "out_domain_ci_upper": ci_out["upper"] if ci_out else None,
                            "did_vs_baseline": (
                                delta_in - delta_out
                                if delta_in is not None and delta_out is not None
                                else None
                            ),
                        }
                    )
    write_rows_csv(output_dir / "in_domain_contrast.csv", did_rows)

    did_summary = []
    for definition in ("evidence_entity", "head_entity"):
        for arm in ("graph_semantic", "mechanism_graph_only", "mechanism_semantic_only"):
            group = [
                row
                for row in did_rows
                if row["definition"] == definition and row["arm"] == arm
            ]
            if not group:
                continue
            did_summary.append(
                {
                    "definition": definition,
                    "arm": arm,
                    "seed_count": len(group),
                    "mean_in_domain_delta": float(np.mean([r["in_domain_delta"] for r in group])),
                    "mean_out_domain_delta": float(np.mean([r["out_domain_delta"] for r in group])),
                    "mean_did": float(np.mean([r["did_vs_baseline"] for r in group])),
                    "did_min": float(np.min([r["did_vs_baseline"] for r in group])),
                    "did_max": float(np.max([r["did_vs_baseline"] for r in group])),
                }
            )
    write_rows_csv(output_dir / "in_domain_summary.csv", did_summary)

    # 5) 机读汇总
    summary = {
        "status": "passed",
        "analysis_scope": "离线按语义域分解filtered MRR（不训练、不重新评测）",
        "dataset": str(args.dataset),
        "seeds": list(SEEDS),
        "domain_count": int(len(set(relation_to_domain.values()))),
        "relation_count": int(len(relation_to_domain)),
        "rank_files": {
            "{}::{}".format(arm, seed): str(path)
            for (arm, seed), path in sorted(rank_files.items())
        },
        "decomposition_audit": audit_blocks,
        "specialist_coverage": {
            arm: counts for arm, counts in coverage_notes.items()
        },
        "coverage_contrast": coverage_contrast,
        "in_domain_summary": did_summary,
        "partition_replay_audit": replay_audit,
        "bootstrap": {
            "iterations": int(args.bootstrap_iterations),
            "seed": int(args.bootstrap_seed),
            "cluster": "triple_index（同一三元组的头尾查询同簇）",
        },
    }
    with (output_dir / "domain_mrr_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print("输出目录：{}".format(output_dir))
    print("语义域数：{}，关系数：{}".format(summary["domain_count"], summary["relation_count"]))
    for block in did_summary:
        print(
            "{definition:>14} {arm:>26} 域内{mean_in:+.5f} 域外{mean_out:+.5f} Δ={mean_did:+.5f}".format(
                definition=block["definition"],
                arm=block["arm"],
                mean_in=block["mean_in_domain_delta"],
                mean_out=block["mean_out_domain_delta"],
                mean_did=block["mean_did"],
            )
        )


if __name__ == "__main__":
    main()
