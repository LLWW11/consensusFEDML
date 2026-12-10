"""离线冻结 Metro 的 METIS 分区并对照原批次。"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import torch

from .experiment import (
    METRO_FB15K237_METIS_SUITE,
    METRO_WN18RR_METIS_SUITE,
    METRO_WN18RR_SUITE,
    METRO_YAGO3_10_GAMMA24_150ROUND_SUITE,
    METRO_YAGO3_10_METIS_SUITE,
    PACKAGE_DIR,
    PreparedExperiment,
    RESUMABLE_SUITE,
    SUITE_CASES,
    load_case,
    load_recipe,
    prepare_cases,
)
from .tasks.kge.data import file_sha256, load_frozen_dataset
from .tasks.kge.metis_partition import build_metis_artifact


METIS_BASELINES = {
    METRO_WN18RR_METIS_SUITE: METRO_WN18RR_SUITE,
    METRO_FB15K237_METIS_SUITE: RESUMABLE_SUITE,
    METRO_YAGO3_10_METIS_SUITE: METRO_YAGO3_10_GAMMA24_150ROUND_SUITE,
}


def _baseline_cases(suite: str) -> tuple:
    """读取原批次的 Metro 三组，跳过同批次的 OPEN 场景。"""
    return tuple(
        name for name in SUITE_CASES[METIS_BASELINES[suite]]
        if load_case(name).network == "metro"
    )


def _freeze(suite: str) -> dict:
    """从指定原批次读取数据和划分参数，生成独立冻结分区。"""
    case = load_case(_baseline_cases(suite)[0])
    recipe = load_recipe(METIS_BASELINES[suite])
    directory = PACKAGE_DIR / case.data_directory
    dataset = load_frozen_dataset(case.dataset, directory)
    return build_metis_artifact(
        dataset, file_sha256(directory / "input_manifest.json"),
        case.client_count, recipe.seed, recipe.partition_load_tolerance,
    )


def _round_exposure(prepared: PreparedExperiment) -> dict:
    """汇总逐轮调度覆盖的实体、关系和每个本地周期的正样本。"""
    partitions = prepared.federated_data.partitions
    entities = [set(partition.entity_ids.tolist()) for partition in partitions]
    relations = [set(partition.relation_ids.tolist()) for partition in partitions]
    rounds = []
    for number, topology in enumerate(prepared.topologies, start=1):
        active = topology.active_client_indexes
        rounds.append({
            "round": number,
            "active_clients": len(active),
            "unique_entities": len(set().union(*(entities[client] for client in active))),
            "unique_relations": len(set().union(*(relations[client] for client in active))),
            "positive_triples_per_local_epoch": sum(partitions[client].triple_count for client in active),
        })
    totals = sum(record["positive_triples_per_local_epoch"] for record in rounds)
    if totals != prepared.schedule["scheduled_positive_triples_per_local_epoch"]:
        raise ValueError("逐轮正样本数与 V6 调度审计不一致")
    return {
        "schedule_sha256": prepared.schedule["schedule_hash"],
        "mean_unique_entities": mean(record["unique_entities"] for record in rounds),
        "mean_unique_relations": mean(record["unique_relations"] for record in rounds),
        "total_positive_triples_per_local_epoch": totals,
        "rounds": rounds,
    }


def _compare(suite: str) -> dict:
    """先通过两批冻结合同，再用相同统计和调度口径整理离线对照。"""
    baseline = METIS_BASELINES[suite]
    fields = (
        "partition_strategy", "partition_hash", "client_count", "total_train_triple_count",
        "min_client_triple_count", "max_client_triple_count", "max_relative_load_deviation",
        "mean_largest_component_entity_fraction", "triple_weighted_dominant_domain_purity",
        "entity_replication_factor", "shared_entity_fraction",
    )
    comparison = {}
    for batch, cases in ((baseline, _baseline_cases(suite)), (suite, SUITE_CASES[suite])):
        prepared = list(prepare_cases(cases, load_recipe(batch)))
        summary = prepared[0].federated_data.summary()
        comparison[batch] = {
            "partition": {field: summary[field] for field in fields},
            "methods": {item.case.method: _round_exposure(item) for item in prepared},
        }
        if "metis_generation" in summary:
            comparison[batch]["generation"] = summary["metis_generation"]
    for method, result in comparison[baseline]["methods"].items():
        if result["schedule_sha256"] != comparison[suite]["methods"][method]["schedule_sha256"]:
            raise ValueError("两组对照的 Metro 调度不一致：" + method)
    return comparison


def _write_json(path: Path, payload: dict, *, compact: bool) -> str:
    """原子写入 UTF-8 JSON，并返回包含换行的文件 SHA-256。"""
    options = {"separators": (",", ":")} if compact else {"indent": 2}
    contents = (json.dumps(payload, sort_keys=True, ensure_ascii=False, **options) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staged = Path(temporary.name)
        temporary.write(contents)
    try:
        staged.replace(path)
    finally:
        if staged.exists():
            staged.unlink()
    return hashlib.sha256(contents).hexdigest()


def main(argv=None) -> None:
    """运行可重复的冻结或离线对照，并打印输出路径和指纹。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "compare"))
    parser.add_argument("--suite", choices=tuple(METIS_BASELINES), default=METRO_WN18RR_METIS_SUITE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    freezing = args.command == "freeze"
    result = _freeze(args.suite) if freezing else _compare(args.suite)
    digest = _write_json(args.output, result, compact=freezing)
    status = {"output": str(args.output), "sha256": digest}
    if freezing:
        status["partition_hash"] = result["partition_hash"]
    print(json.dumps(status, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
