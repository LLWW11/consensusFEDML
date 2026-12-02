"""解析第六版实验配置并校验数据、分区和原始调度。"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import yaml

from .core.topology import MatlabTopologyProvider, RoundTopology
from .tasks.kge.data import file_sha256, load_frozen_dataset
from .tasks.kge.federated_data import FederatedKnowledgeGraphData
from .tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local


PACKAGE_DIR = Path(__file__).absolute().parent
BASELINE_SUITE = "dim128_neg256"
RESUMABLE_SUITE = "dim256_neg256"
CASE_NAMES = ("metro-fb15k237", "open-wn18rr")
SUITE_CASES = {
    BASELINE_SUITE: CASE_NAMES,
    RESUMABLE_SUITE: tuple(
        "{}-{}".format(name, method)
        for name in CASE_NAMES
        for method in ("hflsnf", "hflnosnf", "flnosnf")
    ),
}
SUITE_CONFIGS = {
    BASELINE_SUITE: PACKAGE_DIR / "configs" / "rotate_hflsnf_seed42_150round",
    RESUMABLE_SUITE: PACKAGE_DIR / "configs" / "rotate_dim256_neg256_seed42_150round",
}
TRAIN_FILTER = "train"
VALIDATION_FILTER = "train+valid"
TEST_FILTER = "train+valid+test"


@dataclass(frozen=True)
class TrainingConfig:
    """存放同一批实验共享的模型和训练配方。"""

    seed: int
    rounds: int
    embedding_dim: int
    local_epochs: int
    batch_size: int
    negative_sample_count: int
    learning_rate: float
    gamma: float
    adversarial_temperature: float
    partition_load_tolerance: float
    partition_search_restarts: int
    topology_util: float
    validation_max_triples: int
    gradient_query_chunk: int
    query_batch_size: int
    candidate_batch_size: int


@dataclass(frozen=True)
class CaseConfig:
    """绑定单组实验的数据、物理拓扑输入和已有 V5 指纹。"""

    name: str
    dataset: str
    data_directory: str
    network: str
    topology_file: str
    topology_sha256: str
    topology_provenance: str
    client_count: int
    edge_slots: int
    domain_extractor: str
    partition_hash: str
    schedule_hash: str
    architecture: str = "hfl"
    snf_enabled: bool = True

    @property
    def method(self) -> str:
        """返回该分组与存储转发选项对应的实验方法名。"""
        if self.architecture == "fl":
            return "FLnoSnF"
        return "HFLSnF" if self.snf_enabled else "HFLnoSnF"


@dataclass(frozen=True)
class PreparedExperiment:
    """保存训练入口可以直接使用的预检结果。"""

    case: CaseConfig
    training: TrainingConfig
    federated_data: FederatedKnowledgeGraphData
    topologies: Tuple[RoundTopology, ...]
    schedule: dict
    topology_metadata: dict

    def audit(self) -> dict:
        """输出足以辨认输入和实验口径的预检摘要。"""
        return {
            "case": self.case.name,
            "method": self.case.method,
            "dataset": self.federated_data.dataset.summary(),
            "data_manifest_sha256": file_sha256(PACKAGE_DIR / self.case.data_directory / "input_manifest.json"),
            "partition_hash": self.federated_data.partition_hash,
            "topology_sha256": self.case.topology_sha256,
            "topology_schedule_hash": self.schedule["schedule_hash"],
            "topology_provenance": self.case.topology_provenance,
            "client_count": self.case.client_count,
            "edge_slots": self.case.edge_slots,
            "train_truth_filter": TRAIN_FILTER,
            "validation_truth_filter": VALIDATION_FILTER,
            "test_truth_filter": TEST_FILTER,
        }

    def binding(self) -> dict:
        """返回批次清单与续训检查点共享的配置及数据合同。"""
        return {"case": asdict(self.case), "training": asdict(self.training), "audit": self.audit()}


def load_case(name: str) -> CaseConfig:
    """根据唯一场景名读取对应配置，包括旧批次和六组新实验。"""
    for suite, names in SUITE_CASES.items():
        if name in names:
            path = SUITE_CONFIGS[suite] / (name + ".yaml")
            return CaseConfig(name=name, **yaml.safe_load(path.read_text(encoding="utf-8")))
    raise ValueError("未知的实验场景：{}".format(name))


def load_recipe(suite: str = BASELINE_SUITE) -> TrainingConfig:
    """加载指定批次共享的正式训练配方。"""
    path = SUITE_CONFIGS[suite] / "training.yaml"
    return TrainingConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


def schedule_record(topology: RoundTopology) -> dict:
    """使用与 V5 哈希相同的字段和编号描述一个调度轮。"""
    return {
        "source_round_index": topology.source_round_index,
        "groups": topology.copy_groups(),
        "edge_node_ids": {str(key): value for key, value in topology.edge_node_ids.items()},
    }


def audit_schedule(topologies: Tuple[RoundTopology, ...], partitions) -> dict:
    """复算 V5 调度指纹、客户端覆盖和每个本地周期的数据暴露量。"""
    digest = hashlib.sha256()
    counts = []
    selections = dict.fromkeys((partition.client_id for partition in partitions), 0)
    sizes = {partition.client_id: partition.triple_count for partition in partitions}
    scheduled = 0
    for index, topology in enumerate(topologies):
        if topology.source_round_index != index or not topology.participant_count:
            raise ValueError("第 {} 轮的调度必须有活跃客户端且匹配源轮次".format(index + 1))
        record = json.dumps(schedule_record(topology), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest.update(record.encode("utf-8"))
        counts.append(topology.participant_count)
        for client in topology.active_client_indexes:
            selections[client] += 1
            scheduled += sizes[client]
    if not counts or any(value == 0 for value in selections.values()):
        raise ValueError("正式训练窗口必须覆盖全部客户端")
    return {
        "schedule_hash": digest.hexdigest(),
        "rounds": len(counts),
        "participant_mean": float(np.mean(counts)),
        "participant_min": min(counts),
        "participant_max": max(counts),
        "selection_counts": selections,
        "scheduled_positive_triples_per_local_epoch": scheduled,
    }


def prepare_case(case: CaseConfig, training: TrainingConfig, data: FederatedKnowledgeGraphData = None) -> PreparedExperiment:
    """以 V5 的划分和 MAT 解析器校验每组实验的两项冻结指纹。"""
    path = PACKAGE_DIR / case.topology_file
    if file_sha256(path) != case.topology_sha256:
        raise ValueError("MAT 调度文件与冻结内容哈希不一致：{}".format(path))
    if case.architecture == "fl" and (case.snf_enabled or case.edge_slots != 0):
        raise ValueError("FLnoSnF 配置必须关闭存储转发，物理边缘槽位为零")
    provider = MatlabTopologyProvider(
        path, case.architecture, case.snf_enabled, "fixed",
        training.topology_util, case.client_count, "strict",
    )
    metadata = provider.describe()
    group_capacity = 1 if case.architecture == "fl" else case.edge_slots
    if (str(metadata["TopoOption"]).lower() != case.network
            or metadata["group_capacity"] != group_capacity):
        raise ValueError("MAT 的拓扑名称或边缘槽位与配置不一致")
    if case.network == "open" and (
        metadata.get("schedule_provenance") != case.topology_provenance
        or metadata.get("physical_feasibility_validated") != 0
    ):
        raise ValueError("OPEN 调度的重建来源标记与配置不一致")
    metadata["schedule_provenance"] = case.topology_provenance
    topologies = tuple(provider.get_round(index) for index in range(training.rounds))
    if data is None:
        dataset = load_frozen_dataset(case.dataset, PACKAGE_DIR / case.data_directory)
        data = partition_train_triples_by_semantic_domain_graph_local(
            dataset, case.client_count, training.seed, training.partition_load_tolerance,
            training.partition_search_restarts, case.domain_extractor,
        )
    if data.dataset.dataset_name != case.dataset or data.client_count != case.client_count:
        raise ValueError("场景和客户端分区的数据集或规模不一致")
    schedule = audit_schedule(topologies, data.partitions)
    if data.partition_hash != case.partition_hash or schedule["schedule_hash"] != case.schedule_hash:
        raise ValueError(
            "V5 冻结合同不匹配，场景 {}，分区 {}，调度 {}".format(
                case.name, data.partition_hash, schedule["schedule_hash"],
            )
        )
    return PreparedExperiment(case, training, data, topologies, schedule, metadata)


def prepare_cases(names: Tuple[str, ...], training: TrainingConfig):
    """逐组校验冻结调度，同一数据集的三个拓扑共享一次分区复算。"""
    partitions = {}
    for name in names:
        case = load_case(name)
        key = (case.dataset, case.data_directory, case.client_count, case.domain_extractor, case.partition_hash)
        prepared = prepare_case(case, training, partitions.get(key))
        partitions[key] = prepared.federated_data
        yield prepared
