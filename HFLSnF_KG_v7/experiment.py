"""解析第七版单场景实验并校验冻结数据、分区和调度。"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import yaml

from .core.hypergraph import AGGREGATION, HypergraphConfig
from .core.topology import MatlabTopologyProvider, RoundTopology
from .tasks.kge.data import file_sha256, load_frozen_dataset
from .tasks.kge.federated_data import FederatedKnowledgeGraphData
from .tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local


PACKAGE_DIR = Path(__file__).absolute().parent
CASE_NAME = "metro-fb15k237-hflsnf-hgnn"
RESUMABLE_SUITE = "metro_fb15k237_hflsnf_hgnn"
RESUMABLE_SUITES = (RESUMABLE_SUITE,)
SUITE_CASES = {RESUMABLE_SUITE: (CASE_NAME,)}
CONFIG_DIR = PACKAGE_DIR / "configs"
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
        """返回冻结的存储转发调度方法名。"""
        return "HFLSnF"


@dataclass(frozen=True)
class PreparedExperiment:
    """保存训练入口可以直接使用的预检结果。"""

    case: CaseConfig
    training: TrainingConfig
    federated_data: FederatedKnowledgeGraphData
    topologies: Tuple[RoundTopology, ...]
    schedule: dict
    topology_metadata: dict
    hgnn: HypergraphConfig = HypergraphConfig()

    def audit(self) -> dict:
        """输出足以辨认输入和实验口径的预检摘要。"""
        result = {
            "case": self.case.name,
            "method": self.case.method,
            "aggregation": AGGREGATION,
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
        return result

    def binding(self) -> dict:
        """将冻结配方和超图配方一同绑定到批次与恢复检查点。"""
        return {"case": asdict(self.case), "training": asdict(self.training),
                "hgnn": asdict(self.hgnn), "audit": self.audit()}


def load_case() -> CaseConfig:
    """加载唯一的 Metro HFLSnF 超图场景。"""
    path = CONFIG_DIR / "metro-fb15k237-hflsnf.yaml"
    return CaseConfig(name=CASE_NAME, **yaml.safe_load(path.read_text(encoding="utf-8")))


def load_recipe() -> TrainingConfig:
    """加载与 V6 对照完全相同的本地训练配方。"""
    return TrainingConfig(**yaml.safe_load((CONFIG_DIR / "training.yaml").read_text(encoding="utf-8")))


def load_hgnn_config() -> HypergraphConfig:
    """加载独立的超图网络与校准参数。"""
    return HypergraphConfig(**yaml.safe_load((CONFIG_DIR / "hgnn.yaml").read_text(encoding="utf-8")))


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


def _mat_topologies(case: CaseConfig, training: TrainingConfig) -> tuple:
    """校验已有 MAT 输入并读取正式训练窗口的参与及分组。"""
    if not case.topology_file or not case.topology_sha256:
        raise ValueError("MAT 场景必须提供调度文件及内容哈希")
    path = PACKAGE_DIR / case.topology_file
    if file_sha256(path) != case.topology_sha256:
        raise ValueError("MAT 调度文件与冻结内容哈希不一致：{}".format(path))
    provider = MatlabTopologyProvider(
        path, case.architecture, case.snf_enabled, "fixed",
        training.topology_util, case.client_count, "strict",
    )
    metadata = provider.describe()
    if (str(metadata["TopoOption"]).lower() != case.network
            or metadata["group_capacity"] != case.edge_slots):
        raise ValueError("MAT 的拓扑名称或边缘槽位与配置不一致")
    metadata["schedule_provenance"] = case.topology_provenance
    return tuple(provider.get_round(index) for index in range(training.rounds)), metadata


def prepare_case(case: CaseConfig, training: TrainingConfig, data: FederatedKnowledgeGraphData = None) -> PreparedExperiment:
    """校验数据分区和逐轮调度的冻结指纹。"""
    if case.network != "metro" or case.architecture != "hfl" or not case.snf_enabled:
        raise ValueError("第七版只接受 Metro HFLSnF 冻结调度")
    topologies, metadata = _mat_topologies(case, training)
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
            "冻结合同不匹配，场景 {}，分区 {}，调度 {}".format(
                case.name, data.partition_hash, schedule["schedule_hash"],
            )
        )
    return PreparedExperiment(case, training, data, topologies, schedule, metadata, load_hgnn_config())
