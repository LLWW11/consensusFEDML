"""解析第六版实验配置并校验数据、分区和原始调度。"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import yaml

from .core.topology import MatlabTopologyProvider, RoundTopology
from .tasks.kge.data import file_sha256, load_frozen_dataset
from .tasks.kge.federated_data import METIS_BALANCED, FederatedKnowledgeGraphData
from .tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local
from .tasks.kge.metis_partition import load_frozen_metis_partition


PACKAGE_DIR = Path(__file__).absolute().parent
BASELINE_SUITE = "dim128_neg256"
RESUMABLE_SUITE = "dim256_neg256"
OPEN_LOCAL_EPOCH1_SUITE = "open_local_epoch1"
OPEN_RANDOM_CLIENTS_SUITE = "open_random_clients"
METRO_WN18RR_SUITE = "metro_wn18rr"
METRO_FB15K237_METIS_SUITE = "metro_fb15k237_metis"
METRO_WN18RR_METIS_SUITE = "metro_wn18rr_metis"
METRO_YAGO3_10_SUITE = "metro_yago3_10"
METRO_YAGO3_10_METIS_SUITE = "metro_yago3_10_metis"
METRO_YAGO3_10_100ROUND_SUITE = "metro_yago3_10_100round"
METRO_YAGO3_10_GAMMA24_SUITE = "metro_yago3_10_hflsnf_gamma24"
METRO_YAGO3_10_GAMMA24_150ROUND_SUITE = "metro_yago3_10_gamma24_150round"
RESUMABLE_SUITES = (
    RESUMABLE_SUITE, OPEN_LOCAL_EPOCH1_SUITE, OPEN_RANDOM_CLIENTS_SUITE, METRO_WN18RR_SUITE,
    METRO_FB15K237_METIS_SUITE, METRO_WN18RR_METIS_SUITE, METRO_YAGO3_10_SUITE,
    METRO_YAGO3_10_METIS_SUITE, METRO_YAGO3_10_100ROUND_SUITE, METRO_YAGO3_10_GAMMA24_SUITE,
    METRO_YAGO3_10_GAMMA24_150ROUND_SUITE,
)
CASE_NAMES = ("metro-fb15k237", "open-wn18rr")
SUITE_CASES = {
    BASELINE_SUITE: CASE_NAMES,
    RESUMABLE_SUITE: tuple(
        "{}-{}".format(name, method)
        for name in CASE_NAMES
        for method in ("hflsnf", "hflnosnf", "flnosnf")
    ),
    OPEN_LOCAL_EPOCH1_SUITE: tuple(
        "open-wn18rr-e1-" + method for method in ("hflsnf", "hflnosnf", "flnosnf")
    ),
    OPEN_RANDOM_CLIENTS_SUITE: tuple(
        "open-wn18rr-random-k{}".format(count) for count in (3, 6, 9, 12, 15, 18)
    ),
    # Metro 使用 37 个客户端，场景配置绑定独立的 WN18RR 划分哈希。
    METRO_WN18RR_SUITE: tuple(
        "metro-wn18rr-" + method for method in ("hflsnf", "hflnosnf", "flnosnf")
    ),
    METRO_WN18RR_METIS_SUITE: tuple(
        "metro-wn18rr-metis-" + method for method in ("hflsnf", "hflnosnf", "flnosnf")
    ),
    METRO_FB15K237_METIS_SUITE: tuple(
        "metro-fb15k237-metis-" + method for method in ("hflsnf", "hflnosnf", "flnosnf")
    ),
    METRO_YAGO3_10_SUITE: tuple(
        "metro-yago3-10-" + method for method in ("hflsnf", "hflnosnf", "flnosnf")
    ),
    METRO_YAGO3_10_METIS_SUITE: tuple(
        "metro-yago3-10-metis-" + method for method in ("hflsnf", "hflnosnf", "flnosnf")
    ),
    # 旧批次清单绑定了原场景名、顺序和轮数，缩短训练时使用独立场景。
    METRO_YAGO3_10_100ROUND_SUITE: tuple(
        "metro-yago3-10-100r-" + method for method in ("flnosnf", "hflnosnf", "hflsnf")
    ),
    # 独立场景名将 gamma 对照的清单和检查点绑定到自己的训练配方。
    METRO_YAGO3_10_GAMMA24_SUITE: ("metro-yago3-10-100r-hflsnf-gamma24",),
    METRO_YAGO3_10_GAMMA24_150ROUND_SUITE: tuple(
        "metro-yago3-10-150r-{}-gamma24".format(method) for method in ("hflsnf", "hflnosnf", "flnosnf")
    ),
}
SUITE_CONFIGS = {
    BASELINE_SUITE: PACKAGE_DIR / "configs" / "rotate_hflsnf_seed42_150round",
    RESUMABLE_SUITE: PACKAGE_DIR / "configs" / "rotate_dim256_neg256_seed42_150round",
    OPEN_LOCAL_EPOCH1_SUITE: PACKAGE_DIR / "configs" / "rotate_open_local_epoch1_seed42_150round",
    OPEN_RANDOM_CLIENTS_SUITE: PACKAGE_DIR / "configs" / "rotate_open_random_clients_seed42_150round",
    METRO_WN18RR_SUITE: PACKAGE_DIR / "configs" / "rotate_metro_wn18rr_seed42_150round",
    METRO_WN18RR_METIS_SUITE: PACKAGE_DIR / "configs" / "rotate_metro_wn18rr_metis_seed42_150round",
    METRO_FB15K237_METIS_SUITE: PACKAGE_DIR / "configs" / "rotate_metro_fb15k237_metis_seed42_150round",
    METRO_YAGO3_10_SUITE: PACKAGE_DIR / "configs" / "rotate_metro_yago3_10_seed42_150round",
    METRO_YAGO3_10_METIS_SUITE: PACKAGE_DIR / "configs" / "rotate_metro_yago3_10_metis_seed42_150round",
    METRO_YAGO3_10_100ROUND_SUITE: PACKAGE_DIR / "configs" / "rotate_metro_yago3_10_seed42_100round",
    METRO_YAGO3_10_GAMMA24_SUITE: PACKAGE_DIR / "configs" / "rotate_metro_yago3_10_hflsnf_gamma24_seed42_100round",
    METRO_YAGO3_10_GAMMA24_150ROUND_SUITE: PACKAGE_DIR / "configs" / "rotate_metro_yago3_10_gamma24_seed42_150round",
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
    topology_file: Optional[str]
    topology_sha256: Optional[str]
    topology_provenance: str
    client_count: int
    edge_slots: int
    domain_extractor: str
    partition_hash: str
    schedule_hash: str
    architecture: str = "hfl"
    snf_enabled: bool = True
    random_participant_count: Optional[int] = None
    partition_file: Optional[str] = None
    partition_file_sha256: Optional[str] = None

    @property
    def method(self) -> str:
        """返回该分组与存储转发选项对应的实验方法名。"""
        if self.random_participant_count is not None:
            return "RandomK{}".format(self.random_participant_count)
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
        result = {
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
        if self.case.random_participant_count is not None:
            result.update(
                random_participant_count=self.case.random_participant_count,
                sampling_seed=self.training.seed,
            )
        if self.case.partition_file is not None:
            result.update(
                partition_strategy=self.federated_data.partition_strategy,
                partition_file_sha256=self.case.partition_file_sha256,
            )
        return result

    def binding(self) -> dict:
        """返回批次清单与续训检查点共享的配置及数据合同。"""
        config = asdict(self.case)
        # 历史 MAT 批次的清单和已提交检查点保持原有配置字段。
        if self.case.random_participant_count is None:
            config.pop("random_participant_count")
        if self.case.partition_file is None:
            config.pop("partition_file")
            config.pop("partition_file_sha256")
        return {"case": config, "training": asdict(self.training), "audit": self.audit()}


def load_case(name: str) -> CaseConfig:
    """根据唯一场景名读取对应批次的场景配置。"""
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


def random_client_topologies(client_count: int, participant_count: int, rounds: int,
                             seed: int) -> Tuple[RoundTopology, ...]:
    """每轮从共同的随机排列取固定长度前缀，生成无物理边缘的平层调度。"""
    if type(participant_count) is not int or not 1 <= participant_count <= client_count:
        raise ValueError("随机参与人数必须为客户端池内的正整数")
    rng = np.random.RandomState(seed)
    return tuple(
        RoundTopology.from_groups(
            {0: sorted(rng.permutation(client_count)[:participant_count])}, index, {},
        )
        for index in range(rounds)
    )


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
    return tuple(provider.get_round(index) for index in range(training.rounds)), metadata


def prepare_case(case: CaseConfig, training: TrainingConfig, data: FederatedKnowledgeGraphData = None) -> PreparedExperiment:
    """校验数据分区和逐轮调度的冻结指纹。"""
    if (case.partition_file is None) != (case.partition_file_sha256 is None):
        raise ValueError("冻结分区文件和文件 SHA-256 必须同时配置")
    if case.architecture == "fl" and (case.snf_enabled or case.edge_slots != 0):
        raise ValueError("平层配置必须关闭存储转发，物理边缘槽位为零")
    if case.random_participant_count is None:
        topologies, metadata = _mat_topologies(case, training)
    else:
        if (case.architecture != "fl" or case.topology_file is not None
                or case.topology_sha256 is not None
                or case.topology_provenance != "synthetic_nested_random_uniform"):
            raise ValueError("随机参与场景须使用无 MAT 的平层调度")
        topologies = random_client_topologies(
            case.client_count, case.random_participant_count, training.rounds, training.seed,
        )
        metadata = {
            "provider_type": "nested_random_uniform",
            "schedule_provenance": case.topology_provenance,
            "sampling_seed": training.seed,
            "client_pool_size": case.client_count,
            "participants_per_round": case.random_participant_count,
            "source_round_count": training.rounds,
            "physical_feasibility_validated": False,
        }
    if data is None:
        directory = PACKAGE_DIR / case.data_directory
        dataset = load_frozen_dataset(case.dataset, directory)
        if case.partition_file is None:
            data = partition_train_triples_by_semantic_domain_graph_local(
                dataset, case.client_count, training.seed, training.partition_load_tolerance,
                training.partition_search_restarts, case.domain_extractor,
            )
        else:
            data = load_frozen_metis_partition(
                PACKAGE_DIR / case.partition_file, case.partition_file_sha256,
                dataset, file_sha256(directory / "input_manifest.json"),
                case.client_count, training.seed, training.partition_load_tolerance, case.domain_extractor,
            )
    if data.dataset.dataset_name != case.dataset or data.client_count != case.client_count:
        raise ValueError("场景和客户端分区的数据集或规模不一致")
    if case.partition_file is not None and (
        data.partition_strategy != METIS_BALANCED
        or data.partition_metadata["partition_file_sha256"] != case.partition_file_sha256
    ):
        raise ValueError("场景和客户端分区的冻结文件不一致")
    schedule = audit_schedule(topologies, data.partitions)
    if data.partition_hash != case.partition_hash or schedule["schedule_hash"] != case.schedule_hash:
        raise ValueError(
            "冻结合同不匹配，场景 {}，分区 {}，调度 {}".format(
                case.name, data.partition_hash, schedule["schedule_hash"],
            )
        )
    return PreparedExperiment(case, training, data, topologies, schedule, metadata)


def prepare_cases(names: Tuple[str, ...], training: TrainingConfig):
    """逐组校验冻结调度，同一数据集的三个拓扑共享一次分区复算。"""
    partitions = {}
    for name in names:
        case = load_case(name)
        key = (
            case.dataset, case.data_directory, case.client_count, case.domain_extractor,
            case.partition_hash, case.partition_file, case.partition_file_sha256,
        )
        prepared = prepare_case(case, training, partitions.get(key))
        partitions[key] = prepared.federated_data
        yield prepared
