"""任务无关的静态、序列和MATLAB拓扑提供器。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple


def _normalize_groups(
    group_to_clients: Mapping[int, Iterable[int]]
) -> Dict[int, Tuple[int, ...]]:
    """把边缘分组规范化为排序稳定且无重复客户端的不可变映射。"""

    normalized: Dict[int, Tuple[int, ...]] = {}
    all_clients: List[int] = []
    for raw_group_id, raw_clients in sorted(
        group_to_clients.items(), key=lambda item: int(item[0])
    ):
        group_id = int(raw_group_id)
        clients = tuple(int(value) for value in raw_clients)
        if group_id < 0:
            raise ValueError("边缘组编号不能小于0")
        if any(client_id < 0 for client_id in clients):
            raise ValueError("客户端编号不能小于0")
        if len(set(clients)) != len(clients):
            raise ValueError("边缘组{}内部存在重复客户端".format(group_id))
        if clients:
            normalized[group_id] = clients
            all_clients.extend(clients)
    if len(set(all_clients)) != len(all_clients):
        raise ValueError("同一客户端不能同时出现在多个边缘组")
    return normalized


@dataclass(frozen=True)
class RoundTopology:
    """保存一个通信轮中的边缘分组、活跃客户端和可选物理边缘编号。"""

    group_to_client_indexes: Dict[int, Tuple[int, ...]]
    active_client_indexes: Tuple[int, ...]
    edge_node_ids: Dict[int, int]
    participant_count: int
    source_round_index: int

    @classmethod
    def from_groups(
        cls,
        group_to_clients: Mapping[int, Iterable[int]],
        round_index: int,
        edge_node_ids: Optional[Mapping[int, int]] = None,
    ) -> "RoundTopology":
        """从普通分组映射构造并校验一个通信轮拓扑。"""

        normalized = _normalize_groups(group_to_clients)
        active_clients = tuple(
            sorted(
                client_id
                for client_ids in normalized.values()
                for client_id in client_ids
            )
        )
        if edge_node_ids is None:
            normalized_edge_ids = {
                group_id: group_id for group_id in normalized.keys()
            }
        else:
            normalized_edge_ids = {
                int(group_id): int(edge_id)
                for group_id, edge_id in edge_node_ids.items()
                if int(group_id) in normalized
            }
        return cls(
            group_to_client_indexes=normalized,
            active_client_indexes=active_clients,
            edge_node_ids=normalized_edge_ids,
            participant_count=len(active_clients),
            source_round_index=int(round_index),
        )

    def copy_groups(self) -> Dict[int, List[int]]:
        """返回可供运行记录序列化的边缘分组列表副本。"""

        return {
            int(group_id): list(client_ids)
            for group_id, client_ids in self.group_to_client_indexes.items()
        }


class TopologyProvider(ABC):
    """为每个通信轮提供与具体学习任务无关的客户端分组。"""

    @abstractmethod
    def get_round(self, round_index: int) -> RoundTopology:
        """返回指定通信轮的拓扑。"""

    @abstractmethod
    def describe(self) -> Dict[str, object]:
        """返回可写入结果目录的拓扑元数据。"""


class MatlabTopologyProvider(TopologyProvider):
    """把原HFLSnF的MATLAB拓扑调度包装为任务无关提供器。"""

    def __init__(
        self,
        mat_path: Path,
        architecture: str,
        snf_enabled: bool,
        edge_mode: str,
        util: float,
        client_count: int,
        schedule_policy: str = "strict",
    ):
        """加载只读MAT调度，并配置越过源轮数时严格报错或循环复用。"""

        # 使用工程内置解析器，避免运行时依赖外部 HFLSnF_dynEdge 工程。
        from .matlab_topology_schedule import MatlabTopologySchedule

        normalized_policy = str(schedule_policy).strip().lower()
        if normalized_policy not in {"strict", "cycle"}:
            raise ValueError(
                "MAT拓扑调度策略必须是strict或cycle"
            )
        self._schedule_policy = normalized_policy
        self._schedule = MatlabTopologySchedule(
            mat_path=str(Path(mat_path).expanduser().absolute()),
            architecture=str(architecture),
            snf_enabled=bool(snf_enabled),
            edge_mode=str(edge_mode),
            util=float(util),
            client_num_in_total=int(client_count),
            candidate_client_count=int(client_count),
        )

    @property
    def round_count(self) -> int:
        """返回MAT文件中可用的拓扑轮数。"""

        return int(self._schedule.round_count)

    def get_round(self, round_index: int) -> RoundTopology:
        """按严格或循环策略读取MAT源行，并保留真实源轮次编号。"""

        requested_round_index = int(round_index)
        if requested_round_index < 0:
            raise ValueError("round_index不能小于0")
        source_round_index = requested_round_index
        if self._schedule_policy == "cycle":
            source_round_index %= self.round_count
        original = self._schedule.get_round(source_round_index)
        return RoundTopology.from_groups(
            original.copy_groups(),
            source_round_index,
            edge_node_ids=original.edge_node_ids,
        )

    def describe(self) -> Dict[str, object]:
        """返回旧MAT调度已经校验过的完整元数据。"""

        metadata = dict(self._schedule.to_metadata())
        metadata["provider_type"] = "matlab_adapter"
        metadata["slot_mapping"] = "identity"
        metadata["topology_schedule_policy"] = (
            self._schedule_policy
        )
        metadata["source_round_count"] = self.round_count
        return metadata
