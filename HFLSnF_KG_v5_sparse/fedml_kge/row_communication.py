"""在 V5 单进程中按 WA、MA、GA 边界传递真实编码的模型包。"""

from __future__ import annotations

import time

import torch

from ..core.row_wire import (
    CLIENT_UPDATE, DOWNLOAD, EDGE_UPDATE, REQUEST, TABLES, Address, RowWire,
)
from ..core.types import ClientUpdate, RowCountWeightedAggregateStats


class RoundCommunication:
    """保存单轮模型版本及各段链路的通信计数。"""

    def __init__(self, mode, round_index, state):
        """绑定当前轮快照，初始化上下行与请求的独立计数。"""
        self.mode = mode
        self.round_index = round_index
        self.state = state
        self.wire = RowWire(state)
        self.metrics = {"round": round_index + 1, "prescan_seconds": 0.0}
        for link in ("wa_ma", "ma_ga"):
            for field in (
                "upload_bytes", "download_bytes", "request_bytes", "download_count",
                "requested_rows", "possible_rows", "downloaded_rows", "fallback_count",
            ):
                self.metrics[f"{link}_{field}"] = 0

    def _exchange(self, link, field, address, **fields):
        """在模拟链路中编码后再解码，并累计实际字节。"""
        payload = self.wire.encode(address, **fields)
        result = self.wire.decode(payload, address)
        self.metrics[f"{link}_{field}_bytes"] += len(payload)
        return result

    def _request(self, link, source, target, wanted):
        """选择稀疏或整表模式，并解码接收方发出的行请求。"""
        possible = sum(shape[0] for shape in self.wire.shapes.values())
        count = possible if wanted is None else sum(len(ids) for ids in wanted.values())
        self.metrics[f"{link}_possible_rows"] += possible
        self.metrics[f"{link}_requested_rows"] += count
        selected = wanted
        if self.mode == "sparse_both":
            if (wanted is None or
                    self.wire.download_size(wanted) >= self.wire.download_size(None)):
                selected = None
                self.metrics[f"{link}_fallback_count"] += 1
            selected, _, _, _ = self._exchange(
                link, "request", Address(REQUEST, self.round_index, target, source),
                rows=selected,
            )
        self.metrics[f"{link}_download_count"] += 1
        self.metrics[f"{link}_downloaded_rows"] += possible if selected is None else count
        return selected

    def _download(self, link, source, target, state, rows):
        """传输并返回本轮实体表和关系表。"""
        received, (downloaded,), _, _ = self._exchange(
            link, "download", Address(DOWNLOAD, self.round_index, source, target),
            rows=rows, columns=(state,),
        )
        if (received is None) != (rows is None) or (
            rows is not None and any(not torch.equal(rows[name], received[name]) for name in TABLES)
        ):
            raise ValueError("下发响应的行与请求不一致")
        return downloaded

    def prepare_downloads(self, groups, clients):
        """先收 WA 请求，再按组并集为 MA 准备轮初快照。"""
        edge_states = {}
        routes = {}
        for group_id, client_ids in groups.items():
            requests = []
            for client_id in client_ids:
                wanted = None
                if self.mode == "sparse_both":
                    started = time.perf_counter()
                    wanted = clients[client_id].required_download_rows(self.round_index)
                    self.metrics["prescan_seconds"] += time.perf_counter() - started
                selected = self._request("wa_ma", group_id, client_id, wanted)
                requests.append(selected)
                routes[client_id] = (group_id, selected)
            # MA 只使用收到的请求。任一 WA 请求整表时，MA 也需要整表。
            union = None
            if self.mode == "sparse_both" and all(rows is not None for rows in requests):
                union = {
                    name: torch.cat([rows[name] for rows in requests]).unique()
                    for name in TABLES
                }
            edge_rows = self._request("ma_ga", 0, group_id, union)
            edge_states[group_id] = self._download(
                "ma_ga", 0, group_id, self.state, edge_rows
            )
        return edge_states, routes

    def download_client(self, client_id, edge_states, routes):
        """从所属 MA 获取 WA 所需参数及可用行。"""
        group_id, rows = routes[client_id]
        return self._download("wa_ma", group_id, client_id, edge_states[group_id], rows), rows

    def upload_client(self, update, group_id):
        """传递 WA 更新，并重建现有聚合入口使用的稠密对象。"""
        rows = None
        if self.mode != "dense":
            rows = {name: (update.row_counts[name] > 0).nonzero().flatten() for name in TABLES}
        _, (state, counts), _, weight = self._exchange(
            "wa_ma", "upload", Address(CLIENT_UPDATE, self.round_index, update.client_id, group_id),
            rows=rows, columns=(update.state_dict, update.row_counts), weight=update.weight,
        )
        return ClientUpdate(
            client_id=update.client_id, weight=weight, state_dict=state,
            parameter_masks={name: values > 0 for name, values in counts.items()},
            row_counts=counts, local_metrics=update.local_metrics,
        )

    def upload_edge(self, group_id, statistics):
        """发送 MA 的加权分子、分母和贡献者统计，供 GA 直接合并。"""
        rows = None
        if self.mode != "dense":
            rows = {
                name: (statistics.row_denominators[name] > 0).nonzero().flatten()
                for name in TABLES
            }
        _, (sums, counts, row_contributors), contributors, _ = self._exchange(
            "ma_ga", "upload", Address(EDGE_UPDATE, self.round_index, group_id, 0),
            rows=rows, columns=(statistics.row_sums, statistics.row_denominators,
                                statistics.row_contributor_counts),
            contributors=statistics.contributor_ids,
        )
        return RowCountWeightedAggregateStats(sums, counts, row_contributors, {}, contributors)

    def report(self):
        """派生需求覆盖率、实际下发覆盖率及整表回退比例。"""
        record = dict(self.metrics, mode=self.mode)
        for link in ("wa_ma", "ma_ga"):
            possible = record[f"{link}_possible_rows"]
            downloads = record[f"{link}_download_count"]
            if possible:
                record[f"{link}_requested_coverage"] = record[f"{link}_requested_rows"] / possible
                record[f"{link}_downloaded_coverage"] = record[f"{link}_downloaded_rows"] / possible
            if downloads:
                record[f"{link}_fallback_rate"] = record[f"{link}_fallback_count"] / downloads
        return record
