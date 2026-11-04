"""TransE 两张表的实验用二进制通信格式。"""

from __future__ import annotations

from dataclasses import dataclass
from struct import Struct

import numpy as np
import torch


ENTITY = "entity_embeddings.weight"
RELATION = "relation_embeddings.weight"
TABLES = (ENTITY, RELATION)
REQUEST, DOWNLOAD, CLIENT_UPDATE, EDGE_UPDATE = range(4)
HEADER = Struct("<4sBBIIIId")
LENGTH = Struct("<I")


@dataclass(frozen=True)
class Address:
    """绑定消息类型、轮次与链路两端的编号。"""

    kind: int
    round_index: int
    sender: int
    receiver: int


class RowWire:
    """按共享模型形状编解码 float32 向量和 uint32 全局行号。"""

    def __init__(self, state):
        """固定表顺序和形状，拒绝实验格式未覆盖的参数类型。"""
        if set(state) != set(TABLES) or any(
            value.ndim != 2 or value.dtype != torch.float32 for value in state.values()
        ):
            raise ValueError("通信格式仅支持 float32 TransE 实体表与关系表")
        self.shapes = {name: tuple(state[name].shape) for name in TABLES}

    def download_size(self, rows):
        """返回按需请求与响应的合计长度，整表按推送响应计算。"""
        base = HEADER.size + len(TABLES) * LENGTH.size
        if rows is None:
            return base + sum(count * width * 4 for count, width in self.shapes.values())
        return 2 * base + sum(
            len(rows[name]) * (8 + 4 * self.shapes[name][1]) for name in TABLES
        )

    def encode(self, address, rows=None, columns=(), contributors=(), weight=0.0):
        """将请求、模型行或聚合统计编码为长度可测的字节串。"""
        parts = [HEADER.pack(
            b"KGE1", address.kind, int(rows is None), address.round_index,
            address.sender, address.receiver, len(contributors), weight,
        )]
        parts.append(np.asarray(contributors, dtype="<u4").tobytes())
        for name in TABLES:
            indices = None if rows is None else rows[name]
            count = self.shapes[name][0] if indices is None else len(indices)
            parts.append(LENGTH.pack(count))
            if indices is not None:
                parts.append(indices.numpy().astype("<u4", copy=False).tobytes())
            for column in columns:
                values = column[name].detach().cpu()
                if indices is not None:
                    values = values.index_select(0, indices)
                parts.append(values.numpy().astype("<f4", copy=False).tobytes())
        return b"".join(parts)

    def decode(self, payload, address):
        """校验消息来源、长度及行语义，并将缺省行还原为零。"""
        view = memoryview(payload)
        offset = 0

        def take(size):
            """从当前位置读取固定长度字段，拒绝截断的消息。"""
            nonlocal offset
            if offset + size > len(view):
                raise ValueError("通信包长度不足")
            field = view[offset:offset + size]
            offset += size
            return field

        def array(dtype, count):
            """将定长字段转为可写的 NumPy 数组。"""
            return np.frombuffer(take(count * 4), dtype=dtype).copy()

        magic, kind, dense, round_index, sender, receiver, n_ids, weight = (
            HEADER.unpack(take(HEADER.size))
        )
        if (magic != b"KGE1" or dense not in (0, 1)
                or Address(kind, round_index, sender, receiver) != address):
            raise ValueError("通信包类型、轮次或发送接收方不匹配")
        contributors = tuple(int(value) for value in array("<u4", n_ids))
        if (bool(contributors) != (kind == EDGE_UPDATE)
                or len(set(contributors)) != len(contributors)):
            raise ValueError("边缘贡献者列表缺失、重复或类型错误")
        if (not np.isfinite(weight) or weight < 0
                or (kind != CLIENT_UPDATE and weight != 0)):
            raise ValueError("客户端聚合权重非法")
        rows = None if dense else {}
        column_count = (0, 1, 2, 3)[kind]
        columns = tuple({} for _ in range(column_count))
        for name in TABLES:
            size, width = self.shapes[name]
            count, = LENGTH.unpack(take(LENGTH.size))
            if count > size or (dense and count != size):
                raise ValueError("通信包行数不匹配")
            indices = None
            if rows is not None:
                ids = array("<u4", count)
                if count and (ids[-1] >= size or np.any(ids[1:] <= ids[:-1])):
                    raise ValueError("通信包行号越界、重复或无序")
                indices = torch.from_numpy(ids.astype(np.int64))
                rows[name] = indices
            for index, column in enumerate(columns):
                shape = (width,) if index == 0 else ()
                values = torch.from_numpy(array("<f4", count * (width if shape else 1)))
                values = values.reshape((count,) + shape)
                if index and (not bool(torch.isfinite(values).all())
                              or bool((values < 0).any())
                              or (not dense and bool((values == 0).any()))
                              or bool((values != values.floor()).any())):
                    raise ValueError("通信包行计数非法")
                if dense:
                    column[name] = values
                else:
                    column[name] = values.new_zeros((size,) + shape)
                    column[name].index_copy_(0, indices, values)
        if offset != len(view):
            raise ValueError("通信包含有多余字节")
        return rows, columns, contributors, weight
