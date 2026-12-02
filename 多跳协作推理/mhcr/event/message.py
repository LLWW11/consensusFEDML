# -*- coding: utf-8 -*-
"""mhcr.event.message：批次与消息。

批次是协议层的最小传输单位：一条消息 = 一个批次，携带同方向、同查询域的一组证据条目。
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple


class Batch(object):
    """一条逻辑消息：一个方向的证据集合。"""

    __slots__ = ("qid", "direction", "origin", "items", "bytes", "created_at",
                 "meta", "label")

    def __init__(self, qid, direction, origin, items, created_at=0, meta=None, label=""):
        self.qid = str(qid)
        self.direction = str(direction)
        self.origin = int(origin)
        self.items = list(items)
        self.created_at = int(created_at)
        self.meta = dict(meta or {})
        self.label = str(label)

    def size_bytes(self, overhead=24, item_bytes=8):
        return int(overhead) + int(item_bytes) * len(self.items)

    def __len__(self):
        return len(self.items)


class Message(object):
    """一个批次在链路上的一次投递尝试。"""

    __slots__ = ("batch", "src", "dst", "path", "layer", "dispatch_time",
                 "arrival_time", "hops", "trace")

    def __init__(self, batch, src, dst, path, layer, dispatch_time):
        self.batch = batch
        self.src = int(src)
        self.dst = int(dst)
        self.path = list(path)
        self.layer = layer
        self.dispatch_time = int(dispatch_time)
        self.arrival_time = None
        self.hops = 0
        self.trace = []

    def nbytes(self, **kwargs):
        return self.batch.size_bytes(**kwargs)

    def __repr__(self):
        return "Message(%s %s->%s layer=%s at=%s)" % (
            self.batch.qid, self.batch.direction, self.dst, self.layer, self.dispatch_time)
