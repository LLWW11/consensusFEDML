# -*- coding: utf-8 -*-
"""mhcr.event.ledger：通信量、时延与失效分解的记账。"""

from __future__ import annotations

from collections import Counter, defaultdict


class Ledger(object):
    """统计逐链路字节、逐消息跳数、按阶段归因的失效计数。"""

    def __init__(self):
        self.messages = 0
        self.batches = 0
        self.bytes_total = 0
        self.hops_total = 0
        self.bytes_by_link = Counter()
        self.bytes_by_phase = Counter()
        self.messages_by_phase = Counter()
        self.bytes_by_role = Counter()
        self.failures = Counter()
        self.per_query = defaultdict(lambda: {"messages": 0, "bytes": 0, "hops": 0})

    def record_message(self, message, phase="", nbytes=None):
        size = int(nbytes if nbytes is not None else message.nbytes())
        self.messages += 1
        self.bytes_total += size
        self.hops_total += len(message.path) - 1
        self.bytes_by_phase[phase] += size
        self.messages_by_phase[phase] += 1
        self.per_query[message.batch.qid]["messages"] += 1
        self.per_query[message.batch.qid]["bytes"] += size
        self.per_query[message.batch.qid]["hops"] += max(0, len(message.path) - 1)

    def record_hop(self, src, dst, layer, nbytes):
        self.bytes_by_link[(int(src), int(dst), int(layer))] += int(nbytes)

    def record_failure(self, reason):
        self.failures[str(reason)] += 1

    def snapshot(self):
        return {
            "messages": self.messages,
            "bytes_total": self.bytes_total,
            "hops_total": self.hops_total,
            "bytes_by_phase": dict(sorted(self.bytes_by_phase.items())),
            "messages_by_phase": dict(sorted(self.messages_by_phase.items())),
            "failures": dict(sorted(self.failures.items())),
            "distinct_links_used": len(self.bytes_by_link),
        }
