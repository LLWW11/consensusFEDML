# -*- coding: utf-8 -*-
"""mhcr.splits：按跨组依赖与见证冗余做分层，供实验配额抽样。"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Dict, List, Sequence


def dependency_bucket(query):
    if int(query["witness_count"]) <= 0:
        return "empty"
    if int(query["min_clients"]) <= 1:
        return "single_client"
    if int(query["min_groups"]) <= 1:
        return "single_group"
    return "cross_group"


def redundancy_bucket(query):
    count = int(query["witness_count"])
    if count <= 0:
        return "empty"
    if count == 1:
        return "unique"
    if count <= 3:
        return "few"
    return "many"


def stratum(query):
    return dependency_bucket(query) + "|" + redundancy_bucket(query)


def summarize(queries):
    dependency = Counter()
    redundancy = Counter()
    joint = Counter()
    witness_total = 0
    for query in queries:
        dependency[dependency_bucket(query)] += 1
        redundancy[redundancy_bucket(query)] += 1
        joint[stratum(query)] += 1
        witness_total += int(query["witness_count"])
    return {
        "queries": len(queries),
        "witness_total": witness_total,
        "witness_mean": (float(witness_total) / len(queries)) if queries else 0.0,
        "dependency": dict(sorted(dependency.items())),
        "redundancy": dict(sorted(redundancy.items())),
        "joint": dict(sorted(joint.items())),
    }


def balanced_sample(queries, quotas, seed=42, key=stratum):
    """按分层配额无放回抽样；某层不足时取全部，返回抽样结果与缺口。"""
    pools = defaultdict(list)
    for query in queries:
        pools[key(query)].append(query)
    rng = random.Random(int(seed))
    chosen = []
    shortfall = {}
    for name in sorted(pools):
        pool = list(pools[name])
        rng.shuffle(pool)
        want = int(quotas.get(name, quotas.get("*", 0)))
        take = min(want, len(pool))
        if take < want:
            shortfall[name] = want - take
        chosen.extend(pool[:take])
    chosen.sort(key=lambda item: str(item["qid"]))
    return chosen, {"shortfall": shortfall, "pool_sizes": {k: len(v) for k, v in sorted(pools.items())}}
