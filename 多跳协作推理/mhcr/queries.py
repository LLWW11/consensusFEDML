# -*- coding: utf-8 -*-
"""mhcr.queries：形态二的见证枚举、查询表构建与调度可答性标注。

答案定义 W_q^* = {(r1,B,r2) | (A,r1,B) in T, (B,r2,X) in T, B not in {A,X}}。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

Witness = Tuple[int, int, int]


def enumerate_witnesses(graph, anchor, target):
    """枚举全部两跳见证 (r1,B,r2)，A!=X 且 B 与两端互异。"""
    anchor = int(anchor)
    target = int(target)
    if anchor == target:
        return []
    right = graph.in_source_relations(target)
    if not right:
        return []
    found = []
    for relation_left, middle in graph.out_neighbours(anchor):
        if middle == anchor or middle == target:
            continue
        relations_right = right.get(middle)
        if not relations_right:
            continue
        for relation_right in relations_right:
            found.append((int(relation_left), int(middle), int(relation_right)))
    return found


def annotate(graph, qid, anchor, target, test_triple):
    """给一条查询打上见证、持有者、边缘组与依赖分层标签。"""
    anchor = int(anchor)
    target = int(target)
    raw = enumerate_witnesses(graph, anchor, target)
    witnesses = []
    holder_clients = set()
    min_clients = 2
    min_groups = 2
    for (relation_left, middle, relation_right) in raw:
        owner_left = graph.owner((anchor, relation_left, middle))
        owner_right = graph.owner((middle, relation_right, target))
        group_left = graph.group_of(owner_left) if owner_left is not None else -1
        group_right = graph.group_of(owner_right) if owner_right is not None else -1
        if owner_left is not None:
            holder_clients.add(int(owner_left))
        if owner_right is not None:
            holder_clients.add(int(owner_right))
        if owner_left is not None and owner_left == owner_right:
            min_clients = 1
        if group_left >= 0 and group_left == group_right:
            min_groups = 1
        witnesses.append({
            "r1": relation_left, "B": middle, "r2": relation_right,
            "cL": owner_left, "cR": owner_right,
            "gL": group_left, "gR": group_right,
        })
    if not witnesses:
        min_clients = 0
        min_groups = 0
    if min_clients != 1:
        min_clients = 2 if witnesses else 0
    return {
        "qid": str(qid),
        "A": anchor,
        "X": target,
        "test_triple": [int(x) for x in test_triple],
        "witness_count": len(witnesses),
        "witnesses": witnesses,
        "holder_clients": sorted(holder_clients),
        "min_clients": min_clients,
        "min_groups": min_groups,
        "deg_out_A": graph.out_degree(anchor),
        "deg_in_X": graph.in_degree(target),
    }


def build_queries(graph, test_triples, limit=None, progress=None):
    """按端点对 (A,X) 去重构建查询表；见证本身是该查询的答案集。"""
    seen = set()
    queries = []
    scanned = 0
    for triple in test_triples:
        head, _, tail = (int(triple[0]), int(triple[1]), int(triple[2]))
        scanned += 1
        if head == tail:
            continue
        key = (head, tail)
        if key in seen:
            continue
        seen.add(key)
        record = annotate(graph, "Q%06d" % (len(queries) + 1), head, tail, triple)
        queries.append(record)
        if limit and len(queries) >= int(limit):
            break
        if progress and len(queries) % 2000 == 0:
            progress(len(queries), scanned)
    return queries


def write_queries(path, queries):
    with open(str(path), "w", encoding="utf-8") as handle:
        for record in queries:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def load_queries(path):
    records = []
    with open(str(path), "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def witness_key(witness):
    return (int(witness["r1"]), int(witness["B"]), int(witness["r2"]))
