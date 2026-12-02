# -*- coding: utf-8 -*-
"""mhcr.graph：固定图快照、客户端分片持有关系与边缘组映射。

只做只读装载与索引构建，不训练模型，不写回 V5 目录。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

Triple = Tuple[int, int, int]

DEFAULT_SCHEDULE = (
    "HFLSnF_KG_v5/results/graph_semantic/"
    "hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887/"
    "dynamic_topology_schedule.jsonl"
)


class GraphSnapshot(object):
    """G=(E,R,T) 的只读索引，附带每条训练边唯一的持有客户端。"""

    def __init__(self, version, num_entities, num_relations, train_triples,
                 test_triples, edge_owner, client_count):
        self.version = str(version)
        self.num_entities = int(num_entities)
        self.num_relations = int(num_relations)
        self.train_triples = [tuple(int(x) for x in t) for t in train_triples]
        self.test_triples = [tuple(int(x) for x in t) for t in test_triples]
        self.edge_owner = {tuple(int(x) for x in k): int(v) for k, v in edge_owner.items()}
        self.client_count = int(client_count)
        self.partition_hash = ""

        out_edges = defaultdict(list)
        in_pairs = defaultdict(lambda: defaultdict(list))
        entity_clients = defaultdict(set)
        client_edges = defaultdict(list)
        for (head, relation, tail) in self.train_triples:
            out_edges[head].append((relation, tail))
            in_pairs[tail][head].append(relation)
            owner = self.edge_owner.get((head, relation, tail))
            if owner is not None:
                entity_clients[head].add(owner)
                entity_clients[tail].add(owner)
                client_edges[owner].append((head, relation, tail))
        self.out_edges = dict(out_edges)
        self.in_pairs = {t: dict(d) for t, d in in_pairs.items()}
        self.entity_clients = {e: frozenset(v) for e, v in entity_clients.items()}
        self.client_edges = dict(client_edges)

        self.client_to_group = {}
        self.group_to_clients = {}
        self.group_source = ""
        self.round_groups = []

    # ---- 基础访问 ----
    def out_neighbours(self, entity):
        return self.out_edges.get(int(entity), ())

    def in_source_relations(self, entity):
        return self.in_pairs.get(int(entity), {})

    def owner(self, triple):
        return self.edge_owner.get(tuple(int(x) for x in triple))

    def clients_of(self, entity):
        return self.entity_clients.get(int(entity), frozenset())

    def out_degree(self, entity):
        return len(self.out_edges.get(int(entity), ()))

    def in_degree(self, entity):
        return sum(len(v) for v in self.in_pairs.get(int(entity), {}).values())

    # ---- 边缘组 ----
    def set_group_map(self, client_to_group, group_to_clients=None, source=""):
        self.client_to_group = {int(c): int(g) for c, g in client_to_group.items() if int(g) >= 0}
        if group_to_clients is None:
            gathered = defaultdict(list)
            for client, group in self.client_to_group.items():
                gathered[group].append(client)
            group_to_clients = {g: sorted(v) for g, v in gathered.items()}
        self.group_to_clients = {int(g): sorted(int(c) for c in cs)
                                 for g, cs in group_to_clients.items()}
        self.group_source = str(source)

    def group_of(self, client):
        return self.client_to_group.get(int(client), -1)

    def groups(self):
        return sorted(self.group_to_clients.keys())

    def summary(self):
        return {
            "version": self.version,
            "partition_hash": self.partition_hash,
            "num_entities": self.num_entities,
            "num_relations": self.num_relations,
            "train_triples": len(self.train_triples),
            "test_triples": len(self.test_triples),
            "clients": self.client_count,
            "entities_with_clients": len(self.entity_clients),
            "group_source": self.group_source,
            "groups": {str(g): len(cs) for g, cs in sorted(self.group_to_clients.items())},
            "group_members": {str(g): cs for g, cs in sorted(self.group_to_clients.items())},
        }


def load_v5_snapshot(root, dataset_dir=None, seed=42, client_count=37, version=None):
    """复现 V5 图语义分片（seed/client_count 固定），建立固定图快照。"""
    import sys
    from pathlib import Path

    root = Path(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from HFLSnF_KG_v5.tasks.kge.data import load_fb15k237
    from HFLSnF_KG_v5.tasks.kge.graph_semantic_partition import (
        partition_train_triples_by_semantic_domain_graph_local,
    )

    if dataset_dir is None:
        dataset_dir = root / "HFLSnF_KG_v5" / "data" / "FB15k-237"
    dataset = load_fb15k237(Path(dataset_dir))
    federated = partition_train_triples_by_semantic_domain_graph_local(
        dataset, client_count=int(client_count), seed=int(seed)
    )
    edge_owner = {}
    for client_index, part in enumerate(federated.partitions):
        for (head, relation, tail) in part.train_triples.tolist():
            edge_owner[(int(head), int(relation), int(tail))] = int(client_index)
    snapshot = GraphSnapshot(
        version or ("fb15k-237|v5-semantic|seed%d|clients%d" % (int(seed), int(client_count))),
        dataset.num_entities, dataset.num_relations,
        dataset.train_triples.tolist(), dataset.test_triples.tolist(),
        edge_owner, client_count,
    )
    snapshot.partition_hash = str(getattr(federated, "partition_hash", "") or "")
    return snapshot, dataset, federated


def save_client_edges(path, graph):
    """缓存客户端本地边，避免每次实验都重跑语义分区（约 23s/次）。"""
    payload = {
        "version": graph.version,
        "partition_hash": graph.partition_hash,
        "num_entities": graph.num_entities,
        "num_relations": graph.num_relations,
        "client_count": graph.client_count,
        "clients": {str(c): [list(t) for t in edges]
                    for c, edges in sorted(graph.client_edges.items())},
    }
    with open(str(path), "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def load_cached_graph(path):
    """从缓存重建 GraphSnapshot，不重跑分区。"""
    with open(str(path), "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    train = []
    edge_owner = {}
    for client_key, edges in payload["clients"].items():
        client = int(client_key)
        for triple in edges:
            key = (int(triple[0]), int(triple[1]), int(triple[2]))
            train.append(key)
            edge_owner[key] = client
    snapshot = GraphSnapshot(payload["version"], payload["num_entities"],
                             payload["num_relations"], train, [], edge_owner,
                             payload["client_count"])
    snapshot.partition_hash = str(payload.get("partition_hash", ""))
    return snapshot


def load_round_groups(schedule_path):
    """逐轮读取 (group -> clients)，返回 [{round, groups, edge_node_ids}]。"""
    rounds = []
    with open(str(schedule_path), "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            raw = record.get("group_contributing_client_indexes")
            groups = {}
            if isinstance(raw, dict):
                for key, value in raw.items():
                    groups[int(key)] = sorted(int(c) for c in (value or []))
            elif isinstance(raw, list):
                if raw and isinstance(raw[0], list):
                    for index, value in enumerate(raw):
                        groups[index] = sorted(int(c) for c in (value or []))
                else:
                    for client_index, group_id in enumerate(raw):
                        groups.setdefault(int(group_id), []).append(int(client_index))
                    groups = {g: sorted(cs) for g, cs in groups.items()}
            rounds.append({
                "round": int(record.get("round", len(rounds))),
                "groups": groups,
                "edge_node_ids": record.get("edge_node_ids"),
            })
    return rounds


def home_group_map(rounds):
    """按全部轮次多数票确定每个客户端的常驻边缘组。"""
    votes = defaultdict(Counter)
    for item in rounds:
        for group_id, clients in item["groups"].items():
            for client in clients:
                votes[int(client)][int(group_id)] += 1
    home = {}
    for client, counter in votes.items():
        home[int(client)] = int(counter.most_common(1)[0][0])
    return home
