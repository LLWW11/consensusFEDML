# -*- coding: utf-8 -*-
"""mhcr.event.node：节点角色与本地索引。

角色：
  cloud   —— 持有查询表与目录（D_out(A) / D_in(X) 的实体级索引），不持有训练边；
  edge    —— 持有目录、查询状态与汇合点，聚合两侧证据；
  client  —— 只持有本地训练边，执行一跳检索（形态二里即“一跳推理”）。
"""

from __future__ import annotations


class NodeRole(object):
    CLOUD = "cloud"
    EDGE = "edge"
    CLIENT = "client"


class ClientStore(object):
    """单个客户端的一跳检索能力：本地出边与入边索引。"""

    __slots__ = ("client_id", "out_edges", "in_edges", "edge_count")

    def __init__(self, client_id, edges):
        self.client_id = int(client_id)
        self.out_edges = {}
        self.in_edges = {}
        count = 0
        for (head, relation, tail) in edges:
            head = int(head); relation = int(relation); tail = int(tail)
            self.out_edges.setdefault(head, []).append((relation, tail))
            self.in_edges.setdefault(tail, []).append((relation, head))
            count += 1
        self.edge_count = count

    def probe_out(self, entity):
        """左侧一跳：返回 [(r1,B)]。"""
        return self.out_edges.get(int(entity), ())

    def probe_in(self, entity):
        """右侧一跳：返回 [(r2,B)]（保留原始三元组方向 B -r2-> X）。"""
        return self.in_edges.get(int(entity), ())

    def summary(self):
        return {"client": self.client_id, "edges": self.edge_count,
                "out_heads": len(self.out_edges), "in_tails": len(self.in_edges)}


class EdgeStore(object):
    """边缘节点：持有目录 + 汇合点。"""

    __slots__ = ("edge_id", "directory_out", "directory_in", "clients")

    def __init__(self, edge_id, clients=()):
        self.edge_id = int(edge_id)
        self.clients = sorted(int(c) for c in clients)
        self.directory_out = {}
        self.directory_in = {}

    def build_directory(self, graph):
        """实体级目录：该边缘组内哪些客户端能回答 A 的出边 / X 的入边。"""
        out_index = {}
        in_index = {}
        for client in self.clients:
            for (head, relation, tail) in graph.client_edges.get(int(client), ()):
                out_index.setdefault(int(head), set()).add(int(client))
                in_index.setdefault(int(tail), set()).add(int(client))
        self.directory_out = {key: sorted(value) for key, value in out_index.items()}
        self.directory_in = {key: sorted(value) for key, value in in_index.items()}

    def locate_out(self, entity):
        return self.directory_out.get(int(entity), [])

    def locate_in(self, entity):
        return self.directory_in.get(int(entity), [])

    def summary(self):
        return {"edge": self.edge_id, "clients": self.clients,
                "dir_out": len(self.directory_out), "dir_in": len(self.directory_in)}
