
# -*- coding: utf-8 -*-
"""复刻 solve_fixed_relay_mcmf.m:226-239 的 access_cut_bound，与示意图同一拓扑。"""
import itertools, random
from collections import deque

# ---------- Dinic 最大流 ----------
class Dinic:
    def __init__(self, n):
        self.n = n; self.g = [[] for _ in range(n)]
    def add(self, u, v, c):
        self.g[u].append([v, c, len(self.g[v])])
        self.g[v].append([u, 0, len(self.g[u]) - 1])
    def bfs(self, s, t):
        self.lv = [-1] * self.n; self.lv[s] = 0; q = deque([s])
        while q:
            u = q.popleft()
            for v, c, _ in self.g[u]:
                if c > 0 and self.lv[v] < 0:
                    self.lv[v] = self.lv[u] + 1; q.append(v)
        return self.lv[t] >= 0
    def dfs(self, u, t, f):
        if u == t: return f
        while self.it[u] < len(self.g[u]):
            e = self.g[u][self.it[u]]; v, c, r = e
            if c > 0 and self.lv[v] == self.lv[u] + 1:
                d = self.dfs(v, t, min(f, c))
                if d > 0:
                    e[1] -= d; self.g[v][r][1] += d; return d
            self.it[u] += 1
        return 0
    def maxflow(self, s, t):
        flow = 0
        while self.bfs(s, t):
            self.it = [0] * self.n
            while True:
                f = self.dfs(s, t, 10**9)
                if f == 0: break
                flow += f
        return flow

def real_maxflow(nodes, arcs, clients, outlet, caps):
    """超源 -> 每个客户端 1 股 -> 网络 -> outlet -> 超汇"""
    idx = {v: i for i, v in enumerate(nodes)}
    S, T = len(nodes), len(nodes) + 1
    d = Dinic(len(nodes) + 2)
    for c in clients:
        d.add(S, idx[c], 1)          # 每个客户端恰好 1 股
    for (u, v) in arcs:
        d.add(idx[u], idx[v], caps[(u, v)])
    d.add(idx[outlet], T, len(clients))   # 出口 -> 超汇
    return d.maxflow(S, T)

def access_cut_bound(nodes, arcs, clients, hops, caps):
    """逐字复刻 access_cut_bound。arcs 为有向 (u,v)，caps 为对应剩余容量。"""
    reachable = sum(1 for c in clients if hops.get(c) is not None)
    bound = reachable
    finite = [h for h in hops.values() if h is not None]
    for radius in range(0, max(finite) + 1):
        sinkSide = {v for v in nodes if hops.get(v) is not None and hops[v] <= radius}
        crossing = [(u, v) for (u, v) in arcs if (u not in sinkSide) and (v in sinkSide)]
        cutCapacity = sum(1 for c in clients if c in sinkSide) + sum(caps[(u, v)] for (u, v) in crossing)
        bound = min(bound, cutCapacity)
    return bound

def hops_to(nodes, arcs, outlet):
    """残量图的反向图上从 outlet 出发的单源最短路（= 各点到 outlet 的最少跳数）"""
    adj = {v: [] for v in nodes}
    for (u, v) in arcs:
        adj[v].append(u)              # 反向
    dist = {outlet: 0}; q = deque([outlet])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if w not in dist:
                dist[w] = dist[u] + 1; q.append(w)
    return dist

def report(title, nodes, arcs, clients, outlet, caps):
    print("=" * 74)
    print(title)
    print("=" * 74)
    hops = hops_to(nodes, arcs, outlet)
    hs = {v: hops.get(v) for v in nodes}
    print("  到出口 %s 的跳数: %s" % (outlet, {v: hs[v] for v in sorted(nodes) if v != outlet}))
    print("  %-8s %-10s %-10s %-12s %-8s" % ("radius", "汇侧节点", "跨割弧", "汇侧客户端", "割容量"))
    finite = [h for h in hs.values() if h is not None]
    for radius in range(0, max(finite) + 1):
        sinkSide = {v for v in nodes if hs[v] is not None and hs[v] <= radius}
        crossing = [(u, v) for (u, v) in arcs if (u not in sinkSide) and (v in sinkSide)]
        ncl = sum(1 for c in clients if c in sinkSide)
        cap = sum(caps[(u, v)] for (u, v) in crossing)
        print("  %-8d %-10d %-10d %-12d %d" % (radius, len(sinkSide), len(crossing), ncl, ncl + cap))
    b = access_cut_bound(nodes, arcs, clients, hs, caps)
    mf = real_maxflow(nodes, arcs, clients, outlet, caps)
    verdict = "紧（相等）" if b == mf else ("上界成立但偏松" if b > mf else "!!! 上界被违反 !!!")
    print("  => access_cut_bound = %d ; 真实最大流 = %d ; 判定: %s" % (b, mf, verdict))
    print()
    return b, mf

# ===== 与示意图完全一致的拓扑 =====
#  A --.              B 直达 O，A 与 C 都必须经过 M->O
#  C --'--> M --> O
nodes = ["A", "B", "C", "M", "O"]
arcs  = [("A", "M"), ("B", "O"), ("C", "M"), ("M", "O")]
clients = ["A", "B", "C"]
outlet = "O"

report("情形 1：全部容量 = 1（与示意图完全相同）",
       nodes, arcs, clients, outlet,
       {a: 1 for a in arcs})

report("情形 2：全部容量 = 5（容量放大，检验上界不失效）",
       nodes, arcs, clients, outlet,
       {a: 5 for a in arcs})

report("情形 3：只有 M->O 是瓶颈，容量 2",
       nodes, arcs, clients, outlet,
       {("A","M"): 5, ("B","O"): 5, ("C","M"): 5, ("M","O"): 2})