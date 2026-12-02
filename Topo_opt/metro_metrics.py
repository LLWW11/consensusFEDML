#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parse the 38x38 'Metro' adjacency matrix out of gen_random_tsmlg_v3.m and
report exact graph metrics. Uses only the Python standard library (networkx is
used automatically if it happens to be installed).

Run:  python metro_metrics.py [path-to-.m] [monte-carlo-samples]
"""
from __future__ import annotations

import math
import os
import random
import re
import sys
from collections import deque
from itertools import combinations

DEFAULT_M = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "gen_random_tsmlg_v3.m")
N_DEFAULT = 38
M_ER_DEFAULT = 59   # set to None to use the parsed edge count instead


# ---------------------------------------------------------------- parsing ---
def parse_metro_matrix(text: str):
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if "strcmp(TopoOption,'Metro')" in ln or 'strcmp(TopoOption,"Metro")' in ln:
            start = i
            break
    if start is None:
        raise SystemExit("could not find the 'Metro' branch")
    open_idx = None
    for j in range(start, len(lines)):
        if "[" in lines[j]:
            open_idx = j
            break
    if open_idx is None:
        raise SystemExit("could not find the matrix opening '['")
    rows, width = [], None
    for k in range(open_idx, len(lines)):
        seg = lines[k].split("]", 1)[0]
        nums = [int(t) for t in re.findall(r"\d+", seg)]
        if nums:
            if width is None:
                width = len(nums)
            rows.append(nums)
        if "]" in lines[k]:
            break
    if not rows:
        raise SystemExit("no numeric rows parsed")
    n = len(rows)
    bad = [i for i, r in enumerate(rows) if len(r) != n]
    if bad:
        raise SystemExit("ragged rows %s (first row width %s)" % (bad, width))
    return n, rows


# ---------------------------------------------------------------- metrics ---
def undirected_edges(A, n):
    return [(i, j) for i in range(n) for j in range(i + 1, n) if A[i][j]]


def components(A, n):
    seen = [False] * n
    comps = []
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = True
        q, comp = deque([s]), []
        while q:
            v = q.popleft()
            comp.append(v)
            for w in range(n):
                if A[v][w] and not seen[w]:
                    seen[w] = True
                    q.append(w)
        comps.append(comp)
    return comps


def bfs_dist(A, n, src):
    d = [-1] * n
    d[src] = 0
    q = deque([src])
    while q:
        v = q.popleft()
        for w in range(n):
            if A[v][w] and d[w] < 0:
                d[w] = d[v] + 1
                q.append(w)
    return d


def all_pairs(A, n):
    return [bfs_dist(A, n, s) for s in range(n)]


def triangles_and_clustering(A, n):
    # triangle count per node
    tri = [0] * n
    for v in range(n):
        nb = [w for w in range(n) if A[v][w]]
        c = 0
        for a, b in combinations(nb, 2):
            if A[a][b]:
                c += 1
        tri[v] = c
    triangles = sum(tri) // 3
    closed_wedges = sum(tri)          # each triangle has 3 closed wedges
    wedges = 0
    for v in range(n):
        k = sum(A[v])
        wedges += k * (k - 1) // 2
    transitivity = (closed_wedges / wedges) if wedges else float("nan")
    local = []
    for v in range(n):
        k = sum(A[v])
        local.append((2.0 * tri[v] / (k * (k - 1))) if k > 1 else 0.0)
    return triangles, transitivity, local


def articulation_and_bridges(A, n, m):
    """Iterative Hopcroft-Tarjan: returns (articulation points, bridges)."""
    disc = [-1] * n
    low = [0] * n
    parent = [-1] * n
    arts = set()
    bridges = []
    timer = 0
    for root in range(n):
        if disc[root] != -1:
            continue
        root_children = 0
        # stack of (vertex, iterator index over neighbours)
        nbrs = [[w for w in range(n) if A[v][w]] for v in range(n)]
        stack = [(root, 0)]
        disc[root] = low[root] = timer
        timer += 1
        while stack:
            v, idx = stack[-1]
            if idx < len(nbrs[v]):
                stack[-1] = (v, idx + 1)
                w = nbrs[v][idx]
                if disc[w] == -1:
                    parent[w] = v
                    if v == root:
                        root_children += 1
                    disc[w] = low[w] = timer
                    timer += 1
                    stack.append((w, 0))
                elif w != parent[v]:
                    low[v] = min(low[v], disc[w])
            else:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[v])
                    if low[v] > disc[p]:
                        bridges.append((min(p, v), max(p, v)))
                    if p != root and low[v] >= disc[p]:
                        arts.add(p)
        if root_children > 1:
            arts.add(root)
    return sorted(arts), sorted(bridges)


def is_bipartite(A, n):
    color = [-1] * n
    for s in range(n):
        if color[s] != -1:
            continue
        color[s] = 0
        q = deque([s])
        while q:
            v = q.popleft()
            for w in range(n):
                if not A[v][w]:
                    continue
                if color[w] == -1:
                    color[w] = 1 - color[v]
                    q.append(w)
                elif color[w] == color[v]:
                    return False, None
    return True, color


# ------------------------------------------------- random-graph references ---
def avg_path_and_clustering(A, n):
    """Return (avg shortest path over connected pairs, global clustering)."""
    tot, cnt = 0, 0
    for s in range(n):
        d = bfs_dist(A, n, s)
        for t in range(s + 1, n):
            if d[t] > 0:
                tot += d[t]
                cnt += 1
    asp = tot / cnt if cnt else float("nan")
    tri, tr, _ = triangles_and_clustering(A, n)
    return asp, tr


def gnm(n, m, rng):
    A = [[0] * n for _ in range(n)]
    pairs = list(combinations(range(n), 2))
    for (i, j) in rng.sample(pairs, m):
        A[i][j] = A[j][i] = 1
    return A


def config_model(seq, rng, tries=4000):
    """Simple-graph sample with exactly the given degree sequence (rejection)."""
    n = len(seq)
    for _ in range(tries):
        stubs = [v for v, d in enumerate(seq) for _ in range(d)]
        rng.shuffle(stubs)
        if len(stubs) % 2:
            return None
        A = [[0] * n for _ in range(n)]
        ok = True
        for i in range(0, len(stubs), 2):
            a, b = stubs[i], stubs[i + 1]
            if a == b or A[a][b]:
                ok = False
                break
            A[a][b] = A[b][a] = 1
        if ok:
            return A
    return None


def monte_carlo(n, m, seq, samples, seed=12345):
    rng = random.Random(seed)
    er_asp, er_tr, er_conn = [], [], 0
    cm_asp, cm_tr, cm_conn = [], [], 0
    for _ in range(samples):
        A = gnm(n, m, rng)
        c = len(components(A, n))
        if c == 1:
            er_conn += 1
        a, t = avg_path_and_clustering(A, n)
        er_asp.append(a)
        er_tr.append(t)
        B = config_model(seq, rng)
        if B is None:
            continue
        c = len(components(B, n))
        if c == 1:
            cm_conn += 1
        a, t = avg_path_and_clustering(B, n)
        cm_asp.append(a)
        cm_tr.append(t)

    def stat(xs):
        if not xs:
            return (float("nan"),) * 3
        mu = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)) if len(xs) > 1 else 0.0
        return mu, sd, len(xs)

    return {
        "er_asp": stat(er_asp), "er_tr": stat(er_tr),
        "er_conn": er_conn / samples,
        "cm_asp": stat(cm_asp), "cm_tr": stat(cm_tr),
        "cm_conn": (cm_conn / len(cm_asp)) if cm_asp else float("nan"),
    }


# ------------------------------------------------------------------ main ----
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_M
    samples = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    n, A = parse_metro_matrix(text)

    sym = all(A[i][j] == A[j][i] for i in range(n) for j in range(n))
    deg = [sum(A[i]) for i in range(n)]
    edges = undirected_edges(A, n)
    m = len(edges)

    print("== parsed matrix ==")
    print("file                    :", path)
    print("nodes n                 :", n)
    print("symmetric (A == A^T)    :", sym)
    print("diagonal all zero       :", all(A[i][i] == 0 for i in range(n)))
    print("undirected edges m      :", m)
    print("sum of degrees (=2m)    :", sum(deg))

    print("\n== degrees ==")
    print("degree sequence (desc)  :", sorted(deg, reverse=True))
    hist = {}
    for d in deg:
        hist[d] = hist.get(d, 0) + 1
    print("histogram {deg: count}  :", dict(sorted(hist.items())))
    print("min/max degree          :", min(deg), "/", max(deg))

    comps = sorted(components(A, n), key=len, reverse=True)
    print("\n== connectivity ==")
    print("connected               :", len(comps) == 1)
    print("connected components    :", len(comps))
    print("component sizes         :", [len(c) for c in comps])
    print("component node sets     :", [sorted(c) for c in comps if len(c) < 10])
    iso = [v for v in range(n) if deg[v] == 0]
    print("isolated nodes          :", len(iso), iso)

    D = all_pairs(A, n)
    ecc = [max(d) for d in D]
    finite = [(s, t, D[s][t]) for s in range(n) for t in range(s + 1, n) if D[s][t] > 0]
    asp = sum(d for _, _, d in finite) / len(finite) if finite else float("nan")
    maxe = max(ecc)
    mine = min(ecc)
    print("\n== distances ==")
    print("diameter                :", maxe)
    print("radius                  :", mine)
    print("nodes with max ecc      :", [v for v in range(n) if ecc[v] == maxe])
    print("nodes with min ecc      :", [v for v in range(n) if ecc[v] == mine])
    print("eccentricities (node:v) :", {v: ecc[v] for v in range(n)})
    print("avg shortest path (pairs): %.10f  over %d connected pairs"
          % (asp, len(finite)))
    unreachable = n * (n - 1) // 2 - len(finite)
    print("unordered pairs total   :", n * (n - 1) // 2)
    print("unreachable pairs       :", unreachable)

    triangles, trans, local = triangles_and_clustering(A, n)
    print("\n== clustering / cycles ==")
    print("triangles               :", triangles)
    print("global clustering C     : %.10f" % trans)
    print("avg local clustering    : %.10f" % (sum(local) / n))
    print("local clustering (node) :", {v: round(local[v], 6) for v in range(n)})
    print("independent cycles m-n+c: ", m - n + len(comps))

    arts, bridges = articulation_and_bridges(A, n, m)
    print("\n== cut structure ==")
    print("articulation points     :", len(arts), arts)
    print("bridges                 :", len(bridges), bridges)

    bip, color = is_bipartite(A, n)
    print("\n== bipartite ==")
    print("bipartite               :", bip)
    if bip:
        print("2-colouring             :", color)

    m_er = M_ER_DEFAULT if M_ER_DEFAULT is not None else m
    print("\n== random-graph reference (Monte Carlo, %d samples) ==" % samples)
    print("target n = %d, m = %d (parsed m = %d)" % (n, m_er, m))
    mc = monte_carlo(n, m_er, deg, samples)
    print("ER G(n,m)  avg path len : mean %.6f  sd %.6f  (n=%d)"
          % (mc["er_asp"][0], mc["er_asp"][1], mc["er_asp"][2]))
    print("ER G(n,m)  global clust : mean %.6f  sd %.6f" % (mc["er_tr"][0], mc["er_tr"][1]))
    print("ER G(n,m)  P(connected) : %.6f" % mc["er_conn"])
    print("config     avg path len : mean %.6f  sd %.6f  (n=%d)"
          % (mc["cm_asp"][0], mc["cm_asp"][1], mc["cm_asp"][2]))
    print("config     global clust : mean %.6f  sd %.6f" % (mc["cm_tr"][0], mc["cm_tr"][1]))
    print("config     P(connected) : %.6f" % mc["cm_conn"])


if __name__ == "__main__":
    main()
