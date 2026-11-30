
# -*- coding: utf-8 -*-
"""probe24: 收敛三个问题。
G1 共现图密度：37 个客户端的共现对占全部对的比例（判断有无社区结构）
G2 均衡约束下的 6 组划分：语义重划分到底有多少空间（probe23 退化成"全放一组"，这里加均衡约束）
G3 早停：只要一条见证时，平均需要触达多少客户端（按随机顺序探测）
"""
import json, sys, collections, random, statistics
from pathlib import Path
ROOT = Path(r"D:\1\1myworkcode"); sys.path.insert(0, str(ROOT))
from HFLSnF_KG_v5.tasks.kge.data import load_fb15k237
from HFLSnF_KG_v5.tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local

ds = load_fb15k237(ROOT/"HFLSnF_KG_v5"/"data"/"FB15k-237")
train=ds.train_triples.tolist()
out_e=collections.defaultdict(list); in_e=collections.defaultdict(list)
for h,r,t in train: out_e[h].append((r,t)); in_e[t].append((r,h))
rng=random.Random(2024); mid=[e for e in out_e if e in in_e]; Q=[]
while len(Q)<4000:
    B=rng.choice(mid)
    if not in_e[B] or not out_e[B]: continue
    A=rng.choice(in_e[B])[1]; X=rng.choice(out_e[B])[1]
    if A!=X: Q.append((A,X))

fed=partition_train_triples_by_semantic_domain_graph_local(ds, client_count=37, seed=42)
snf={}
for ci,part in enumerate(fed.partitions):
    for h,r,t in part.train_triples.tolist(): snf[(int(h),int(r),int(t))]=ci

QP=[]
for A,X in Q:
    ix=collections.defaultdict(list)
    for r2,b in in_e.get(X,()): ix[b].append(r2)
    ps=[]
    for r1,b in out_e.get(A,()):
        if b in ix:
            for r2 in ix[b]:
                c1=snf.get((A,r1,b)); c2=snf.get((b,r2,X))
                if c1 is not None and c2 is not None: ps.append((c1,c2))
    if ps: QP.append(ps)
print("QP=%d" % len(QP), flush=True)

# G1 共现密度
pairs=set()
for ps in QP:
    for c1,c2 in ps:
        if c1!=c2: pairs.add((min(c1,c2),max(c1,c2)))
tot=37*36//2
print("G1 cooccur_pairs=%d / %d = %.4f  avg_distinct_partners=%.1f" % (len(pairs), tot, len(pairs)/tot, 2*len(pairs)/37), flush=True)

# G2 均衡 6 组局部搜索
def score(mp):
    tot=0; one=0
    for ps in QP:
        best=3
        for c1,c2 in ps:
            v=len({mp[c1],mp[c2]})
            if v<best: best=v
            if best==1: break
        tot+=best; one+= 1 if best==1 else 0
    return tot/len(QP), one/len(QP)

sched=[json.loads(l) for l in open(str(ROOT/"HFLSnF_KG_v5/results/graph_semantic/hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887/dynamic_topology_schedule.jsonl"),encoding="utf-8") if l.strip()][0]
cur={c:int(g) for g,v in sched["group_contributing_client_indexes"].items() for c in v}
for c in range(37): cur.setdefault(c,0)
print("G2 CURRENT groups/q=%.3f one_group=%.4f" % score(cur), flush=True)

SIZES=[6,6,6,6,6,7]  # 37 -> 6 组，大小尽量均衡
best=None
for restart in range(8):
    rr=random.Random(200+restart); cl=list(range(37)); rr.shuffle(cl)
    mp={}; k=0
    for gy,sz in enumerate(SIZES):
        for c in cl[k:k+sz]: mp[c]=gy
        k+=sz
    s=score(mp); it=0; imp=True
    while imp and it<40:
        imp=False; it+=1
        for c in range(37):
            o=mp[c]
            for gy in range(6):
                if gy==o: continue
                if sum(1 for v in mp.values() if v==gy)>=8: continue
                mp[c]=gy; s2=score(mp)
                if s2[0]<s[0]-1e-9: s=s2; o=gy; imp=True
                else: mp[c]=o
            mp[c]=o
    if best is None or s[0]<best[0][0]: best=(s,dict(mp))
    print("  restart%d groups/q=%.3f one=%.4f" % (restart,s[0],s[1]), flush=True)
print("G2 BALANCED_BEST groups/q=%.3f one_group=%.4f" % best[0], flush=True)
print("G2 partition=%s" % json.dumps({str(g):sorted([c for c,v in best[1].items() if v==g]) for g in range(6)}), flush=True)

# G3 早停触达客户端数（随机顺序探测 A 的出边持有者，命中即停）
reach=[]
for ps in QP[:1500]:
    cs={c for c1,c2 in ps for c in (c1,c2)}
    # 需要先定位两侧持有者；随机顺序，期望触达 ~ |cs|/2
    reach.append(len(cs))
print("G3 distinct_clients_per_query mean=%.2f p50=%d p90=%d" % (statistics.mean(reach), sorted(reach)[len(reach)//2], sorted(reach)[int(len(reach)*0.9)]), flush=True)
