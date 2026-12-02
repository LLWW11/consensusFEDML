
# -*- coding: utf-8 -*-
"""probe23: 用局部搜索求"6 组划分"的最优上界，判断语义重划分还有多少空间。"""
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
print("partition ok", flush=True)

# 预计算每条 query 的候选 (c1,c2) 对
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
gci=sched["group_contributing_client_indexes"]
cur={c:int(g) for g,v in gci.items() for c in v}
for c in range(37): cur.setdefault(c, 0)
print("CUR groups/q=%.3f one_group=%.4f" % score(cur), flush=True)

# 局部搜索：随机初始划分 + 单点移动 + 交换
best_mp=None; best_s=(9,9)
for restart in range(6):
    rr=random.Random(100+restart)
    cl=list(range(37)); rr.shuffle(cl)
    cuts=[0,6,12,18,24,30,37]
    mp={}
    for gi in range(6):
        for c in cl[cuts[gi]:cuts[gi+1]]: mp[c]=gi
    s=score(mp); improved=True; it=0
    while improved and it<60:
        improved=False; it+=1
        for c in range(37):
            orig=mp[c]
            for gi in range(6):
                if gi==orig: continue
                mp[c]=gi; s2=score(mp)
                if s2[0] < s[0]-1e-9: s=s2; orig=gi; improved=True
                else: mp[c]=orig
            mp[c]=orig
    if s[0]<best_s[0]: best_s=s; best_mp=dict(mp)
    print("  restart%d -> groups/q=%.3f one=%.4f" % (restart, s[0], s[1]), flush=True)

print("BEST_OPT groups/q=%.3f one_group=%.4f" % best_s, flush=True)
if best_mp: print("BEST_PARTITION %s" % json.dumps({str(g):sorted([c for c,v in best_mp.items() if v==g]) for g in range(6)}), flush=True)
