
# -*- coding: utf-8 -*-
"""probe21: 为形态二的"边缘组重划分"实验提供预研数据。
R1 对照：SnF 语义分区 vs 随机分区 —— 二跳查询的两条边共置率、需要的客户端数
R2 重划分模拟：按查询共现把 37 个客户端聚成 6 组，能减少多少跨组
"""
import json, sys, collections, random, time
from pathlib import Path
ROOT = Path(r"D:\1\1myworkcode"); sys.path.insert(0, str(ROOT))
from HFLSnF_KG_v5.tasks.kge.data import load_fb15k237
from HFLSnF_KG_v5.tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local

ds = load_fb15k237(ROOT/"HFLSnF_KG_v5"/"data"/"FB15k-237")
train=ds.train_triples.tolist()
out_e=collections.defaultdict(list); in_e=collections.defaultdict(list)
for h,r,t in train: out_e[h].append((r,t)); in_e[t].append((r,h))
NE=len(set([h for h,r,t in train])|set([t for h,r,t in train]))
print("edges=%d entities~%d" % (len(train), NE), flush=True)

# 采样二跳查询
rng=random.Random(2024)
mid=[e for e in out_e if e in in_e]
Q=[]
while len(Q)<5000:
    B=rng.choice(mid); i=in_e[B]; o=out_e[B]
    if not i or not o: continue
    A=rng.choice(i)[1]; X=rng.choice(o)[1]
    if A==X: continue
    Q.append((A,X))
print("Q=%d" % len(Q), flush=True)

t0=time.time()
fed=partition_train_triples_by_semantic_domain_graph_local(ds, client_count=37, seed=42)
snf={}
for ci,part in enumerate(fed.partitions):
    for h,r,t in part.train_triples.tolist(): snf[(int(h),int(r),int(t))]=ci
print("snf partition %.0fs" % (time.time()-t0), flush=True)

# 需要哪些客户端（只取一条见证：A 的任一出边 + X 的任一入边，与 B 相同）
def need_clients(snapper, A, X):
    bset=set(b for r,b in in_e.get(X,()))
    cs=set()
    for r1,b in out_e.get(A,()):
        if b in bset:
            c1=snapper.get((A,r1,b))
            for r2 in [rr for rr,bb in in_e[b] if bb==X]: pass
            cs.add(c1)
            break
    for r2,b in in_e.get(X,()):
        cs.add(snapper.get((b,r2,X)))
    return cs

# R1: SnF
same=0; n1=0; n2=0; nmore=0
for A,X in Q:
    cs=need_clients(snf,A,X)
    cs={c for c in cs if c is not None}
    if len(cs)==1: n1+=1
    elif len(cs)==2: n2+=1
    else: nmore+=1
print("R1 SNF: same_client=%.4f  one=%d two=%d more=%d" % (n1/len(Q), n1,n2,nmore), flush=True)

# R1b: 随机分区
rng2=random.Random(7)
rnd={k: rng2.randrange(37) for k in snf}
same=0; n1=0
for A,X in Q:
    cs=need_clients(rnd,A,X); cs={c for c in cs if c is not None}
    if len(cs)==1: n1+=1
print("R1 RANDOM: same_client=%.4f" % (n1/len(Q)), flush=True)

# R2 共现 + 贪心合并成 6 组
co=collections.Counter()
for A,X in Q:
    cs=sorted({c for c in need_clients(snf,A,X) if c is not None})
    if len(cs)>=2:
        for i in range(len(cs)):
            for j in range(i+1,len(cs)): co[(cs[i],cs[j])]+=1
clients=sorted({c for c in snf.values()})
groups={c:[c] for c in clients}
print("R2 initial groups=%d" % len(groups), flush=True)

def gw(ga,gb):
    s=0
    for a in groups[ga]:
        for b in groups[gb]:
            s+=co.get(tuple(sorted((a,b))),0)
    return s

target=6
while len(groups)>target:
    keys=list(groups); best=None
    # 用最频繁共现对驱动合并，避免 O(n^2) 全扫
    cand=[(w,a,b) for (a,b),w in co.most_common(400) if a in groups and b in groups and a!=b]
    if not cand: break
    cand.sort(key=lambda t:-t[0])
    w,a,b=cand[0]
    groups[a].extend(groups.pop(b))
print("R2 merged to %d groups sizes=%s" % (len(groups), sorted(len(v) for v in groups.values())), flush=True)
c2g={c:g for g,cs in groups.items() for c in cs}

# 评估重划分后的跨组数
def groups_needed(A,X,mp):
    cs={c for c in need_clients(snf,A,X) if c is not None}
    return len({mp.get(c) for c in cs})
# 现状 6 组
sched=[json.loads(l) for l in open(str(ROOT/"HFLSnF_KG_v5/results/graph_semantic/hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887/dynamic_topology_schedule.jsonl"),encoding="utf-8") if l.strip()][0]
gci=sched["group_contributing_client_indexes"]
cur={c:int(g) for g,v in gci.items() for c in v}
g_cur=[]; g_new=[]
for A,X in Q:
    g_cur.append(groups_needed(A,X,cur))
    g_new.append(groups_needed(A,X,c2g))
import statistics
print("R2 current6  groups_per_query mean=%.3f one_group=%.4f" % (statistics.mean(g_cur), sum(1 for x in g_cur if x==1)/len(g_cur)), flush=True)
print("R2 semantic6 groups_per_query mean=%.3f one_group=%.4f" % (statistics.mean(g_new), sum(1 for x in g_new if x==1)/len(g_new)), flush=True)
