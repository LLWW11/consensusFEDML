
# -*- coding: utf-8 -*-
"""probe22: 修 probe21 的合并缺陷（出现 25 人的巨型组）。用均衡约束的凝聚聚类。"""
import json, sys, collections, random, statistics, time
from pathlib import Path
ROOT = Path(r"D:\1\1myworkcode"); sys.path.insert(0, str(ROOT))
from HFLSnF_KG_v5.tasks.kge.data import load_fb15k237
from HFLSnF_KG_v5.tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local

ds = load_fb15k237(ROOT/"HFLSnF_KG_v5"/"data"/"FB15k-237")
train=ds.train_triples.tolist()
out_e=collections.defaultdict(list); in_e=collections.defaultdict(list)
for h,r,t in train: out_e[h].append((r,t)); in_e[t].append((r,h))

rng=random.Random(2024); mid=[e for e in out_e if e in in_e]; Q=[]
while len(Q)<5000:
    B=rng.choice(mid)
    if not in_e[B] or not out_e[B]: continue
    A=rng.choice(in_e[B])[1]; X=rng.choice(out_e[B])[1]
    if A!=X: Q.append((A,X))

fed=partition_train_triples_by_semantic_domain_graph_local(ds, client_count=37, seed=42)
snf={}
for ci,part in enumerate(fed.partitions):
    for h,r,t in part.train_triples.tolist(): snf[(int(h),int(r),int(t))]=ci
print("done partition", flush=True)

def pairs(A,X):
    ix=collections.defaultdict(list)
    for r2,b in in_e.get(X,()): ix[b].append(r2)
    out=[]
    for r1,b in out_e.get(A,()):
        if b in ix:
            for r2 in ix[b]:
                c1=snf.get((A,r1,b)); c2=snf.get((b,r2,X))
                if c1 is not None and c2 is not None: out.append((c1,c2))
    return out

co=collections.Counter(); deg=collections.Counter()
for A,X in Q:
    for c1,c2 in pairs(A,X):
        deg[c1]+=1; deg[c2]+=1
        if c1!=c2: co[(min(c1,c2),max(c1,c2))]+=1
print("cooccur_pairs=%d" % len(co), flush=True)

sched=[json.loads(l) for l in open(str(ROOT/"HFLSnF_KG_v5/results/graph_semantic/hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887/dynamic_topology_schedule.jsonl"),encoding="utf-8") if l.strip()][0]
gci=sched["group_contributing_client_indexes"]
cur={c:int(g) for g,v in gci.items() for c in v}
print("current_groups=%s" % {g:sorted(v) for g,v in gci.items()}, flush=True)

def cost(mp):
    tot=0; one=0; n=0
    for A,X in Q:
        ps=pairs(A,X)
        if not ps: continue
        # 取最优见证的跨组数
        best=min(len({mp.get(c1),mp.get(c2)}-{None}) for c1,c2 in ps)
        tot+=best; one+= 1 if best==1 else 0; n+=1
    return tot/n, one/n, n

print("CUR  groups/q=%.3f one_group=%.4f n=%d" % cost(cur), flush=True)

# 均衡凝聚：每次合并使得 组大小<=8 且 增益最大
groups={c:[c] for c in sorted(set(cur.values()) | set(snf.values()))}
def gain(a,b):
    s=0
    for x in groups[a]:
        for y in groups[b]: s+=co.get((min(x,y),max(x,y)),0)
    return s
MAXG=8
it=0
while len(groups)>6 and it<200:
    it+=1
    best=None
    keys=list(groups)
    for i in range(len(keys)):
        for j in range(i+1,len(keys)):
            a,b=keys[i],keys[j]
            if len(groups[a])+len(groups[b])>MAXG: continue
            g=gain(a,b)
            if best is None or g>best[0]: best=(g,a,b)
    if not best: MAXG+=1; continue
    g,a,b=best
    groups[a].extend(groups.pop(b))
print("greedy groups=%d sizes=%s" % (len(groups), sorted(len(v) for v in groups.values())), flush=True)
mp={c:g for g,cs in groups.items() for c in cs}
print("GREEDY groups/q=%.3f one_group=%.4f n=%d" % cost(mp), flush=True)

# 对照：完全随机 6 组（同分布大小）
best=None
for trial in range(30):
    cl=list(mp); rng3=random.Random(trial); rng3.shuffle(cl)
    cuts=[0,8,16,24,30,35,37]; m2={}
    for i in range(6):
        for c in cl[cuts[i]:cuts[i+1]]: m2[c]=i
    r=cost(m2)
    if best is None or r[0]<best[0]: best=r
print("RANDOM6 best-of-30 groups/q=%.3f one_group=%.4f" % (best[0],best[1]), flush=True)
