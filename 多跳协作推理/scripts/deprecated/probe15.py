
# -*- coding: utf-8 -*-
"""probe15: 对照实验——联邦 local-top-k 的无损性，到底是不是 SnF 的实体复制在起作用？
同一批 query，比较三种实体归属方案：
  A. 真实 SnF 分区（rep=5.59）
  B. 强制单副本（每个实体只归一个客户端）
  C. 强制三副本
量：union(local top-k) 对 global top-K 的覆盖率，以及上传字节数。
"""
import json, sys, random, time, collections
from pathlib import Path
ROOT = Path(r"D:\1\1myworkcode"); sys.path.insert(0, str(ROOT))
import torch
from HFLSnF_KG_v5.tasks.kge.data import load_fb15k237
from HFLSnF_KG_v5.tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local

CK = ROOT/"HFLSnF_KG_v5/results/graph_semantic/hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887/model_best.pt"
sd = torch.load(str(CK), map_location="cpu")["model_state_dict"]
E = sd["entity_embeddings.weight"].float().contiguous()
R = sd["relation_embeddings.weight"].float().contiguous()
NE = E.shape[0]
ds = load_fb15k237(ROOT/"HFLSnF_KG_v5"/"data"/"FB15k-237")
fwd={}
for h,r,t in ds.train_triples.tolist(): fwd.setdefault(h,[]).append((r,t))

ts=ds.test_triples.tolist(); random.Random(42).shuffle(ts)
Q=[]
for h,r,t in ts:
    if len(Q)>=120: break
    got=None
    for r1,m in fwd.get(h,()):
        for r2,t2 in fwd.get(m,()):
            if t2==t: got=(h,r1,r2,t); break
        if got: break
    if got: Q.append(got)
print("Q n=%d" % len(Q), flush=True)

t0=time.time()
fed=partition_train_triples_by_semantic_domain_graph_local(ds, client_count=37, seed=42)
owner=collections.defaultdict(list); weight=collections.defaultdict(collections.Counter)
for ci,part in enumerate(fed.partitions):
    for h,r,t in part.train_triples.tolist():
        for e in (h,t):
            weight[e][ci]+=1
for e,c in weight.items(): owner[e]=sorted(c, key=lambda x:-c[x])
print("snf partition %.0fs" % (time.time()-t0), flush=True)

NC=37
snf=collections.defaultdict(list)
for e,cs in owner.items():
    for c in cs: snf[c].append(e)

def make_single():
    d=collections.defaultdict(list)
    for e,cs in owner.items(): d[cs[0]].append(e)
    return d
def make_k(k, seed=0):
    rng=random.Random(seed); d=collections.defaultdict(list)
    for e,cs in owner.items():
        cand=list(range(NC)); rng.shuffle(cand)
        for c in cand[:k]: d[c].append(e)
    return d

def build(d):
    return {c: torch.tensor(sorted(v)) for c,v in d.items() if v}

variants={"SNF_rep5.59": build(snf), "SINGLE_rep1": build(make_single()), "FORCE_rep3": build(make_k(3))}

def union_topk(owned, qv, k):
    u=set()
    for c,idxs in owned.items():
        dd=torch.cdist(qv.unsqueeze(0), E[idxs], p=1).squeeze(0)
        kk=min(k,len(idxs))
        v,i=torch.topk(dd,kk,largest=False)
        for ii in i.tolist(): u.add(idxs[ii].item())
    return u

for name, owned in variants.items():
    tot_rows=sum(len(v) for v in owned.values())
    line=[name, "clients=%d avg_rows=%.0f total_rows=%d" % (len(owned), tot_rows/len(owned), tot_rows)]
    for K in (10,50):
        cov=0.0; cnt=0
        for A,r1,r2,X in Q:
            qv=E[A]+R[r1]
            G=set(torch.topk(torch.cdist(qv.unsqueeze(0),E,p=1).squeeze(0),K,largest=False).indices.tolist())
            U=union_topk(owned,qv,K)
            cov+=len(G&U)/len(G); cnt+=1
        line.append("K=%d cov=%.4f up=%dB" % (K, cov/cnt, len(owned)*K*8))
    print("  ".join(line), flush=True)
