
# -*- coding: utf-8 -*-
"""probe12: 形态一在"每客户端只做一跳"约束下的真实精度损失。
模拟：云端广播 (h, r)，每个客户端只在自己持有的实体行上打分并返回 local top-k，
边缘合并得到候选集。对比全局 top-K。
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
ds = load_fb15k237(ROOT/"HFLSnF_KG_v5"/"data"/"FB15k-237")
t0=time.time()
fed = partition_train_triples_by_semantic_domain_graph_local(ds, client_count=37, seed=42)
print("partition %.1fs" % (time.time()-t0), flush=True)

owner = collections.defaultdict(list)
for ci, part in enumerate(fed.partitions):
    ents = set()
    for h,r,t in part.train_triples.tolist(): ents.add(h); ents.add(t)
    for e in ents: owner[e].append(ci)
sizes=[len(v) for v in owner.values()]
print("entities_owned", len(owner), "replication mean=%.2f max=%d" % (sum(sizes)/len(sizes), max(sizes)), flush=True)
owned_by = collections.defaultdict(list)
for e, cs in owner.items():
    for c in cs: owned_by[c].append(e)
owned_by = {c: torch.tensor(sorted(v)) for c,v in owned_by.items()}
print("per_client_entities mean=%.0f" % (sum(len(v) for v in owned_by.values())/len(owned_by)), flush=True)

fwd={}
for h,r,t in ds.train_triples.tolist(): fwd.setdefault(h,[]).append((r,t))
rng=random.Random(99); ents=list(range(E.shape[0])); Q=[]
while len(Q)<200:
    A=rng.choice(ents); e=fwd.get(A,())
    if not e: continue
    r1,B=rng.choice(e); e2=fwd.get(B,())
    if not e2: continue
    r2,X=rng.choice(e2); Q.append((A,r1,B,r2,X))

def gtop(hv, rv, K): return torch.topk(torch.cdist((hv+rv).unsqueeze(0),E,p=1).squeeze(0),K,largest=False).indices.tolist()
def fed(hv, rv, k):
    q=hv+rv; union={}
    for c, idxs in owned_by.items():
        d=torch.cdist(q.unsqueeze(0), E[idxs], p=1).squeeze(0)
        kk=min(k, len(idxs))
        v,i=torch.topk(d,kk,largest=False)
        for dd,ii in zip(v.tolist(), i.tolist()): union[idxs[ii].item()]=dd
    return sorted(union.keys(), key=lambda e: union[e])

for K in (1,5,10,50):
    for k in (1,3,10):
        cov=0.0; ghit=0; n=0
        for A,r1,B,r2,X in Q:
            G=set(gtop(E[A], R[r1], K))
            U=fed(E[A], R[r1], k)
            cov+=len(G&set(U))/len(G); ghit+= 1 if B in set(U) else 0; n+=1
        print("HOP1 K=%d localk=%d globalTopK_coverage=%.4f fedTopk_hit_trueB=%.4f" % (K,k,cov/n,ghit/n), flush=True)

# 第二跳：给定真 B
for K in (1,5,10,50):
    for k in (1,3,10):
        cov=0.0; ghit=0; n=0
        for A,r1,B,r2,X in Q:
            G=set(gtop(E[B], R[r2], K))
            U=fed(E[B], R[r2], k)
            cov+=len(G&set(U))/len(G); ghit+= 1 if X in set(U) else 0; n+=1
        print("HOP2 K=%d localk=%d globalTopK_coverage=%.4f fedTopk_hit_trueX=%.4f" % (K,k,cov/n,ghit/n), flush=True)

# 端到端：两跳都用 federated local top-k
import itertools
for k in (3,10,30):
    hit=0; n=0
    for A,r1,B,r2,X in Q:
        Bs=fed(E[A], R[r1], k)[:k]
        cand=set()
        for b in Bs: cand.update(fed(E[b], R[r2], k))
        hit+= 1 if X in cand else 0; n+=1
    print("E2E localk=%d goldX_hit=%.4f" % (k, hit/n), flush=True)
