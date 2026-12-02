
# -*- coding: utf-8 -*-
"""probe13: 在【测试三元组派生】的诚实负载上重做全部对比。
注意 probe11/12 的 Q 是从 train 随机游走构造的，模型已见过，数字虚高。这里改用 test 派生。
S0 打分一致性 cdist(p=1) vs 手工 L1
S1 等候选预算 B 下 直接合成 vs 逐跳分解
S2 联邦 local-top-k（每客户端只在自己实体行上算） vs 全局 top-K
S3 端到端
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
fwd={}
for h,r,t in ds.train_triples.tolist(): fwd.setdefault(h,[]).append((r,t))

# S0
q=(E[0]+R[0]).unsqueeze(0)
a=torch.cdist(q,E,p=1).squeeze(0); b=(E-q).abs().sum(1)
print("S0 max_abs_diff=%.6f" % float((a-b).abs().max()), flush=True)

# 测试派生 query
ts=ds.test_triples.tolist(); random.Random(42).shuffle(ts)
Q=[]
for h,r,t in ts:
    if len(Q)>=150: break
    got=None
    for r1,m in fwd.get(h,()):
        for r2,t2 in fwd.get(m,()):
            if t2==t: got=(h,r1,m,r2,t); break
        if got: break
    if got: Q.append(got)
print("Q_test n=%d" % len(Q), flush=True)

def aset(A,r1,r2):
    S=set()
    for r,b in fwd.get(A,()):
        if r!=r1: continue
        for r2_,x in fwd.get(b,()):
            if r2_==r2: S.add(x)
    return S
SETS={ (A,r1,r2): aset(A,r1,r2) for A,r1,B,r2,X in Q }

# S1 等预算
def direct(A,r1,r2,B): return torch.topk(torch.cdist((E[A]+R[r1]+R[r2]).unsqueeze(0),E,p=1).squeeze(0),B,largest=False).indices
def h1(A,r1,K): return torch.topk(torch.cdist((E[A]+R[r1]).unsqueeze(0),E,p=1).squeeze(0),K,largest=False).indices
def h2(Bs,r2,K): return torch.topk(torch.cdist(E[Bs]+R[r2],E,p=1),K,dim=1,largest=False).indices

for BUD in (10,30,100):
    dr=dg=pr=pg=0.0; n=0; ur=0; t0=time.time()
    for A,r1,B,r2,X in Q:
        Xs=SETS[(A,r1,r2)]
        if not Xs: continue
        n+=1
        d=set(direct(A,r1,r2,BUD).tolist()); dr+=len(d&Xs)/len(Xs); dg+=1 if X in d else 0
        k=1; pred=set()
        while len(pred)<BUD and k<=80:
            Bs=h1(A,r1,k); pred=set()
            for row in h2(Bs,r2,max(1,BUD//k)).tolist(): pred.update(row)
            k+=1
        if len(pred)>BUD:
            pred=set(list(pred)[:BUD])
        ur+=len(pred); pr+=len(pred&Xs)/len(Xs); pg+=1 if X in pred else 0
    print("S1 BUD=%d n=%d direct_rec=%.4f direct_gold=%.4f decomp_rec=%.4f decomp_gold=%.4f uniq=%.0f %.0fs"
          %(BUD,n,dr/n,dg/n,pr/n,pg/n,ur/n,time.time()-t0), flush=True)

# S2 联邦 local-top-k
t0=time.time()
fed=partition_train_triples_by_semantic_domain_graph_local(ds, client_count=37, seed=42)
owner=collections.defaultdict(list)
for ci,part in enumerate(fed.partitions):
    ents=set()
    for h,r,t in part.train_triples.tolist(): ents.add(h); ents.add(t)
    for e in ents: owner[e].append(ci)
owned=collections.defaultdict(list)
for e,cs in owner.items():
    for c in cs: owned[c].append(e)
owned={c:torch.tensor(sorted(v)) for c,v in owned.items()}
print("S2 partition %.0fs clients=%d" % (time.time()-t0, len(owned)), flush=True)

def fed_topk(qv,k):
    u={}
    for c,idxs in owned.items():
        d=torch.cdist(qv.unsqueeze(0),E[idxs],p=1).squeeze(0)
        kk=min(k,len(idxs)); v,i=torch.topk(d,kk,largest=False)
        for dd,ii in zip(v.tolist(),i.tolist()): u[idxs[ii].item()]=dd
    return sorted(u.keys(), key=lambda e:u[e])

for K,k in [(10,1),(10,3),(10,10),(50,3),(50,10),(100,10)]:
    cov=0.0; gh=0; n=0
    for A,r1,B,r2,X in Q:
        Xs=SETS[(A,r1,r2)]
        if not Xs: continue
        G=set(direct(A,r1,r2,K).tolist()); U=set(fed_topk(E[A]+R[r1],k))
        cov+=len(G&U)/len(G); gh+=1 if B in U else 0; n+=1
    print("S2 K=%d localk=%d hop1_coverage=%.4f trueB_in_union=%.4f" % (K,k,cov/n,gh/n), flush=True)

# S3 端到端（联邦，测试派生）
for k in (3,10,30):
    hit=0; rec=0.0; n=0
    for A,r1,B,r2,X in Q:
        Xs=SETS[(A,r1,r2)]
        if not Xs: continue
        Bs=fed_topk(E[A]+R[r1],k)[:k]
        cand=set()
        for b in Bs: cand.update(fed_topk(E[b]+R[r2],k))
        hit+=1 if X in cand else 0; rec+=len(cand&Xs)/len(Xs); n+=1
    print("S3 E2E localk=%d goldX=%.4f recall_all=%.4f" % (k,hit/n,rec/n), flush=True)
