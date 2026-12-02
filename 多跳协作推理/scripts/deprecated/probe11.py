
# -*- coding: utf-8 -*-
"""probe11: 公平预算下的 直接合成 vs 逐跳分解。保证两者返回的候选集合大小相同。"""
import json, sys, random, time
from pathlib import Path
ROOT = Path(r"D:\1\1myworkcode"); sys.path.insert(0, str(ROOT))
import torch
from HFLSnF_KG_v5.tasks.kge.data import load_fb15k237

CK = ROOT/"HFLSnF_KG_v5/results/graph_semantic/hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887/model_best.pt"
sd = torch.load(str(CK), map_location="cpu")["model_state_dict"]
E = sd["entity_embeddings.weight"].float().contiguous()
R = sd["relation_embeddings.weight"].float().contiguous()
ds = load_fb15k237(ROOT/"HFLSnF_KG_v5"/"data"/"FB15k-237")
fwd={}
for h,r,t in ds.train_triples.tolist(): fwd.setdefault(h,[]).append((r,t))

def aset(A,r1,r2):
    S=set()
    for r,b in fwd.get(A,()):
        if r!=r1: continue
        for r2_,x in fwd.get(b,()):
            if r2_==r2: S.add(x)
    return S

rng=random.Random(99); ents=list(range(E.shape[0])); Q=[]
while len(Q)<200:
    A=rng.choice(ents); e=fwd.get(A,())
    if not e: continue
    r1,B=rng.choice(e); e2=fwd.get(B,())
    if not e2: continue
    r2,X=rng.choice(e2); Q.append((A,r1,r2,X))

def direct(A,r1,r2,B): return torch.topk(torch.cdist((E[A]+R[r1]+R[r2]).unsqueeze(0),E,p=1).squeeze(0),B,largest=False).indices.tolist()
def hop1(A,r1,K): return torch.topk(torch.cdist((E[A]+R[r1]).unsqueeze(0),E,p=1).squeeze(0),K,largest=False).indices
def hop2(Bs,r2,K): return torch.topk(torch.cdist(E[Bs]+R[r2],E,p=1),K,dim=1,largest=False).indices

for BUD in (10,30,100):
    dr=dg=0.0; pr=pg=0.0; un=0; n=0
    t0=time.time()
    for A,r1,r2,X in Q:
        Xs=aset(A,r1,r2)
        if not Xs: continue
        n+=1
        d=set(direct(A,r1,r2,BUD)); dr+=len(d&Xs)/len(Xs); dg+= 1 if X in d else 0
        # 公平预算：逐步放大 k，直到并集 >= BUD
        k=1; pred=set()
        while len(pred)<BUD and k<=60:
            Bs=hop1(A,r1,k); pred=set()
            for row in hop2(Bs,r2,max(1,BUD//k)).tolist(): pred.update(row)
            k+=1
        if len(pred)>BUD: pred=set(list(pred)[:BUD])
        un+=len(pred); pr+=len(pred&Xs)/len(Xs); pg+= 1 if X in pred else 0
    print("BUD=%d n=%d direct_rec=%.4f direct_gold=%.4f | decomp_rec=%.4f decomp_gold=%.4f | avg_uniq=%.0f %.1fs"
          % (BUD,n,dr/n,dg/n,pr/n,pg/n,un/n,time.time()-t0), flush=True)
