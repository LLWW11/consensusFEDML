
# -*- coding: utf-8 -*-
"""probe14: 形态一最终裁定。
V1 答案集规模分布：多少 query 是"良定义"的（|S| 小）
V2 良定义子集上的精度（直接合成 vs 逐跳分解，等预算）
V3 recall-vs-budget 曲线（把任务定义成"预算内尽量多返回正确答案"）
V4 联邦 local-top-k 的真实代价（同一条 query，全局 top-K vs 各客户端 local top-k 并集）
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
fwd = {}
for h,r,t in ds.train_triples.tolist(): fwd.setdefault(h,[]).append((r,t))

def aset(A,r1,r2):
    S=set()
    for r,b in fwd.get(A,()):
        if r!=r1: continue
        for r2_,x in fwd.get(b,()):
            if r2_==r2: S.add(x)
    return S

# ---- 构造 query ----
ts = ds.test_triples.tolist(); random.Random(42).shuffle(ts)
Q=[]
for h,r,t in ts:
    if len(Q)>=600: break
    got=None
    for r1,m in fwd.get(h,()):
        for r2,t2 in fwd.get(m,()):
            if t2==t: got=(h,r1,m,r2,t); break
        if got: break
    if got: Q.append(got)
print("n_query %d / 20466 test = %.4f" % (len(Q), len(Q)/20466), flush=True)

t0=time.time()
S = {}
for A,r1,B,r2,X in Q: S[(A,r1,r2)] = aset(A,r1,r2)
sizes = sorted(len(v) for v in S.values())
n=len(sizes)
def pct(p): return sizes[min(n-1,int(n*p))]
print("V1 ans_size mean=%.1f p10=%d p50=%d p90=%d max=%d  (%.0fs)" % (sum(sizes)/n, pct(0.1), pct(0.5), pct(0.9), sizes[-1], time.time()-t0), flush=True)
for th in (1,2,5,10,20,50,100):
    c=sum(1 for s in sizes if s<=th)
    print("V1 le_%d: %d/%d = %.4f" % (th, c, n, c/n), flush=True)

def direct(A,r1,r2,B): return torch.topk(torch.cdist((E[A]+R[r1]+R[r2]).unsqueeze(0),E,p=1).squeeze(0),min(B,NE),largest=False).indices
def h1(A,r1,K): return torch.topk(torch.cdist((E[A]+R[r1]).unsqueeze(0),E,p=1).squeeze(0),min(K,NE),largest=False).indices
def h2(Bs,r2,K): return torch.topk(torch.cdist(E[Bs]+R[r2],E,p=1),min(K,NE),dim=1,largest=False).indices

# ---- V3 recall vs budget（全 query） ----
for BUD in (1,3,10,30,100,300):
    tot=0.0; gh=0; cnt=0
    for A,r1,B,r2,X in Q:
        Xs=S[(A,r1,r2)]
        if not Xs: continue
        d=set(direct(A,r1,r2,BUD).tolist())
        tot+=len(d&Xs)/len(Xs); gh+= 1 if X in d else 0; cnt+=1
    print("V3 BUD=%-4d recall_all=%.4f goldhit=%.4f n=%d" % (BUD, tot/cnt, gh/cnt, cnt), flush=True)

# ---- V2 良定义子集 ----
for LIM in (1,5,10):
    sub=[(A,r1,B,r2,X) for A,r1,B,r2,X in Q if len(S[(A,r1,r2)])<=LIM]
    if not sub: continue
    for BUD in (10,50):
        dhh=0; phh=0
        for A,r1,B,r2,X in sub:
            Xs=S[(A,r1,r2)]
            d=set(direct(A,r1,r2,BUD).tolist())
            k=1; pred=set()
            while len(pred)<BUD and k<=40:
                Bs=h1(A,r1,k); pred=set()
                for row in h2(Bs,r2,max(1,BUD//k)).tolist(): pred.update(row)
                k+=1
            pred=set(list(pred)[:BUD])
            dhh+= 1 if X in d else 0; phh+= 1 if X in pred else 0
        print("V2 |S|<=%-3d BUD=%-3d n=%-4d direct_gold=%.4f decomp_gold=%.4f" % (LIM,BUD,len(sub),dhh/len(sub),phh/len(sub)), flush=True)

# ---- V4 联邦代价 ----
t0=time.time()
fed = partition_train_triples_by_semantic_domain_graph_local(ds, client_count=37, seed=42)
owner=collections.defaultdict(list)
for ci,part in enumerate(fed.partitions):
    ents=set()
    for h,r,t in part.train_triples.tolist(): ents.add(h); ents.add(t)
    for e in ents: owner[e].append(ci)
owned=collections.defaultdict(list)
for e,cs in owner.items():
    for c in cs: owned[c].append(e)
owned={c:torch.tensor(sorted(v)) for c,v in owned.items()}
print("V4 partition %.0fs clients=%d avg_rows=%.0f bytes_full_table=%d" % (time.time()-t0, len(owned), sum(len(v) for v in owned.values())/len(owned), NE*256*4), flush=True)

def fed_union(qv,k):
    u={}
    for c,idxs in owned.items():
        d=torch.cdist(qv.unsqueeze(0),E[idxs],p=1).squeeze(0)
        kk=min(k,len(idxs)); v,i=torch.topk(d,kk,largest=False)
        for dd,ii in zip(v.tolist(),i.tolist()): u[idxs[ii].item()]=dd
    return u

for K in (10,50):
    cov=0.0; cnt=0
    for A,r1,B,r2,X in Q[:150]:
        qv=E[A]+R[r1]
        G=set(torch.topk(torch.cdist(qv.unsqueeze(0),E,p=1).squeeze(0),K,largest=False).indices.tolist())
        U=set(fed_union(qv,K).keys())
        cov+=len(G&U)/len(G); cnt+=1
    print("V4 K=%-3d local_topk_coverage=%.4f  up_bytes=37*%d*8=%d" % (K,cov/cnt,K,37*K*8), flush=True)
