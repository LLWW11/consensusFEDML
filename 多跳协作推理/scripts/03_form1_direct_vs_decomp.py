
# -*- coding: utf-8 -*-
"""probe17: 修正后的最终裁定。
已确认：probe6 / probe8 的打分式 E + R[r] - E 忽略了头实体（等价于只按 R[r] 排序），结论作废。
本脚本用正确打分 (E - (E[h]+R[r])).abs().sum(1) 重做全部关键对比。
"""
import json, sys, random, time
from pathlib import Path
ROOT = Path(r"D:\1\1myworkcode"); sys.path.insert(0, str(ROOT))
import torch
from HFLSnF_KG_v5.tasks.kge.data import load_fb15k237

CK = ROOT/"HFLSnF_KG_v5/results/graph_semantic/hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887/model_best.pt"
sd = torch.load(str(CK), map_location="cpu")["model_state_dict"]
E = sd["entity_embeddings.weight"].float().contiguous()
R = sd["relation_embeddings.weight"].float().contiguous()
NE = E.shape[0]
ds = load_fb15k237(ROOT/"HFLSnF_KG_v5"/"data"/"FB15k-237")
fwd={}
for h,r,t in ds.train_triples.tolist(): fwd.setdefault(h,[]).append((r,t))

def dist_to(q): return (E - q).abs().sum(1)
def topk(q,k): return torch.topk(dist_to(q), min(k,NE), largest=False).indices

# ---- 1. 修正后的标准一跳 LP（原 probe6）----
test = ds.test_triples.tolist()[:400]
hit={1:0,3:0,10:0,50:0}
for h,r,t in test:
    d=dist_to(E[h]+R[r]); rk=int((d<d[t]).sum())+1
    for k in hit:
        if rk<=k: hit[k]+=1
print("LP_1HOP_corrected n=%d %s" % (len(test), json.dumps({k:round(v/len(test),4) for k,v in hit.items()})), flush=True)

# ---- 2. query 池 ----
ts=ds.test_triples.tolist(); random.Random(42).shuffle(ts)
Q=[]
for h,r,t in ts:
    if len(Q)>=400: break
    got=None
    for r1,m in fwd.get(h,()):
        if (h,r1,m)==(h,r,t): continue
        for r2,t2 in fwd.get(m,()):
            if t2==t: got=(h,r1,m,r2,t); break
        if got: break
    if got: Q.append(got)
print("Q n=%d" % len(Q), flush=True)

def aset(A,r1,r2):
    S=set()
    for r,b in fwd.get(A,()):
        if r!=r1: continue
        for r2_,x in fwd.get(b,()):
            if r2_==r2: S.add(x)
    return S
S={}
for A,r1,B,r2,X in Q: S[(A,r1,r2)]=aset(A,r1,r2)
sz=sorted(len(v) for v in S.values()); n=len(sz)
print("ans_size p50=%d p90=%d mean=%.1f  wellposed(|S|<=1)=%.4f (|S|<=5)=%.4f"
      % (sz[n//2], sz[int(n*0.9)], sum(sz)/n, sum(1 for s in sz if s<=1)/n, sum(1 for s in sz if s<=5)/n), flush=True)

# ---- 3. 等预算：直接合成 vs 逐跳分解 ----
def direct(A,r1,r2,B): return set(topk(E[A]+R[r1]+R[r2],B).tolist())
def decomp(A,r1,r2,k1,k2):
    out=set()
    for b in topk(E[A]+R[r1],k1).tolist(): out.update(topk(E[b]+R[r2],k2).tolist())
    return out

print("--- budget-matched (k1 x k2 = B) ---", flush=True)
for k1,k2 in [(3,3),(10,10),(3,30),(10,30),(1,50),(5,50),(10,50)]:
    B=k1*k2
    gd=gd2=0.0; rd=rd2=0.0; cnt=0
    for A,r1,Bm,r2,X in Q:
        Xs=S[(A,r1,r2)]
        if not Xs: continue
        D=direct(A,r1,r2,B); P=decomp(A,r1,r2,k1,k2)
        gd+=1 if X in D else 0; gd2+=1 if X in P else 0
        rd+=len(D&Xs)/len(Xs); rd2+=len(P&Xs)/len(Xs); cnt+=1
    print("B=%-5d(k1=%d,k2=%d) direct: gold=%.4f recall=%.4f | decomp: gold=%.4f recall=%.4f"
          % (B,k1,k2,gd/cnt,rd/cnt,gd2/cnt,rd2/cnt), flush=True)

# ---- 4. 良定义子集 ----
print("--- well-posed subset |S|<=5 ---", flush=True)
sub=[(A,r1,B,r2,X) for A,r1,B,r2,X in Q if 0<len(S[(A,r1,r2)])<=5]
for k1,k2 in [(1,10),(3,3),(10,10),(10,30)]:
    B=k1*k2; gd=gd2=0.0
    for A,r1,Bm,r2,X in sub:
        if X in direct(A,r1,r2,B): gd+=1
        if X in decomp(A,r1,r2,k1,k2): gd2+=1
    print("  n=%d k1=%d k2=%d direct_gold=%.4f decomp_gold=%.4f" % (len(sub),k1,k2,gd/len(sub),gd2/len(sub)), flush=True)

# ---- 5. 联邦 vs 中心化：验证 top-K 并集的恒等性 ----
print("--- federated losslessness ---", flush=True)
rng=random.Random(0); owner={e: rng.sample(range(37),1) for e in range(NE)}
rows={c:[] for c in range(37)}
for e,c in owner.items(): rows[c[0]].append(e)
rows={c:torch.tensor(sorted(v)) for c,v in rows.items() if v}
bad=0
for A,r1,Bm,r2,X in Q[:100]:
    q=E[A]+R[r1]
    G=set(topk(q,10).tolist()); U=set()
    for c,idxs in rows.items():
        d=(E[idxs]-q).abs().sum(1)
        kk=min(10,len(idxs))
        for i in torch.topk(d,kk,largest=False).indices.tolist(): U.add(idxs[i].item())
    if not G.issubset(U): bad+=1
print("single-copy partition: global_top10 subset_of union_local_top10 in %d/100 queries (bad=%d)" % (100-bad,bad), flush=True)
