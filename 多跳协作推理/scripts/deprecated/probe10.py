
# -*- coding: utf-8 -*-
"""probe10: 形态一 (A, r1, r2 -> X) 主线可行性。
P1 答案集规模 / 空集率 / 中间见证 B 数 / 关系对可组合性
P2 等预算下 直接向量合成 vs 逐跳 top-k 分解；以及"第1跳给满分"的分解天花板
"""
import json, sys, random, time
from pathlib import Path
ROOT = Path(r"D:\1\1myworkcode"); sys.path.insert(0, str(ROOT))
import torch
from HFLSnF_KG_v5.tasks.kge.data import load_fb15k237

CK = ROOT/"HFLSnF_KG_v5/results/graph_semantic/hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887/model_best.pt"
o = torch.load(str(CK), map_location="cpu"); sd = o["model_state_dict"]
E = sd["entity_embeddings.weight"].float().contiguous()
R = sd["relation_embeddings.weight"].float().contiguous()
ds = load_fb15k237(ROOT/"HFLSnF_KG_v5"/"data"/"FB15k-237")
train = ds.train_triples.tolist(); test = ds.test_triples.tolist()
N = E.shape[0]; NR = R.shape[0]
print("E", tuple(E.shape), "R", tuple(R.shape), "train", len(train), "test", len(test), flush=True)

fwd = {}; bwd = {}; inR = {}; outR = {}
for h,r,t in train:
    fwd.setdefault(h, []).append((r,t)); bwd.setdefault(t, []).append((r,h))
    outR.setdefault(h, set()).add(r);   inR.setdefault(t, set()).add(r)

def aset_and_Bs(A, r1, r2):
    Xs=set(); Bs=[]
    for r,b in fwd.get(A, ()):
        if r!=r1 or b in Bs: continue
        Bs.append(b)
        for r2_,x in fwd.get(b, ()):
            if r2_==r2: Xs.add(x)
    return Xs, Bs

pairs=set()
for b in set(list(inR.keys())+list(outR.keys())):
    for r1 in inR.get(b, ()):
        for r2 in outR.get(b, ()): pairs.add((r1,r2))
print("COMPOSABLE_PAIRS %d / %d = %.4f" % (len(pairs), NR*NR, len(pairs)/(NR*NR)), flush=True)
plist=list(pairs)

def q(v):
    v=sorted(v)
    if not v: return None
    n=len(v); return {"n":n,"mean":round(sum(v)/n,2),"p50":v[n//2],"p90":v[int(n*0.9)],"max":v[-1]}

# ---------- P1a 随机 (A, r1, r2) 答案集分布 ----------
rng=random.Random(7); ents=list(range(N))
sizes=[]; bsz=[]; empty=0; selfloop=0; T=3000
t0=time.time()
for i in range(T):
    A=rng.choice(ents); r1,r2=rng.choice(plist)
    Xs,Bs=aset_and_Bs(A,r1,r2)
    if not Xs: empty+=1
    else:
        sizes.append(len(Xs)); bsz.append(len(Bs))
        if A in Xs: selfloop+=1
print("P1_random N=%d empty_frac=%.4f selfloop_in_ans=%.4f  ans_size=%s  B_count=%s  %.1fs"
      % (T, empty/T, selfloop/max(1,len(sizes)), json.dumps(q(sizes)), json.dumps(q(bsz)), time.time()-t0), flush=True)

# ---------- P1b 测试三元组派生的 2 跳 query ----------
rng2=random.Random(42); ts=test[:]; rng2.shuffle(ts)
S1=[]
for h,r,t in ts:
    if len(S1)>=250: break
    got=None
    for r1,m in fwd.get(h,()):
        for r2,t2 in fwd.get(m,()):
            if t2==t: got=(h,r1,m,r2,t); break
        if got: break
    if got: S1.append(got)
s1_sz=[]; s1_b=[]
for A,r1,B,r2,X in S1:
    Xs,Bs=aset_and_Bs(A,r1,r2); s1_sz.append(len(Xs)); s1_b.append(len(Bs))
print("P1_test n=%d ans_size=%s B_count=%s" % (len(S1), json.dumps(q(s1_sz)), json.dumps(q(s1_b))), flush=True)

# ---------- P1c 路径派生（保证非空） ----------
rng3=random.Random(99); S2=[]
while len(S2)<250:
    A=rng3.choice(ents); es=fwd.get(A,())
    if not es: continue
    r1,B=rng3.choice(es); es2=fwd.get(B,())
    if not es2: continue
    r2,X=rng3.choice(es2); S2.append((A,r1,B,r2,X))
s2_sz=[]
for A,r1,B,r2,X in S2:
    Xs,_=aset_and_Bs(A,r1,r2); s2_sz.append(len(Xs))
print("P1_path n=%d ans_size=%s" % (len(S2), json.dumps(q(s2_sz))), flush=True)

# ---------- P2 直接 vs 分解 ----------
def sc_direct(A,r1,r2):
    return torch.cdist((E[A]+R[r1]+R[r2]).unsqueeze(0), E, p=1).squeeze(0)
def sc_hop1(A,r1):
    return torch.cdist((E[A]+R[r1]).unsqueeze(0), E, p=1).squeeze(0)
def hop2_top(Bs,r2,K):
    c=E[torch.tensor(Bs)]+R[r2]
    d=torch.cdist(c,E,p=1)
    return torch.topk(d,K,dim=1,largest=False).indices

BUDGETS=[1,9,100]
def run(queries, tag):
    nd=0; out={}
    t0=time.time()
    for A,r1,B,r2,X in queries:
        Xs,Bs_true=aset_and_Bs(A,r1,r2)
        if not Xs: continue
        nd+=1
        sd_=sc_direct(A,r1,r2); order=torch.argsort(sd_).tolist()
        s1=sc_hop1(A,r1); btop10=torch.argsort(s1)[:10].tolist()
        for bud in BUDGETS:
            r=out.setdefault(str(bud), {"d_rec":0.0,"p_rec":0.0,"d_gold":0,"p_gold":0,"o_rec":0.0,"n":0})
            top=set(order[:bud])
            r["d_rec"]+=len(top&Xs)/len(Xs); r["d_gold"]+= 1 if X in top else 0
            K=int(round(bud**0.5))
            kk=max(1,min(K,10))
            pred=set()
            for row in hop2_top(btop10[:kk], r2, kk).tolist(): pred.update(row)
            r["p_rec"]+=len(pred&Xs)/len(Xs); r["p_gold"]+= 1 if X in pred else 0
            orc=set()
            for row in hop2_top(Bs_true[:40], r2, kk).tolist(): orc.update(row)
            r["o_rec"]+=len(orc&Xs)/len(Xs)
    res={}
    for bud,r in out.items():
        n=nd
        res[bud]={"direct_recall_all":round(r["d_rec"]/n,4),"decomp_recall_all":round(r["p_rec"]/n,4),
                  "oracle_hop1_recall_all":round(r["o_rec"]/n,4),
                  "direct_goldhit":round(r["d_gold"]/n,4),"decomp_goldhit":round(r["p_gold"]/n,4)}
    print("P2_%s n=%d %.1fs %s" % (tag, nd, time.time()-t0, json.dumps(res)), flush=True)
    return res

run(S1,"TEST")
run(S2,"PATH")

# ---------- P2d 直接法按答案集大小分桶 ----------
buck={"1":[0,0],"2-5":[0,0],"6-20":[0,0],">20":[0,0]}
for A,r1,B,r2,X in S1:
    Xs,_=aset_and_Bs(A,r1,r2)
    if not Xs: continue
    n=len(Xs)
    key="1" if n==1 else ("2-5" if n<=5 else ("6-20" if n<=20 else ">20"))
    top=set(torch.argsort(sc_direct(A,r1,r2))[:10].tolist())
    buck[key][0]+=1; buck[key][1]+= 1 if X in top else 0
print("P2_goldhit@10_by_anssize", json.dumps({k:{"n":v[0],"hit":round(v[1]/v[0],4)} for k,v in buck.items() if v[0]}), flush=True)
