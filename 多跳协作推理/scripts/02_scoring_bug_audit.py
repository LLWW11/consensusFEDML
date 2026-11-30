
# -*- coding: utf-8 -*-
"""probe16: 复核 probe8 的打分实现。若 probe8 用了 E + R[r] - E（= R[r] 广播，无头实体），
则其"逐跳召回"结论作废。这里用正确的打分重算，并做自检。"""
import json, sys, random, collections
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

# 自检：两种写法是否等价
h_, r_ = 7, 3
a = torch.linalg.vector_norm(E[h_] + R[r_] - E, ord=1, dim=1)
b = torch.linalg.vector_norm(R[r_].unsqueeze(0).expand(NE, -1) - E, ord=1, dim=1)
c = (E - (E[h_] + R[r_])).abs().sum(1)
print("SELFCHECK headless_vs_correct_maxdiff=%.4f  (0 = probe8 完全忽略了头实体)" % float((a-c).abs().max()), flush=True)

def rank_of(src, rel, tgt):
    d = (E - (E[src] + R[rel])).abs().sum(1)
    return int((d < d[tgt]).sum().item()) + 1

ts = ds.test_triples.tolist(); random.Random(42).shuffle(ts)
paths=[]
for h,r,t in ts:
    if len(paths)>=400: break
    got=None
    for r1,m in fwd.get(h,()):
        if (h,r1,m)==(h,r,t): continue
        for r2,t2 in fwd.get(m,()):
            if t2==t: got=(h,r1,m,r2,t); break
        if got: break
    if got: paths.append(got)
print("paths n=%d" % len(paths), flush=True)

KS=[1,3,10,50,100]
def rec(rows):
    hit={k:0 for k in KS}
    for s,r,t in rows:
        rk=rank_of(s,r,t)
        for k in KS:
            if rk<=k: hit[k]+=1
    return {k: round(v/len(rows),4) for k,v in hit.items()}

hop1=rec([(h,r1,m) for h,r1,m,r2,t in paths])
hop2=rec([(m,r2,t) for h,r1,m,r2,t in paths])
hop2_oracle=rec([(m,r2,t) for h,r1,m,r2,t in paths])
print("HOP1 %s" % json.dumps(hop1), flush=True)
print("HOP2 %s" % json.dumps(hop2), flush=True)

# 参照：同一批 query 的"直接一跳"基线（测试三元组本身 h,r -> t）
base=rec([(h,r,t) for h,r,t in ts[:400]])
print("BASELINE_1HOP_samepool %s" % json.dumps(base), flush=True)

# 端到端：预算 B 内，直接合成 vs 逐跳
def direct(h,r1,r2,B):
    return set(torch.topk((E - (E[h]+R[r1]+R[r2])).abs().sum(1), B, largest=False).indices.tolist())
for BUD in (10,50,100):
    got=0
    for h,r1,m,r2,t in paths: got += 1 if t in direct(h,r1,r2,BUD) else 0
    print("E2E_direct BUD=%d gold=%.4f" % (BUD, got/len(paths)), flush=True)

# 端到端：逐跳，第1跳用正确的 m（oracle），第2跳 top-k
for K in (10,50):
    got=0
    for h,r1,m,r2,t in paths:
        cand=set(torch.topk((E - (E[m]+R[r2])).abs().sum(1), K, largest=False).indices.tolist())
        got += 1 if t in cand else 0
    print("E2E_oracle_hop1 K=%d gold=%.4f" % (K, got/len(paths)), flush=True)
