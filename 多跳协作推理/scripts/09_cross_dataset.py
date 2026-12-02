
# -*- coding: utf-8 -*-
"""probe27: 跨数据集稳健性检查（wn18rr）。验证形态二结论不是 FB15k-237 特有。
wn18rr: 40943 实体 / 11 关系 / 86835 训练 / 3134 测试（层级结构，与 FB15k-237 很不同）
"""
import json, collections, random, statistics, sys
from pathlib import Path
ROOT = Path(r"D:\1\1myworkcode"); D = ROOT/"HFLSnF_KG_v5"/"data"/"wn18rr"

ent={}; rel={}
for i,line in enumerate(open(str(D/"entities.dict"),encoding="utf-8")):
    parts=line.split(); 
    if len(parts)>=2: ent[parts[1]]=int(parts[0])
for i,line in enumerate(open(str(D/"relations.dict"),encoding="utf-8")):
    parts=line.split()
    if len(parts)>=2: rel[parts[1]]=int(parts[0])
def load(name):
    out=[]
    for line in open(str(D/name),encoding="utf-8"):
        p=line.split()
        if len(p)==3: out.append((ent[p[0]], rel[p[1]], ent[p[2]]))
    return out
train=load("train.txt"); test=load("test.txt")
print("wn18rr entities=%d rels=%d train=%d test=%d" % (len(ent), len(rel), len(train), len(test)), flush=True)

out_e=collections.defaultdict(list); in_e=collections.defaultdict(list)
for h,r,t in train: out_e[h].append((r,t)); in_e[t].append((r,h))

def witnesses(A,X):
    ix=collections.defaultdict(list)
    for r2,b in in_e.get(X,()): ix[b].append(r2)
    W=[]
    for r1,b in out_e.get(A,()):
        if b in ix:
            for r2 in ix[b]: W.append((r1,b,r2))
    return W

def q(v):
    v=sorted(v); n=len(v)
    return {"n":n,"mean":round(sum(v)/n,2),"p50":v[n//2],"p90":v[int(n*0.9)],"max":v[-1]} if n else {}

# 度数
do=[len(v) for v in out_e.values()]; di=[len(v) for v in in_e.values()]
print("deg_out=%s" % json.dumps(q(do)), flush=True)
print("deg_in =%s" % json.dumps(q(di)), flush=True)

# 二跳见证
rng=random.Random(42); mid=[e for e in out_e if e in in_e]; Q=[]
while len(Q)<1000 and len(Q)<len(mid)*3:
    B=rng.choice(mid)
    if not in_e[B] or not out_e[B]: continue
    A=rng.choice(in_e[B])[1]; X=rng.choice(out_e[B])[1]
    if A!=X: Q.append((A,X))
WS=[witnesses(A,X) for A,X in Q]
sz=[len(w) for w in WS if w]
print("2hop_witness n_hit=%d/%d=%.4f size=%s unique=%.4f" % (len(sz), len(Q), len(sz)/len(Q), json.dumps(q(sz)), sum(1 for s in sz if s==1)/max(1,len(sz))), flush=True)

# 随机 (A,X) 选择性
pos=0; T=4000; nn=0
for _ in range(T):
    A=rng.choice(list(out_e)); X=rng.choice(list(in_e))
    w=witnesses(A,X)
    if w: pos+=1; nn+=len(w)
print("random_pair has_witness=%.4f" % (pos/T), flush=True)

# 形态一两跳答案集
def aset(A,r1,r2):
    S=set()
    for r,b in out_e.get(A,()):
        if r!=r1: continue
        for r2_,x in out_e.get(b,()):
            if r2_==r2: S.add(x)
    return S
# 取有路径的测试派生 query
Q2=[]
for h,r,t in test:
    got=None
    for r1,m in out_e.get(h,()):
        if m==t: continue
        for r2,t2 in out_e.get(m,()):
            if t2==t: got=(h,r1,m,r2,t); break
        if got: break
    if got: Q2.append(got)
    if len(Q2)>=300: break
S=[len(aset(h,r1,r2)) for h,r1,m,r2,t in Q2]
print("form1_paths_available=%d/%d  ans_set=%s  unique=%.4f" % (len(Q2), len(test), json.dumps(q(S)), sum(1 for s in S if s==1)/max(1,len(S))), flush=True)
