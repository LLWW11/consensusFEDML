
# -*- coding: utf-8 -*-
"""probe18: 形态二 (给定 A 和 X，求 (r1,B,r2) 见证) 的可行性度量。
W1 见证数分布 / 唯一性
W2 度数分布 deg_out(A), deg_in(X)
W3 参与客户端数与边缘组数
W4 通信字节（朴素 vs 优化）
W5 随机 (A,X) 的选择性（有见证的比例）——决定"否定证明"是否是主要负载
W6 基于真实调度表的可用性：每轮能恢复的见证比例
"""
import json, sys, random, collections, statistics, time
from pathlib import Path
ROOT = Path(r"D:\1\1myworkcode"); sys.path.insert(0, str(ROOT))
import torch
from HFLSnF_KG_v5.tasks.kge.data import load_fb15k237
from HFLSnF_KG_v5.tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local

ds = load_fb15k237(ROOT/"HFLSnF_KG_v5"/"data"/"FB15k-237")
train = ds.train_triples.tolist(); test = ds.test_triples.tolist()
NE = int(max(max(h,t) for h,r,t in train))+1
out_e = collections.defaultdict(list); in_e = collections.defaultdict(list)
for h,r,t in train:
    out_e[h].append((r,t)); in_e[t].append((r,h))
print("entities=%d rels=%d train=%d test=%d" % (NE, int(max(r for h,r,t in train))+1, len(train), len(test)), flush=True)

def q(v):
    v=sorted(v); n=len(v)
    if n==0: return None
    return {"n":n,"mean":round(sum(v)/n,2),"p50":v[n//2],"p90":v[int(n*0.9)],"p99":v[int(n*0.99)],"max":v[-1]}

def witnesses(A,X):
    W=[]
    inX=collections.defaultdict(list)
    for r2,b in in_e.get(X,()): inX[b].append(r2)
    for r1,b in out_e.get(A,()):
        if b in inX:
            for r2 in inX[b]: W.append((r1,b,r2))
    return W

# ---------- W5 随机 (A,X) 选择性 ----------
rng=random.Random(11); ents=[e for e in range(NE) if out_e.get(e) and in_e.get(e)]
pos=0; T=4000; nw=[]
for _ in range(T):
    A=rng.choice(ents); X=rng.choice(ents)
    W=witnesses(A,X)
    if W: pos+=1; nw.append(len(W))
print("W5 random_pairs N=%d has_witness=%.4f  witness_size_on_hit=%s" % (T, pos/T, json.dumps(q(nw) if nw else {})), flush=True)

# ---------- W1 测试派生的 (A,X) ----------
ts=test[:]; random.Random(42).shuffle(ts)
Q=[]
for h,r,t in ts:
    if len(Q)>=400: break
    got=None
    for r1,m in out_e.get(h,()):
        if m==t: continue
        for r2,t2 in out_e.get(m,()):
            if t2==t: got=(h,t); break
        if got: break
    if got: Q.append(got)
W_all=[witnesses(A,X) for A,X in Q]
sz=[len(w) for w in W_all]
print("W1 test_derived n=%d witness_count=%s unique(|W|=1)=%.4f empty=%.4f" % (len(Q), json.dumps(q(sz)), sum(1 for s in sz if s==1)/len(sz), sum(1 for s in sz if s==0)/len(sz)), flush=True)

# ---------- W2 度数 ----------
do=[len(out_e.get(A,())) for A,X in Q]; di=[len(in_e.get(X,())) for A,X in Q]
print("W2 deg_out(A)=%s" % json.dumps(q(do)), flush=True)
print("W2 deg_in(X) =%s" % json.dumps(q(di)), flush=True)
print("W2 sum       =%s" % json.dumps(q([a+b for a,b in zip(do,di)])), flush=True)
# hub: top1% 实体占训练三元组的比例
cnt=collections.Counter()
for h,r,t in train: cnt[h]+=1; cnt[t]+=1
tot=2*len(train); top=sorted(cnt.values(), reverse=True)
k=max(1,int(len(top)*0.01))
print("W2 hub_top1pct_entities_share=%.4f (n=%d)" % (sum(top[:k])/tot, k), flush=True)

# ---------- W3/W6 分区与调度 ----------
t0=time.time()
fed=partition_train_triples_by_semantic_domain_graph_local(ds, client_count=37, seed=42)
holder=collections.defaultdict(list)
for ci,part in enumerate(fed.partitions):
    for h,r,t in part.train_triples.tolist(): holder[(h,r,t)].append(ci)
print("W3 partition %.0fs" % (time.time()-t0), flush=True)

MATDIR=ROOT/"HFLSnF_KG_v5/results/graph_semantic/hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887"
sched=[]
with open(str(MATDIR/"dynamic_topology_schedule.jsonl"), "r", encoding="utf-8") as f:
    for line in f:
        line=line.strip()
        if line: sched.append(json.loads(line))
print("W6 rounds=%d keys=%s" % (len(sched), list(sched[0].keys())[:12]), flush=True)

def round_active(rec):
    act=set()
    gci=rec.get("group_contributing_client_indexes") or {}
    for g,v in (gci.items() if isinstance(gci,dict) else enumerate(gci)):
        act.update(v if isinstance(v,list) else [])
    if not act:
        for k in ("contributing_client_indexes","active_client_indexes","client_indexes"):
            if rec.get(k): act.update(rec[k])
    return act

acts=[round_active(r) for r in sched]
print("W6 active per round mean=%.2f min=%d max=%d" % (statistics.mean(len(a) for a in acts), min(len(a) for a in acts), max(len(a) for a in acts)), flush=True)

# 每条 query 所需客户端集合（两侧持有者）
need=[]
for A,X in Q:
    s=set()
    for r1,b in out_e.get(A,()): s.update(holder.get((A,r1,b),()))
    for r2,b in in_e.get(X,()): s.update(holder.get((b,r2,X),()))
    need.append(s)
print("W3 needed_clients=%s" % json.dumps(q([len(s) for s in need])), flush=True)

# W6: 每轮可恢复的见证比例（只用在线客户端的边）
sub=[]
for i in range(0,len(Q),4):
    A,X=Q[i]; W=witnesses(A,X); sub.append((A,X,W,need[i]))
print("W6 eval_subset n=%d" % len(sub), flush=True)

frac=[]; full=0; none=0
for act in acts[:60]:
    tot=0.0; cnt=0
    for A,X,W,nd in sub:
        if not W: continue
        # 只有两侧持有者都在线的见证才可达
        got=0
        for r1,b,r2 in W:
            h1=holder.get((A,r1,b),()); h2=holder.get((b,r2,X),())
            if h1 and h2 and all(c in act for c in h1) and all(c in act for c in h2): got+=1
        tot+=got/len(W); cnt+=1
    frac.append(tot/cnt)
print("W6 round_recoverable_frac mean=%.4f min=%.4f p10=%.4f" % (statistics.mean(frac), min(frac), sorted(frac)[len(frac)//10]), flush=True)

# 宽松版：只要"至少一个持有者在线"即认为可达（边缘可从任一持有者取边）
frac2=[]
for act in acts[:60]:
    tot=0.0; cnt=0
    for A,X,W,nd in sub:
        if not W: continue
        got=0
        for r1,b,r2 in W:
            h1=holder.get((A,r1,b),()); h2=holder.get((b,r2,X),())
            if any(c in act for c in h1) and any(c in act for c in h2): got+=1
        tot+=got/len(W); cnt+=1
    frac2.append(tot/cnt)
print("W6 round_recoverable_any_holder mean=%.4f min=%.4f" % (statistics.mean(frac2), min(frac2)), flush=True)

# ---------- W4 通信字节 ----------
# 朴素：两侧全部出/入边都上传
naive=sum((len(out_e.get(A,()))+len(in_e.get(X,())))*8 for A,X in Q)/len(Q)
# 优化：只传 (rel_id, entity_id) 各 6 字节，且只传与对方实体集合有交的（下推）
opt=naive*6/8
print("W4 bytes_per_query naive=%.0f optimized=%.0f" % (naive, opt), flush=True)
print("W4 baseline_full_emb_table_bytes=%d" % (NE*256*4), flush=True)
