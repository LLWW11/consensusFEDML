
# -*- coding: utf-8 -*-
"""probe26(修正版): 形态二协作协议端到端模拟。
probe25 的 bug: need1 用 route[b]（持有中间实体 b 的客户端）而非边的持有者 snf[(A,r1,b)]，导致永远取不到边。
本版预建 per-client 边索引，O(1) 路由。
"""
import json, sys, collections, random, statistics, time
from pathlib import Path
ROOT = Path(r"D:\1\1myworkcode"); sys.path.insert(0, str(ROOT))
from HFLSnF_KG_v5.tasks.kge.data import load_fb15k237
from HFLSnF_KG_v5.tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local

ds = load_fb15k237(ROOT/"HFLSnF_KG_v5"/"data"/"FB15k-237")
train=ds.train_triples.tolist(); test=ds.test_triples.tolist()
out_e=collections.defaultdict(list); in_e=collections.defaultdict(list)
for h,r,t in train: out_e[h].append((r,t)); in_e[t].append((r,h))

t0=time.time()
fed=partition_train_triples_by_semantic_domain_graph_local(ds, client_count=37, seed=42)
edge_owner={}                       # (h,r,t) -> client
by_h=collections.defaultdict(list)  # (h,r) -> [(t,c)]
by_t=collections.defaultdict(list)  # (t,r) -> [(h,c)]
for ci,part in enumerate(fed.partitions):
    for h,r,t in part.train_triples.tolist():
        k=(int(h),int(r),int(t)); edge_owner[k]=ci
        by_h[(int(h),int(r))].append((int(t),ci))
        by_t[(int(t),int(r))].append((int(h),ci))
print("partition %.0fs edges=%d" % (time.time()-t0, len(edge_owner)), flush=True)

sched=[json.loads(l) for l in open(str(ROOT/"HFLSnF_KG_v5/results/graph_semantic/hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887/dynamic_topology_schedule.jsonl"),encoding="utf-8") if l.strip()]
def active(rec):
    a=set(rec.get("active_client_indexes") or [])
    if not a:
        for g,v in (rec.get("group_contributing_client_indexes") or {}).items(): a.update(v)
    return a
ACTS=[active(r) for r in sched[:40]]
print("rounds=%d active_mean=%.1f min=%d" % (len(ACTS), statistics.mean(len(a) for a in ACTS), min(len(a) for a in ACTS)), flush=True)

ts=test[:]; random.Random(42).shuffle(ts)
Q=[]
for h,r,t in ts:
    if len(Q)>=300: break
    got=None
    for r1,m in out_e.get(h,()):
        if m==t: continue
        for r2,t2 in out_e.get(m,()):
            if t2==t: got=(h,t); break
        if got: break
    if got: Q.append(got)
print("Q=%d" % len(Q), flush=True)

def witnesses(A,X):
    ix=collections.defaultdict(list)
    for r2,b in in_e.get(X,()): ix[b].append(r2)
    W=[]
    for r1,b in out_e.get(A,()):
        if b in ix:
            for r2 in ix[b]: W.append((r1,b,r2))
    return W
WS=[witnesses(A,X) for A,X in Q]

def route_protocol(A,X,act):
    """沿 A 的出边、X 的入边做精确路由。返回 (found, msgs, bytes)"""
    msgs=0; byts=0; got1=[]
    for r in {r for r,_ in out_e.get(A,())}:
        for b,c in by_h.get((A,r),()):
            if c in act: got1.append((r,b,c))
    msgs=len({c for _,_,c in got1}); byts+=len(got1)*12
    bset={b for _,b,_ in got1}
    got2=[]
    for r in {r for r,_ in in_e.get(X,())}:
        for h,c in by_t.get((X,r),()):
            if h in bset and c in act: got2.append((h,r,c))
    msgs+=len({c for _,_,c in got2}); byts+=len(got2)*12
    ix=collections.defaultdict(list)
    for b,r,_ in got2: ix[b].append(r)
    found=[(r1,b,r2) for r1,b,_ in got1 if b in ix for r2 in ix[b]]
    return len(found), msgs, byts

def broadcast(A,X,act):
    msgs=len(act); byts=0; got1=[]
    for r in {r for r,_ in out_e.get(A,())}:
        for b,c in by_h.get((A,r),()):
            if c in act: got1.append((r,b,c))
    byts+=len(got1)*12
    bset={b for _,b,_ in got1}; got2=[]
    for r in {r for r,_ in in_e.get(X,())}:
        for h,c in by_t.get((X,r),()):
            if h in bset and c in act: got2.append((h,r,c))
    byts+=len(got2)*12
    ix=collections.defaultdict(list)
    for b,r,_ in got2: ix[b].append(r)
    return sum(1 for r1,b,_ in got1 if b in ix for r2 in ix[b]), msgs, byts

for name in ("ROUTE","BROADCAST"):
    fn=route_protocol if name=="ROUTE" else broadcast
    ok=0; mg=[]; by=[]
    for act in ACTS[:15]:
        o=0; m=0; bb=0
        for (A,X),W in zip(Q,WS):
            f,ms,bt=fn(A,X,act)
            if f>0: o+=1
            m+=ms; bb+=bt
        ok+=o/len(Q); mg.append(m); by.append(bb)
    print("%s recover=%.4f msgs/round=%.0f bytes/round=%.0f" % (name, ok/15, statistics.mean(mg), statistics.mean(by)), flush=True)

# 全在线时的理论上界
act_all=set(range(37))
ok=sum(1 for (A,X),W in zip(Q,WS) if W)
print("ALL_ACTIVE recover=%.4f" % (ok/len(Q)), flush=True)

# 单查询粒度
ms=[]; bts=[]; hops=[]
for (A,X),W in zip(Q,WS):
    f,m,b=route_protocol(A,X,ACTS[0]); ms.append(m); bts.append(b)
print("PER_QUERY msgs mean=%.2f p50=%d p90=%d max=%d | bytes mean=%.0f p90=%d" % (statistics.mean(ms), sorted(ms)[len(ms)//2], sorted(ms)[int(len(ms)*0.9)], max(ms), statistics.mean(bts), sorted(bts)[int(len(bts)*0.9)]), flush=True)
print("CENTRAL msgs=1 bytes=0(source=cloud-held graph)" , flush=True)

# 否定证明
rng=random.Random(9); neg=[]
while len(neg)<200:
    A=rng.choice(list(out_e)); X=rng.choice(list(in_e))
    if out_e.get(A) and in_e.get(X) and not witnesses(A,X): neg.append((A,X))
nm=[]; nb=[]
for A,X in neg:
    f,m,b=route_protocol(A,X,ACTS[0]); nm.append(m); nb.append(b)
print("NEGATIVE_PROOF msgs mean=%.2f bytes mean=%.0f" % (statistics.mean(nm), statistics.mean(nb)), flush=True)
