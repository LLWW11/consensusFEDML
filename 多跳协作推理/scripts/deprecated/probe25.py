
# -*- coding: utf-8 -*-
"""probe25: 形态二的协作协议端到端模拟（贴合 IoA 场景）。
协议：边缘协调者持有实体路由索引(entity -> client)，按需精确下发；客户端本地执行
一跳边枚举；边缘做 join；支持 witness 上限与早停。

度量：成功率、消息数、跳数、字节、以及"无见证"查询的否定证明代价。
对照：广播式（发给全部在线客户端）与中心化物化（云端存全图）。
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
snf={}; cbits=collections.defaultdict(set)
for ci,part in enumerate(fed.partitions):
    for h,r,t in part.train_triples.tolist():
        k=(int(h),int(r),int(t)); snf[k]=ci
        cbits[ci].add(k)
print("partition %.0fs" % (time.time()-t0), flush=True)

# 实体路由索引
route=collections.defaultdict(set)
for (h,r,t),c in snf.items(): route[h].add(c); route[t].add(c)
print("route_index_entities=%d avg_clients=%.2f max=%d  bytes=%d"
      % (len(route), statistics.mean(len(v) for v in route.values()), max(len(v) for v in route.values()), len(route)*8), flush=True)

sched=[json.loads(l) for l in open(str(ROOT/"HFLSnF_KG_v5/results/graph_semantic/hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887/dynamic_topology_schedule.jsonl"),encoding="utf-8") if l.strip()]
def active(rec):
    a=set(rec.get("active_client_indexes") or [])
    if not a:
        for g,v in (rec.get("group_contributing_client_indexes") or {}).items(): a.update(v)
    return a
ACTS=[active(r) for r in sched[:40]]
print("schedule rounds=%d active_mean=%.1f" % (len(ACTS), statistics.mean(len(a) for a in ACTS)), flush=True)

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

def witnesses(A,X):
    ix=collections.defaultdict(list)
    for r2,b in in_e.get(X,()): ix[b].append(r2)
    W=[]
    for r1,b in out_e.get(A,()):
        if b in ix:
            for r2 in ix[b]: W.append((r1,b,r2))
    return W
WS=[witnesses(A,X) for A,X in Q]

# ---- 精确路由协议 ----
def run_protocol(A, X, W, act, cap=None):
    """返回 (found, msgs, bytes, hops)"""
    need1={c for r1,b in out_e.get(A,()) for c in route.get(b,()) if c in act}   # A 侧：谁的 b 持有者
    got1=[]; msgs=0; byts=0
    for c in need1:
        msgs+=1
        rows=[(r1,b) for r1,b in out_e.get(A,()) if snf.get((A,r1,b))==c]
        got1.extend(rows); byts+=len(rows)*12
        if cap and len(got1)>=cap: break
    bset={b for r1,b in got1}
    need2={c for c in act if any(k in cbits[c] for b in bset for k in [(b,rr,X) for rr,_ in in_e.get(X,())])}
    got2=[]
    for c in need2:
        msgs+=1
        rows=[(b,r2) for b,r2 in in_e.get(X,()) if b in bset and snf.get((b,r2,X))==c]
        got2.extend(rows); byts+=len(rows)*12
    ix=collections.defaultdict(list)
    for b,r2 in got2: ix[b].append(r2)
    found=[(r1,b,r2) for r1,b in got1 if b in ix for r2 in ix[b]]
    return len(found), msgs, byts, 2

# 广播对照
def run_broadcast(A,X,act):
    msgs=len(act); byts=0; got1=[]
    for c in act:
        rows=[(r1,b) for r1,b in out_e.get(A,()) if snf.get((A,r1,b))==c]
        got1.extend(rows); byts+=len(rows)*12
    bset={b for r1,b in got1}
    got2=[]
    for c in act:
        rows=[(b,r2) for b,r2 in in_e.get(X,()) if b in bset and snf.get((b,r2,X))==c]
        got2.extend(rows); byts+=len(rows)*12
    ix=collections.defaultdict(list)
    for b,r2 in got2: ix[b].append(r2)
    return sum(1 for r1,b in got1 if b in ix for r2 in ix[b]), msgs, byts, 2

for name,fn in (("ROUTE",run_protocol),("BROADCAST",run_broadcast)):
    ok=0; mg=[]; by=[]; miss=0
    for act in ACTS[:20]:
        o=m=bb=0
        for (A,X),W in zip(Q,WS):
            if not W: continue
            f,ms,bt,hp=fn(A,X,W,act)
            if f>0: o+=1
            m+=ms; bb+=bt
        ok+=o/len(Q); mg.append(m); by.append(bb)
    print("%s: recover_rate=%.4f msgs_per_round=%.0f bytes_per_round=%.0f" % (name, ok/20, statistics.mean(mg), statistics.mean(by)), flush=True)

# 中心化对照
print("CENTRAL: msgs=0 bytes=0 (云端持有全图 %d 边)" % len(train), flush=True)

# 否定证明：A、X 无见证
rng=random.Random(9); neg=[]
while len(neg)<200:
    A=rng.choice(list(out_e)); X=rng.choice(list(in_e))
    if out_e.get(A) and in_e.get(X) and not witnesses(A,X): neg.append((A,X))
act=ACTS[0]
m1=0; b1=0
for A,X in neg:
    need1={c for r1,b in out_e.get(A,()) for c in route.get(b,()) if c in act}
    m1+=len(need1)+len(act&{c for b,rr in in_e.get(X,()) for c in route.get(b,())})
print("NEGATIVE_PROOF avg_msgs=%.1f" % (m1/len(neg)), flush=True)
