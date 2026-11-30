
# -*- coding: utf-8 -*-
"""probe20: 边缘承载的关键事实。
E1 每条训练边的持有客户端数（已验证=1，这里复核并看分布）
E2 一条二跳查询的两条边是否同客户端（共置率）
E3 两跳需要几个不同客户端 / 几个边缘组
E4 边缘组映射（从 schedule 取 group -> clients）
E5 对比：形态一用嵌入不需要任何边（云端有全表）——量化"局部性约束"是否真实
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
print("E1 rechecking holder counts via full partition...", flush=True)

t0=time.time()
fed=partition_train_triples_by_semantic_domain_graph_local(ds, client_count=37, seed=42)
holder={}
for ci,part in enumerate(fed.partitions):
    for h,r,t in part.train_triples.tolist(): holder[(int(h),int(r),int(t))]=ci
print("E1 edges=%d unique=%d partitioned=%.0fs" % (len(train), len(holder), time.time()-t0), flush=True)

# E4 组映射
sched=[json.loads(l) for l in open(str(ROOT/"HFLSnF_KG_v5/results/graph_semantic/hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887/dynamic_topology_schedule.jsonl"),encoding="utf-8") if l.strip()]
r0=sched[0]
print("E4 keys:", list(r0.keys()), flush=True)
gci=r0.get("group_contributing_client_indexes")
print("E4 gci type:", type(gci).__name__, "sample:", str(gci)[:300], flush=True)
edge_ids=r0.get("edge_node_ids")
print("E4 edge_node_ids:", str(edge_ids)[:200], flush=True)

# 构造 group -> clients
g2c={}
if isinstance(gci, dict):
    for g,v in gci.items(): g2c[int(g)]=set(v)
elif isinstance(gci, list):
    if gci and isinstance(gci[0], list):
        g2c={i:set(v) for i,v in enumerate(gci)}
    else:
        for ci,c in enumerate(gci): g2c.setdefault(int(c),set()).add(ci)
print("E4 groups=%d sizes=%s" % (len(g2c), sorted(len(v) for v in g2c.values())), flush=True)
c2g={c:g for g,cs in g2c.items() for c in cs}
print("E4 clients_mapped=%d" % len(c2g), flush=True)

# E2/E3
ts=test[:]; random.Random(42).shuffle(ts)
Q=[]
for h,r,t in ts:
    if len(Q)>=400: break
    got=None
    for r1,m in out_e.get(h,()):
        if m==t: continue
        for r2,t2 in out_e.get(m,()):
            if t2==t: got=(h,t,r1,m,r2); break
        if got: break
    if got: Q.append(got)

same=0; ncl=[]; ngrp=[]; missing=0; nosg=0
for h,X,r1,m,r2 in Q:
    c1=holder.get((h,r1,m)); c2=holder.get((m,r2,X))
    if c1 is None or c2 is None: missing+=1; continue
    if c1==c2: same+=1
    cs={c1,c2}; ncl.append(len(cs))
    gs={c2g.get(c1), c2g.get(c2)}
    if None in gs: nosg+=1; continue
    ngrp.append(len(gs))
print("E2 same_client_frac=%.4f (missing=%d)" % (same/len(Q), missing), flush=True)
def q(v):
    v=sorted(v); n=len(v); return {"n":n,"mean":round(sum(v)/n,2),"p50":v[n//2],"p90":v[int(n*0.9)],"max":v[-1]}
print("E3 clients_needed=%s" % json.dumps(q(ncl)), flush=True)
print("E3 groups_needed =%s (unmapped=%d)" % (json.dumps(q(ngrp)), nosg), flush=True)

# E5 形态一 vs 形态二 的局部性
print("E5 form1_answer_source = 全局嵌入表 (云端已持有, %d bytes); 不需要任何边" % (14505*256*4), flush=True)
print("E5 form2_answer_source = 必须现场取 (A,r1,*) 与 (*,r2,X) 的边；每条边只存在于 1 个客户端", flush=True)
