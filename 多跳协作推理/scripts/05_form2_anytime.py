
# -*- coding: utf-8 -*-
"""probe19: 形态二补充度量。
X1 每条三元组的持有客户端数（验证 SnF 是否真的复制了边）
X2 anytime 曲线：按 B 的度数排序后，预算 b 内能恢复的见证比例
X3 否定证明的代价：A、X 无见证时，需要传多少边才能确定"无"
X4 边缘组层面的 join 宽度
"""
import json, sys, random, collections, statistics, time
from pathlib import Path
ROOT = Path(r"D:\1\1myworkcode"); sys.path.insert(0, str(ROOT))
from HFLSnF_KG_v5.tasks.kge.data import load_fb15k237
from HFLSnF_KG_v5.tasks.kge.graph_semantic_partition import partition_train_triples_by_semantic_domain_graph_local
import json as J

ds = load_fb15k237(ROOT/"HFLSnF_KG_v5"/"data"/"FB15k-237")
train = ds.train_triples.tolist(); test = ds.test_triples.tolist()
out_e=collections.defaultdict(list); in_e=collections.defaultdict(list)
for h,r,t in train: out_e[h].append((r,t)); in_e[t].append((r,h))

t0=time.time()
fed=partition_train_triples_by_semantic_domain_graph_local(ds, client_count=37, seed=42)
holder=collections.defaultdict(list)
for ci,part in enumerate(fed.partitions):
    for h,r,t in part.train_triples.tolist(): holder[(h,r,t)].append(ci)
print("partition %.0fs holder_triples=%d" % (time.time()-t0, len(holder)), flush=True)

# X1
hc=[len(v) for v in holder.values()]
print("X1 triple_holder_count mean=%.2f p50=%d p90=%d max=%d  (1 holder=%.4f)"
      % (sum(hc)/len(hc), sorted(hc)[len(hc)//2], sorted(hc)[int(len(hc)*0.9)], max(hc), sum(1 for v in hc if v==1)/len(hc)), flush=True)

def witnesses(A,X):
    W=[]; ix=collections.defaultdict(list)
    for r2,b in in_e.get(X,()): ix[b].append(r2)
    for r1,b in out_e.get(A,()):
        if b in ix:
            for r2 in ix[b]: W.append((r1,b,r2))
    return W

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

# X2 anytime：把中间实体按出度（=join 宽度）排序，看前 b 个中间实体覆盖多少见证
for b in (5,10,20,50,100):
    tot=0.0; full=0
    for A,X in Q:
        W=witnesses(A,X)
        if not W: continue
        # 候选中间实体：A 的出邻居 ∩ X 的入邻居，按 A 侧边数排序
        cand=[bb for _,bb in out_e.get(A,()) if bb in set(x[1] for x in in_e.get(X,()))]
        cand=sorted(set(cand), key=lambda e: len(out_e.get(e,())))
        keep=set(cand[:b])
        got=sum(1 for r1,bb,r2 in W if bb in keep)
        tot+=got/len(W); full+= 1 if got==len(W) else 0
    print("X2 budget_mid=%-4d witness_recall=%.4f fully_answered=%.4f" % (b, tot/len(Q), full/len(Q)), flush=True)

# X3 否定证明代价
rng=random.Random(5); ents=list(range(len(out_e)))
neg=[]
while len(neg)<200:
    A=rng.choice(ents); X=rng.choice(ents)
    if not out_e.get(A) or not in_e.get(X): continue
    if witnesses(A,X): continue
    neg.append((A,X))
cost_out=[len(out_e[A]) for A,X in neg]; cost_in=[len(in_e[X]) for A,X in neg]
print("X3 negative_proof out_edges=%s in_edges=%s" % (json.dumps({"p50":sorted(cost_out)[100],"p90":sorted(cost_out)[180],"mean":round(sum(cost_out)/200,1)}),
      json.dumps({"p50":sorted(cost_in)[100],"p90":sorted(cost_in)[180],"mean":round(sum(cost_in)/200,1)})), flush=True)

# 优化：只传 A 的邻居 ID 集合（不传关系），X 侧返回交集
sig=sum(len(out_e[A]) for A,X in neg)/200*4
print("X3 blob_filter_bytes=%.0f (A 侧发邻居ID集合)" % sig, flush=True)

# X4 边缘组层面 join 宽度
_p = ROOT/"HFLSnF_KG_v5/results/graph_semantic/hflsnf_kg_v5_graph_semantic_seed42_150round_cuda_20260824_133653_444887/dynamic_topology_schedule.jsonl"
sched = J.loads(open(str(_p), encoding="utf-8").readlines()[0])
gci = sched.get("group_contributing_client_indexes") or {}
print("X4 edge_groups=%d sizes=%s" % (len(gci), sorted(len(v) for v in gci.values())), flush=True)
