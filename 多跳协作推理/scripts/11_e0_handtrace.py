# -*- coding: utf-8 -*-
"""11_e0_handtrace.py — E0：手算小图回归（离散事件引擎的正确性锚点）。

每个用例使用独立的极小拓扑，期望值全部可手算；任一不符即非零退出。
覆盖：C1 同窗口直达 / C2 跨组两跳拼接 / C3 多见证 / C4 无互补证据 /
      C5 见证去重 / C6 汇总超时（合流超时与回云超时）/ C7 缓存跨窗口（SnF 开与关）/
      C8 单窗口容量不足。
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "多跳协作推理"))

from mhcr.event.link import make_snapshot
from mhcr.event.engine import Engine
from mhcr.event.message import Batch
from mhcr.protocol import execute

CLOUD, LEFT, RELAY, RIGHT, JOIN = 0, 1, 2, 3, 4
TIME = [1, 4, 6]      # W0=[1,2) W1=[4,5) W2=[6,7)
DURATION = 1


class FakeGraph(object):
    """只为 EdgeStore.build_directory 提供客户端本地边。"""
    def __init__(self, edges=None):
        self.client_edges = edges or {}


def build(slots, edges=None, bytes_per_slot=65536, join_cost=1):
    snapshot = make_snapshot(num_nodes=6, time=TIME, duration=DURATION, slots=slots,
                             num_wave=2, bytes_per_slot=bytes_per_slot,
                             topology="E0")
    engine = Engine(snapshot, FakeGraph(edges), bytes_per_slot=bytes_per_slot,
                    max_hops=4, join_cost=join_cost, cloud_node=CLOUD)
    engine.attach({0: [LEFT], 1: [RELAY], 2: [RIGHT]},
                  node_of_client={LEFT: LEFT, RELAY: RELAY, RIGHT: RIGHT},
                  node_of_edge={0: LEFT, 1: RELAY, 2: RIGHT})
    return engine


results = []
def check(name, got, want, note=""):
    ok = (got == want)
    results.append({"case": name, "ok": bool(ok), "got": got, "want": want, "note": note})
    print("E0 %-4s %-26s got=%-24s want=%-24s %s"
          % ("PASS" if ok else "FAIL", name, got, want, note), flush=True)


# ---- C1 同窗口直达：0 --(W0)-- 1 ----
engine = build({(0, 1, 0): 2, (1, 0, 0): 2})
batch = Batch("C1", "probe", CLOUD, [(10, 200)], created_at=1)
check("C1 same_window_direct",
      engine.send(batch, CLOUD, LEFT, 1, snf=False, phase="C1"), 2,
      "W0=[1,2) 一槽释放于窗口末刻 2")

# ---- C7 跨窗口：1 --(W0)-- 2 --(W1)-- 4 ----
cross_slots = {(1, 2, 0): 2, (2, 1, 0): 2, (2, 4, 1): 2, (4, 2, 1): 2}
engine = build(cross_slots)
batch = Batch("C7", "probe", LEFT, [(10, 200)], created_at=1)
check("C7 snf_on_cross_window",
      engine.send(batch, LEFT, JOIN, 1, snf=True, phase="C7"), 5,
      "1->2 于 W0 末刻 2，2->4 于 W1 末刻 5")
engine = build(cross_slots)
check("C7 snf_off_cross_window",
      engine.send(batch, LEFT, JOIN, 1, snf=False, phase="C7"), None,
      "全路径必须落在 W0，中继不得保留批次")

# ---- C6 汇总超时（回云太晚）----
deadline_slots = dict(cross_slots)
deadline_slots[(4, 0, 2)] = 2
deadline_slots[(0, 4, 2)] = 2
engine = build(deadline_slots)
check("C6 deadline_too_early",
      engine.send(batch, LEFT, JOIN, 1, snf=True, phase="C6", deadline=4), None,
      "到达 5 > 截止 4")

# ---- C8 单窗口容量不足 ----
engine = build({(1, 2, 0): 1, (2, 1, 0): 1, (2, 4, 1): 1, (4, 2, 1): 1},
               bytes_per_slot=16)
big = Batch("C8", "probe", LEFT, [(10, 200), (11, 201), (12, 202)], created_at=1)
check("C8 capacity_short",
      engine.send(big, LEFT, JOIN, 1, snf=True, phase="C8"), None,
      "批次 24+8*3=48B 需 3 槽，链路只有 1 槽")

# ---- C2/C3/C5 跨组两跳：1 --(W0)-- 4 --(W0)-- 3，回云走 W2 ----
# 契约：一个批次必须**接收完成**才能转发，故相邻两跳不能占同一窗口。
# W0=[1,2)：云派发到两侧；W1=[4,5)：右侧证据 3 -> 1；W2=[6,7)：汇合点回云。
two_hop_slots = {
    (0, 1, 0): 2, (1, 0, 0): 2,
    (0, 3, 0): 2, (3, 0, 0): 2,
    (3, 1, 1): 2, (1, 3, 1): 2,
    (1, 0, 2): 2, (0, 1, 2): 2,
}
edges = {LEFT: [(100, 10, 200)], RIGHT: [(200, 11, 300)]}
query = {"qid": "Q1", "A": 100, "X": 300, "witnesses": [
    {"r1": 10, "B": 200, "r2": 11, "cL": LEFT, "cR": RIGHT, "gL": 0, "gR": 2},
    {"r1": 10, "B": 200, "r2": 11, "cL": LEFT, "cR": RIGHT, "gL": 0, "gR": 2},
]}
engine = build(two_hop_slots, edges)
res = execute(engine, query, release_time=1, deadline=20, cloud_node=CLOUD,
              active_clients={LEFT, RIGHT}, active_edges={0, 2}, snf=True, join_at="edge")
check("C2 cross_group_delivered", (res.delivered, res.failure), (1, None),
      "左右各一条候选在 B=200 连接成 1 条见证")
check("C3 delivered_at", res.complete_at, 7,
      "右侧证据 W1 末刻 5 到、合流 6、回云用 W2 释放于 7")
check("C5 duplicate_dedup", res.delivered, 1, "重复见证条目按 (r1,B,r2) 去重")

# ---- C4 无互补证据：右侧客户端不在线 ----
engine = build(two_hop_slots, edges)
res = execute(engine, {"qid": "Q2", "A": 100, "X": 300, "witnesses": [
    {"r1": 10, "B": 200, "r2": 11, "cL": LEFT, "cR": RIGHT, "gL": 0, "gR": 2}]},
    release_time=1, deadline=20, cloud_node=CLOUD, active_clients={LEFT},
    active_edges={0, 2}, snf=True)
check("C4 no_complementary", res.failure, "no_complementary_evidence",
      "只有左侧在线，没有可连接的右侧证据")

# ---- C6b 合流超时：右侧链路只在 W1 可用，合流时刻 5+1=6 > 截止 5 ----
late_slots = dict(two_hop_slots)
late_slots[(3, 1, 1)] = 2
engine = build(late_slots, edges)
res = execute(engine, {"qid": "Q3", "A": 100, "X": 300, "witnesses": [
    {"r1": 10, "B": 200, "r2": 11, "cL": LEFT, "cR": RIGHT, "gL": 0, "gR": 2}]},
    release_time=1, deadline=5, cloud_node=CLOUD, active_clients={LEFT, RIGHT},
    active_edges={0, 2}, snf=True)
check("C6b join_timeout", res.failure, "join_timeout",
      "右侧证据 W1 末刻 5 才到，合流 5+1=6 > 截止 5")

summary = {"cases": len(results), "passed": sum(1 for r in results if r["ok"]),
           "failed": sum(1 for r in results if not r["ok"]), "detail": results}
print("E0 SUMMARY " + json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
sys.exit(0 if summary["failed"] == 0 else 1)
