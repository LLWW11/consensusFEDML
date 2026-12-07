# -*- coding: utf-8 -*-
"""把一条查询在 parallel 模式下的完整事件时间轴打印出来。"""
import sys, json, heapq, math
from pathlib import Path
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
TEST = HERE.parent / "Test"
sys.path.insert(0, str(TEST))
sys.path.insert(0, str(HERE.parent.parent))

from network import Snapshot
from protocol import Replay


class Traced(Replay):
    """记录每一次事件调度与每一次发送。"""

    def __init__(self, *a, **k):
        Replay.__init__(self, *a, **k)
        self.log = []

    def event(self, at, action, *args):
        if at is not None:
            heapq.heappush(self.events, (at, next(self.sequence), action, args))

    def transmit(self, state, source, target, at, size, kind):
        arrival = Replay.transmit(self, state, source, target, at, size, kind)
        self.log.append((float(at), kind, int(source), int(target), int(size),
                         None if arrival is None else float(arrival)))
        return arrival


def build_directories():
    try:
        from workload import prepare, construct
        dataset, owner, directories, out, into, schedule, metadata, config = prepare()
        queries, _ = construct(dataset, out, into)
        q = queries[80]
        nodes = {c: int(n) for n, c in metadata["physical_to_python_client"].items()}
        return directories, nodes, int(metadata["cloud_node_id"]), q.endpoints, q.truth, "real"
    except Exception as exc:
        print("real shards unavailable (%s: %s) -> synthetic fixture" % (type(exc).__name__, str(exc)[:90]), flush=True)
        directories = [
            {10: {5: [(200, 30), (201, 31)], 9: [(202, 32)], 3: [(203, 33), (204, 34)]}},
            {11: {7: [(200, 40)], 9: [(203, 41)], 2: [(205, 42)]}},
        ]
        nodes = {i: i + 1 for i in range(0, 12)}
        return directories, nodes, 18, (10, 11), {(30, 200, 40), (33, 202, 42)}, "synthetic"


dirs, nodes, cloud, endpoints, truth, source = build_directories()
print("SOURCE=%s endpoints=%s gold=%d" % (source, endpoints, len(truth)), flush=True)

raw = json.loads((TEST / "metro_windows.json").read_text(encoding="utf-8"))
record = raw["snapshots"][0]
trace = Snapshot(record)
print("snapshot round=%s seed=%s horizon=%s directed_edges=%d"
      % (trace.round, trace.seed, trace.horizon, trace.graph.number_of_edges()), flush=True)

rate, fraction, budget = 36, 0.55, 360000
release = trace.horizon * 0.10
deadline = min(trace.horizon, release + fraction * trace.horizon)
print("release=%.2f deadline=%.2f window=%.2f" % (release, deadline, deadline - release), flush=True)

hubs = [7, 8, 9, 12, 20, 27]
replay = Traced(trace, rate, True, budget, dirs, nodes, cloud, hubs, "parallel")
states = replay.run([(endpoints, release, deadline)])
state = states[0]

print("", flush=True)
print("== timeline ==", flush=True)
for at, kind, src, dst, size, arrival in sorted(replay.log, key=lambda x: (x[0], x[1])):
    tail = ("arrives %.2f (flight %.2f)" % (arrival, arrival - at)) if arrival is not None else "FAILED"
    print("t=%8.2f  %-12s %2d -> %-2d  %6dB  %s" % (at, kind, src, dst, size, tail), flush=True)

print("", flush=True)
print("== outcome ==", flush=True)
print("hub=%s first=%s" % (state["hub"], state["first"]), flush=True)
print("received=%s" % sorted(state["received"]), flush=True)
print("gold    =%s" % sorted(truth), flush=True)
print("complete_at=%s first_result=%s last_data=%s"
      % (state["complete"], state["first_result"], state["last_data"]), flush=True)
print("failures=%s" % json.dumps(state["failures"], sort_keys=True), flush=True)
tr = replay.transport
print("messages=%d hops=%d hop_bytes=%d budget=%d usage=%.1f%%"
      % (tr.messages, tr.hops, tr.hop_bytes, budget, 100.0 * tr.hop_bytes / budget), flush=True)
print("bytes_by_kind=%s" % json.dumps(dict(tr.kinds), sort_keys=True), flush=True)
print("waiting_hops=%d window_fail=%d budget_fail=%d" % (tr.waiting_hops, tr.failed, tr.budget_failed), flush=True)