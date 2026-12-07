"""驱动真实冻结打分和 Metro 投递共用的一跳补边协议。"""

import math
import random
from pathlib import Path
from statistics import mean

import torch

from run import save
from completion import cases, load_model
from network import Snapshot
from protocol import Replay
from workload import HERE, prepare, read_json


class Scorer:
    """用冻结模型在给定头尾实体对上返回前三个候选关系。"""

    def __init__(self, model, directories):
        """预计算关系旋转并初始化跨轨迹可复用的分数缓存。"""
        self.model, self.directories = model, directories
        self.ids = torch.arange(model.num_relations)
        self.rotations = model.rotations(self.ids)
        self.cache = {}

    @torch.inference_mode()
    def score(self, head, tail, client):
        """只过滤执行客户端本地已有的事实，并按距离与编号排序。"""
        key = head, tail, client
        if key not in self.cache:
            d = self.model.distances(self.model.entities(torch.tensor(head)) * self.rotations,
                                     self.model.entities(torch.tensor(tail)))
            for b, relation in self.directories[0].get(head, {}).get(client, ()):
                if b == tail:
                    d[relation] = math.inf
            self.cache[key] = tuple(r for r in torch.argsort(d, stable=True)[:3].tolist()
                                    if math.isfinite(d[r]))
        return self.cache[key]


class CompletionReplay(Replay):
    """先分布式检索已知侧，再由指派客户端对收到的 B 做冻结一跳评分。"""

    def __init__(self, trace, rate, budget, directories, nodes, cloud, hub, workloads, scorer):
        """设置补边候选预算和按端点目录选出的模型服务客户端。"""
        super().__init__(trace, rate, True, budget, directories, nodes, cloud, [hub], "completion")
        self.workloads, self.scorer = workloads, scorer
        self.providers = []
        self.fallbacks = 0
        for a, x, known_side, _ in workloads:
            endpoint = x if known_side == 0 else a
            holders = directories[1 - known_side].get(endpoint, {})
            if holders:
                provider = min(holders, key=lambda client: (-len(holders[client]), client))
            else:
                self.fallbacks += 1
                provider = sorted(nodes)[endpoint % len(nodes)]
            self.providers.append(provider)

    def tables_for(self, index, endpoints):
        """已知侧使用真实分片，补边侧只给选中的模型客户端派发。"""
        tables = super().tables_for(index, endpoints)
        missing = 1 - self.workloads[index][2]
        tables[missing] = {self.providers[index]: ()}
        return tables

    def choose(self, state, release, deadline):
        """先查已知侧，保持各轨迹的模型服务规则一致。"""
        return self.hubs[0], self.workloads[state["index"]][2]

    def downstream_middles(self, state, middle_ids):
        """按实际到达批次送出最多 16 个不同的中间实体。"""
        used = state.setdefault("chosen", set())
        mids = sorted(middle_ids)[:max(0, 16 - len(used))]
        used.update(mids)
        return frozenset(mids)

    def read_records(self, state, direction, client, keep):
        """已知侧返回事实，另一侧只对实际收到的候选执行推理。"""
        if direction == state["first"]:
            return super().read_records(state, direction, client, keep)
        a, x = state["endpoints"]
        predictions = []
        for b in sorted(keep):
            state.setdefault("scored", set()).add(b)
            head, tail = (a, b) if direction == 0 else (b, x)
            for r in self.scorer.score(head, tail, client):
                predictions.append((b, r))
        state.setdefault("proposed", set()).update(predictions)
        return predictions


def measure(replay, workloads, releases, horizon, fraction):
    """逐题核对真实留出边是否被评分、提名以及按时交付。"""
    requests = [((a, x), at, min(horizon, at + fraction * horizon))
                for (a, x, _, _), at in zip(workloads, releases)]
    rows = []
    for (a, x, side, gold), state in zip(workloads, replay.run(requests)):
        middle = gold[0] if side == 0 else gold[2]
        relation = gold[1]
        delivered = any(b == middle and (r2 if side == 0 else r1) == relation
                        for r1, b, r2 in state["received"])
        rows.append({"ends": [a, x], "test_edge": gold, "scored": middle in state.get("scored", ()),
                     "proposed": (middle, relation) in state.get("proposed", ()),
                     "delivered": delivered, "failure": state["failures"],
                     "candidate_paths_delivered": len(state["received"])})
    assert all(not row["delivered"] or row["proposed"] for row in rows)
    return {"scored": mean(row["scored"] for row in rows), "proposed": mean(row["proposed"] for row in rows),
            "delivered": mean(row["delivered"] for row in rows), "hop_bytes": replay.transport.hop_bytes,
            "fallback_provider_count": replay.fallbacks, "queries": rows}


@torch.inference_mode()
def main():
    """在六份 Metro 快照上重放冻结 HFLSnF 模型的候选交付。"""
    torch.set_num_threads(2)
    dataset, _, directories, out, into, _, topology, _ = prepare()
    model, _ = load_model("hflsnf", dataset)
    scorer = Scorer(model, directories)
    all_cases = cases(dataset, out, into)
    workloads = all_cases[96:128] + all_cases[256:288]
    nodes = {client: int(node) for node, client in topology["physical_to_python_client"].items()}
    cloud = topology["cloud_node_id"]
    unlimited = Snapshot({"round": 0, "seed": 0, "horizon": 1000, "windows": []})
    local = CompletionReplay(unlimited, 100, math.inf, directories, dict.fromkeys(nodes, cloud),
                             cloud, cloud, workloads, scorer)
    ideal = measure(local, workloads, [0] * len(workloads), 1000, 1)
    rows = []
    for raw in read_json(HERE / "metro_windows.json")["snapshots"][:6]:
        trace = Snapshot(raw)
        rng = random.Random(trace.seed + 2048)
        releases = [trace.horizon * rng.uniform(0.02, 0.39) for _ in workloads]
        for label, rate, fraction, budget in (("tight", 12, 0.25, 120000), ("wide", 36, 0.55, 360000)):
            replay = CompletionReplay(trace, rate, budget, directories, nodes, cloud, 7, workloads, scorer)
            result = measure(replay, workloads, releases, trace.horizon, fraction)
            result.update(round=trace.round, condition=label)
            rows.append(result)
        print(f"完成冻结模型回放快照 {trace.round}", flush=True)
    save(HERE / "results" / "completion_delivery.json", {"ideal": ideal, "network": rows})


if __name__ == "__main__":
    main()
