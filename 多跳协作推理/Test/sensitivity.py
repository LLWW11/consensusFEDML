"""用保留的 Metro 种子分离汇合点、查询顺序和资源因素。"""

import random

import torch

from run import evaluate_replay, save
from network import Snapshot
from protocol import Replay
from workload import HERE, construct, prepare, read_json


def main():
    """保持查询配对，在三个独立快照上运行单因素压力对照。"""
    torch.set_num_threads(2)
    dataset, _, directories, out, into, _, metadata, _ = prepare()
    queries, _ = construct(dataset, out, into)
    chosen = queries[80:144] + queries[630:654] + queries[820:828]
    nodes = {client: int(node) for node, client in metadata["physical_to_python_client"].items()}
    cloud = metadata["cloud_node_id"]
    arms = [("edge_degree", "degree", [7]), ("cloud_degree", "degree", [cloud]),
            ("adaptive_fixed", "adaptive_fixed", [7]),
            ("adaptive_parallel", "adaptive_parallel", [7, 8]), ("adaptive", "adaptive", [7, 8])]
    conditions = [("ref", 36, 0.55, 360000), ("less_budget", 36, 0.55, 120000),
                  ("less_time", 36, 0.25, 360000), ("less_rate", 12, 0.55, 360000)]
    results = []
    for raw in read_json(HERE / "metro_windows.json")["snapshots"][11:]:
        trace = Snapshot(raw)
        rng = random.Random(trace.seed + 701)
        releases = [trace.horizon * rng.uniform(0.02, 0.39) for _ in chosen]
        for label, rate, fraction, budget in conditions:
            requests = [(q.endpoints, at, min(trace.horizon, at + fraction * trace.horizon))
                        for q, at in zip(chosen, releases)]
            for label_arm, mode, hubs in arms:
                replay = Replay(trace, rate, True, budget, directories, nodes, cloud, hubs, mode)
                row = evaluate_replay(replay, chosen, requests)
                row.update(round=trace.round, condition=label, mode=label_arm,
                           rate=rate, fraction=fraction, budget=budget)
                results.append(row)
        print(f"完成消融快照 {trace.round}", flush=True)
    save(HERE / "results" / "sensitivity.json", results)


if __name__ == "__main__":
    main()
