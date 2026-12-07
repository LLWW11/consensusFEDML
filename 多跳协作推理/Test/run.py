"""运行双端协作实验并保存可核验的逐题数据和汇总。"""

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from completion import evaluate_completion
from network import Snapshot, Transport
from protocol import Replay
from workload import HERE, check_exact, construct, prepare, read_json, replay_masks


def save(path, value):
    """用临时文件保存结果，避免中止运行时留下半个 JSON。"""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_transport():
    """验证缓存衔接、无等待传输、预算及端到端计量。"""
    record = {"round": 0, "seed": 0, "horizon": 20,
              "windows": [[1, 2, 0, 2, 1], [2, 3, 4, 8, 1], [1, 4, 0, 8, 1],
                          [4, 5, 4, 8, 1]]}
    snapshot = Snapshot(record)
    cached = Transport(snapshot, 10, True, 20)
    assert cached.send(1, 3, 0, 10, 7, "test") == 5
    assert cached.waiting_hops == 1 and cached.hop_bytes == 20
    assert cached.send(1, 3, 0, 10, 7, "test") is None and cached.budget_failed == 1
    direct = Transport(snapshot, 10, False)
    assert direct.send(1, 3, 0, 10, 7, "test") is None
    assert direct.send(1, 5, 0, 10, 7, "test") == 5 and direct.waiting_hops == 0
    direct.validate()
    cached.validate()

    connected = Snapshot({"round": 0, "seed": 0, "horizon": 20,
                          "windows": [[a, b, 0, 20, 1] for a in range(1, 5)
                                      for b in range(1, 5) if a != b]})
    directories = [{10: {0: [(12, 20), (13, 21)]}}, {11: {1: [(12, 22), (14, 23)]}}]
    for mode in ("parallel", "left", "right", "degree", "adaptive"):
        replay = Replay(connected, 100, True, 10000, directories, {0: 1, 1: 2}, 4, [3], mode)
        states = replay.run([((10, 11), 0, 10), ((15, 11), 0, 10)])
        assert states[0]["received"] == {(20, 12, 22)} and states[0]["complete"] is not None
        assert not states[1]["received"] and states[1]["complete"] is not None


def evaluate_replay(replay, queries, requests):
    """生成按时见证、确证状态、查询时延和通信开销。"""
    results = []
    for query, state in zip(queries, replay.run(requests)):
        received, truth = state["received"], query.truth
        assert not received - truth, (query.endpoints, received - truth)
        confirmed = state["complete"] is not None
        assert not confirmed or received == truth
        latency = state["first_result"] - state["release"]
        results.append({
            "endpoints": query.endpoints, "kind": query.kind, "gold": len(truth),
            "delivered": len(received), "certified": confirmed,
            "first_latency": latency if math.isfinite(latency) else None,
            "complete_latency": state["complete"] - state["release"] if confirmed else None,
            "release": state["release"], "deadline": state["deadline"],
            "hub": state["hub"], "first": state["first"], "failures": state["failures"],
        })
    positives = [row for row in results if row["gold"]]
    negatives = [row for row in results if not row["gold"]]
    successful = [row["first_latency"] for row in positives if row["first_latency"] is not None]
    failures = Counter()
    for row in results:
        failures.update(row["failures"])
    transport = replay.transport
    return {
        "any": mean(row["delivered"] > 0 for row in positives),
        "recall": mean(row["delivered"] / row["gold"] for row in positives),
        "full": mean(row["delivered"] == row["gold"] for row in positives),
        "certified_positive": mean(row["certified"] for row in positives),
        "certified_negative": mean(row["certified"] for row in negatives),
        "first_latency_median": sorted(successful)[len(successful)//2] if successful else None,
        "hop_bytes": transport.hop_bytes, "sent_messages": transport.messages, "hops": transport.hops,
        "snf_waiting_hops": transport.waiting_hops, "failures": dict(failures),
        "bytes_by_kind": dict(transport.kinds), "queries": results,
    }


def run_network(queries, directories, metadata, output, smoke):
    """用同一批请求在多份固定 Metro 快照上配对比较协议。"""
    raw = read_json(HERE / "metro_windows.json")
    assert raw["mode"] == "paired_exact_uncontrolled" and raw["util"] == 0.6
    snapshots = [Snapshot(record) for record in raw["snapshots"][:(1 if smoke else 11)]]
    nodes = {client: int(node) for node, client in metadata["physical_to_python_client"].items()}
    cloud = metadata["cloud_node_id"]
    chosen = queries[80:144] + queries[630:654] + queries[820:828]
    if smoke:
        chosen = chosen[:5] + chosen[64:67] + chosen[-2:]
    results = []
    for trace in snapshots:
        rng = random.Random(trace.seed + 701)
        releases = [trace.horizon * rng.uniform(0.02, 0.39) for _ in chosen]
        conditions = [("tight", 12, 0.25, 120_000), ("wide", 36, 0.55, 360_000)]
        for name, rate, fraction, budget in conditions:
            requests = [(q.endpoints, at, min(trace.horizon, at + fraction * trace.horizon))
                        for q, at in zip(chosen, releases)]
            arms = [("parallel", True), ("left", True), ("right", True), ("degree", True),
                    ("cloud", True), ("adaptive", True), ("parallel", False), ("adaptive", False)]
            for mode, snf in arms:
                hubs = [cloud] if mode == "cloud" else [7, 8, 9, 12, 20, 27]
                replay = Replay(trace, rate, snf, budget, directories, nodes, cloud, hubs, mode)
                result = evaluate_replay(replay, chosen, requests)
                result.update(round=trace.round, seed=trace.seed, horizon=trace.horizon, condition=name,
                              bytes_per_wave_tick=rate, horizon_fraction=fraction,
                              budget=budget, mode=mode, snf=snf)
                results.append(result)
        save(output / "network.json", results)
        print(f"完成 Metro 快照 {trace.round}，累积 {len(results)} 个结果", flush=True)


def main():
    """执行正确性、参与掩码、冻结模型与物理回放。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="使用小规模物理回放，模型仍进行真实推理")
    parser.add_argument("--network-only", action="store_true", help="只重跑物理回放")
    args = parser.parse_args()
    torch.set_num_threads(2)
    started = perf_counter()
    output = HERE / ("smoke" if args.smoke else "results")
    output.mkdir(exist_ok=True)
    check_transport()
    dataset, owner, directories, out, into, schedule, metadata, config = prepare()
    queries, facts = construct(dataset, out, into)
    cross_only = check_exact(queries, directories)
    print("完成 900 题集中式与分片精确对照", flush=True)
    if not args.network_only:
        save(output / "static.json", {
            "facts": facts, "cross_client_only": cross_only, "schedule": replay_masks(queries, owner, schedule),
            "queries": [{"endpoints": q.endpoints, "kind": q.kind, "witnesses": sorted(q.truth)}
                        for q in queries], "case": config["case"],
        })
        completion = evaluate_completion(dataset, out, into)
        save(output / "completion.json", [{"metrics": info, "queries": rows} for info, rows in completion])
        print("完成三个冻结检查点的缺边排序", flush=True)
    run_network(queries, directories, metadata, output, args.smoke)
    print(f"完成，共 {perf_counter() - started:.1f} 秒", flush=True)


if __name__ == "__main__":
    main()
