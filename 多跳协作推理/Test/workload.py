"""核对 V6 输入，构造严格有向双跳查询与一跳事实索引。"""

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from HFLSnF_KG_v6.tasks.kge.data import file_sha256, load_frozen_dataset
from HFLSnF_KG_v6.tasks.kge.graph_semantic_partition import (
    partition_train_triples_by_semantic_domain_graph_local,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V6 = ROOT / "HFLSnF_KG_v6"
BATCH = V6 / "results/dim256_neg256/batch_20261201_153811_358136"
PRIMARY = BATCH / "metro-fb15k237-hflsnf"


def read_json(path):
    """读取 UTF-8 实验元数据。"""
    return json.loads(path.read_text(encoding="utf-8"))


def adjacency(triples):
    """将三元组分别按有向出边和入边索引。"""
    out, into = defaultdict(list), defaultdict(list)
    for head, relation, tail in triples:
        out[head].append((tail, relation))
        into[tail].append((head, relation))
    return out, into


def join(left, right, endpoints):
    """按中间实体连接两侧事实，保留关系方向并排除非简路径。"""
    if endpoints[0] == endpoints[1]:
        return set()
    index = defaultdict(list)
    for middle, relation in right:
        if middle not in endpoints:
            index[middle].append(relation)
    return {(r1, middle, r2) for middle, r1 in left for r2 in index.get(middle, ())}


@dataclass
class Query:
    """保存离线评估查询及正负例标签。"""

    endpoints: tuple
    truth: set
    kind: str


def prepare():
    """加载冻结图和全部测试标签，重建分片并核对输入指纹。"""
    config = read_json(PRIMARY / "config_snapshot.json")
    case = config["case"]
    opts = config["training"]
    data_dir = V6 / case["data_directory"]
    train = load_frozen_dataset(case["dataset"], data_dir)
    full = load_frozen_dataset(case["dataset"], data_dir, include_test=True)
    partition = partition_train_triples_by_semantic_domain_graph_local(
        train, case["client_count"], opts["seed"], opts["partition_load_tolerance"],
        opts["partition_search_restarts"], case["domain_extractor"],
    )
    assert partition.partition_hash == case["partition_hash"]
    assert file_sha256(V6 / case["topology_file"]) == case["topology_sha256"]
    assert full.entity_to_id == train.entity_to_id and full.relation_to_id == train.relation_to_id
    sides = [defaultdict(dict), defaultdict(dict)]
    owner = {}
    for shard in partition.partitions:
        client = int(shard.client_id)
        for head, relation, tail in shard.train_triples.tolist():
            key = (head, relation, tail)
            assert key not in owner
            owner[key] = client
            sides[0][head].setdefault(client, []).append((tail, relation))
            sides[1][tail].setdefault(client, []).append((head, relation))
    assert len(owner) == len(train.train_triples)
    out, into = adjacency(map(tuple, train.train_triples.tolist()))
    schedule = [
        json.loads(line) for line in
        (PRIMARY / "dynamic_topology_schedule.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    digest = hashlib.sha256()
    for index, record in enumerate(schedule):
        assert record["round"] == index + 1 and record["source_round_index"] == index
        frozen = {key: record[key] for key in ("source_round_index", "groups", "edge_node_ids")}
        digest.update(json.dumps(frozen, ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":")).encode("utf-8"))
    assert len(schedule) == opts["rounds"] and digest.hexdigest() == case["schedule_hash"]
    metadata = read_json(PRIMARY / "topology_metadata.json")
    return full, owner, sides, out, into, schedule, metadata, config


def construct(dataset, out, into):
    """构造端点去重的正例和两类图快照负例。"""
    rng = random.Random(42)
    full_positive = {}
    raw_matches = 0
    strict_rows = 0
    mids_out = {a: {b for b, _ in values} for a, values in out.items()}
    mids_in = {x: {b for b, _ in values} for x, values in into.items()}
    for a, _, x in dataset.test_triples.tolist():
        common = mids_out.get(a, set()) & mids_in.get(x, set())
        raw_matches += bool(common)
        if a != x and common - {a, x}:
            strict_rows += 1
            full_positive[a, x] = None
    positive = sorted(full_positive)
    rng.shuffle(positive)
    queries = [
        Query((a, x), join(out[a], into[x], (a, x)), "positive")
        for a, x in positive[:600]
    ]
    selected = set(positive)
    out_keys, in_keys = sorted(out), sorted(into)
    out_by_degree, in_by_degree = defaultdict(list), defaultdict(list)
    for a in out_keys:
        out_by_degree[len(out[a]).bit_length()].append(a)
    for x in in_keys:
        in_by_degree[len(into[x]).bit_length()].append(x)
    for query in queries[:200]:
        a_ref, x_ref = query.endpoints
        while True:
            a = rng.choice(out_by_degree[len(out[a_ref]).bit_length()])
            x = rng.choice(in_by_degree[len(into[x_ref]).bit_length()])
            if (a != x and (a, x) not in selected
                    and not ((mids_out[a] & mids_in[x]) - {a, x})):
                break
        selected.add((a, x))
        queries.append(Query((a, x), set(), "hard_negative"))
    no_out = sorted(set(range(dataset.num_entities)) - set(out))
    easy = 0
    while easy < 100:
        a, x = rng.choice(no_out), rng.choice(in_keys)
        if a != x and (a, x) not in selected:
            selected.add((a, x))
            queries.append(Query((a, x), set(), "easy_negative"))
            easy += 1
    return queries, {"raw_test_matches": raw_matches, "strict_test_rows": strict_rows,
                     "unique_positive_endpoints": len(positive)}


def check_exact(queries, directories):
    """用本地索引结果验证集合连接，并统计确实需要跨客户端的查询。"""
    cross_only = 0
    for query in queries:
        a, x = query.endpoints
        left, right = directories[0].get(a, {}), directories[1].get(x, {})
        got = join([edge for edges in left.values() for edge in edges],
                   [edge for edges in right.values() for edge in edges], query.endpoints)
        assert got == query.truth, query.endpoints
        if got and not any(join(left[c], right[c], query.endpoints) for c in left.keys() & right.keys()):
            cross_only += 1
    return cross_only


def replay_masks(queries, owner, schedule):
    """在同一训练参与记录上配对比较组内和跨组见证。"""
    rows = []
    positives = [query for query in queries if query.truth]
    pairs = [[(owner[a, r, b], owner[b, s, x]) for r, b, s in q.truth]
             for q in positives for a, x in [q.endpoints]]
    for record in schedule:
        group = {client: g for g, clients in record["groups"].items() for client in clients}
        assert len(group) == record["participant_count"]
        any_global = any_group = full = 0
        macro = 0.0
        for witnesses in pairs:
            reached = sum(left in group and right in group for left, right in witnesses)
            any_global += reached > 0
            full += reached == len(witnesses)
            macro += reached / len(witnesses)
            any_group += any(left in group and group[left] == group.get(right) for left, right in witnesses)
        count = len(pairs)
        rows.append({"round": record["round"], "participants": len(group), "group_any": any_group / count,
                     "cross_any": any_global / count, "cross_full": full / count, "cross_recall": macro / count})
    return rows
