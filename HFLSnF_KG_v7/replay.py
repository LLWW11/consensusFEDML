"""在相同客户端更新上比较末轮门控、计数基线和随机对照。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from .core.hypergraph import ENTITY, RELATION, EntityHypergraph, EntityWeightNetwork
from .experiment import PACKAGE_DIR, load_case, load_recipe, prepare_case
from .tasks.kge.data import file_sha256
from .tasks.kge.model import RotatE
from .tasks.kge.subsampling import TripleFrequencySubsampler
from .training import row_counts, save_checkpoint, train_client, training_sampler


class Capture:
    """仅保存参与聚合的客户端行，按稀疏关联表顺序对齐。"""

    def __init__(self, state, active, gates):
        """保留轮初全局模型和原始门控，为正计数行分配缓存。"""
        self.active = active
        self.base = state
        self.gates = gates
        self.counts = torch.zeros(len(active.entities))
        self.delta = torch.empty(len(active.entities), state[ENTITY].size(1))
        self.relations = {}

    def record(self, update):
        """在门控乘入之前，采集实体与关系增量以及客户端训练损失。"""
        client = update.client_id
        pos = self.active.by_client[client]
        ids = self.active.entities[pos]
        self.counts[pos] = update.row_counts[ENTITY][ids]
        self.delta[pos] = update.state_dict[ENTITY][ids] - self.base[ENTITY][ids]
        self.relations[client] = {
            "delta": update.state_dict[RELATION] - self.base[RELATION],
            "counts": update.row_counts[RELATION],
            "loss": torch.tensor(update.local_metrics["train_loss"], dtype=torch.float64),
        }

    def save(self, path, prepared, network, mode, device, source_hash=None):
        """保存两个时点的门控和原始更新，独立于正式训练检查点。"""
        if set(self.relations) != set(self.active.by_client) or not bool((self.counts > 0).all()):
            raise ValueError("采集的客户端或正计数行不完整")
        with torch.no_grad():
            final = network(EntityHypergraph(prepared.federated_data.partitions, len(self.base[ENTITY])),
                            self.active)
        meta = dict(binding=prepared.binding(), mode=mode, device=str(device), source_hash=source_hash,
                    torch_version=str(torch.__version__))
        save_checkpoint(path, dict(metadata_json=json.dumps(meta), base=self.base,
                                   clients=self.active.clients, entities=self.active.entities,
                                   counts=self.counts, delta=self.delta, relations=self.relations,
                                   before=self.gates, learned=final))


def terminal_replay(prepared, checkpoint, output, device):
    """从已提交的末轮状态额外做一次本地训练，沿用末轮的客户端与种子。"""
    data = prepared.federated_data
    ds, cfg = data.dataset, prepared.training
    bundle = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    meta = json.loads(bundle["metadata_json"])
    if meta["binding"] != prepared.binding() or meta["round"] != cfg.rounds:
        raise ValueError("要求完整训练的 V7 末轮检查点和相同冻结合同")
    base = bundle["latest_state_dict"]
    net = EntityWeightNetwork(prepared.hgnn.hidden_dim)
    net.load_state_dict(bundle["hgnn_state_dict"])
    graph = EntityHypergraph(data.partitions, ds.num_entities)
    active = graph.activate(prepared.topologies[-1].active_client_indexes)
    with torch.no_grad():
        capture = Capture(base, active, net(graph, active))
    model = RotatE(ds.num_entities, ds.num_relations, cfg.embedding_dim, cfg.gamma).to(device)
    sampler = training_sampler(ds, cfg.seed)
    started = perf_counter()
    for index, client in enumerate(active.by_client, 1):
        part = data.partitions[client]
        weights = TripleFrequencySubsampler(part.train_triples, num_relations=ds.num_relations)
        update = train_client(model, base, part, weights.precomputed_weights, row_counts(part.train_triples, model),
                              sampler, cfg, cfg.rounds - 1, device)
        capture.record(update)
        print("已采集 {}/{}，耗时 {:.1f} 秒".format(index, len(active.by_client), perf_counter() - started),
              flush=True)
    capture.save(output, prepared, net, "terminal_extra_step", device, file_sha256(checkpoint))


def main():
    """从指定末轮检查点采集一次额外更新，或直接复核已有采集文件。"""
    from dataclasses import replace
    from .gate_diagnostics import diagnose
    from .batch import lock_batch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="可选，提供时从末轮已提交模型额外训练一轮")
    parser.add_argument("--directory", type=Path, required=True, help="独立输出目录或已有采集目录")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", default=100, type=int)
    options = parser.parse_args()
    target = options.directory / "updates.pt"
    options.directory.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    with lock_batch(options.directory):
        if options.checkpoint and target.exists():
            raise FileExistsError("已存在更新文件，复用时请省略 --checkpoint")
        source = options.checkpoint or target
        payload = torch.load(str(source), map_location="cpu", weights_only=True)
        seed = json.loads(payload["metadata_json"])["binding"]["training"]["seed"]
        del payload
        frozen = prepare_case(load_case(), load_recipe())
        prepared = replace(frozen, training=replace(frozen.training, seed=seed))
        if options.checkpoint:
            terminal_replay(prepared, source, target, torch.device(options.device))
        diagnose(prepared, options.directory, options.repeats)
        print(options.directory / "diagnosis.json")


if __name__ == "__main__":
    main()
