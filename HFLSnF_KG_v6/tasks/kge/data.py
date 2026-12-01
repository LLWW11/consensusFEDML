"""多数据集三元组读取、全局编号和数据完整性校验。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch


TextTriple = Tuple[str, str, str]


IdTriple = Tuple[int, int, int]


@dataclass(frozen=True)
class KnowledgeGraphDataset:
    """保存统一实体关系编号下的训练、验证和测试三元组。"""

    dataset_name: str
    train_triples: torch.Tensor
    valid_triples: torch.Tensor
    test_triples: torch.Tensor
    entity_to_id: Dict[str, int]
    relation_to_id: Dict[str, int]
    all_true_triples: Set[IdTriple]

    def __post_init__(self) -> None:
        """校验三元组张量形状、编号范围和训练集非空约束。"""

        if not str(self.dataset_name).strip():
            raise ValueError("知识图谱数据集名称不能为空")
        for split_name, triples in (
            ("train", self.train_triples),
            ("valid", self.valid_triples),
            ("test", self.test_triples),
        ):
            if triples.dtype != torch.long:
                raise TypeError("{}三元组必须使用torch.long".format(split_name))
            if triples.ndim != 2 or triples.shape[1] != 3:
                raise ValueError(
                    "{}三元组形状必须为[N, 3]，实际为{}".format(
                        split_name, tuple(triples.shape)
                    )
                )
        if int(self.train_triples.shape[0]) <= 0:
            raise ValueError("训练三元组不能为空")
        if len(self.entity_to_id) <= 1:
            raise ValueError("知识图谱至少需要两个实体")
        if len(self.relation_to_id) <= 0:
            raise ValueError("知识图谱至少需要一个关系")
        for triples in (
            self.train_triples,
            self.valid_triples,
            self.test_triples,
        ):
            if int(triples.numel()) <= 0:
                continue
            if int(triples[:, (0, 2)].min().item()) < 0:
                raise ValueError("实体编号不能为负数")
            if int(triples[:, (0, 2)].max().item()) >= self.num_entities:
                raise ValueError("三元组包含越界实体编号")
            if int(triples[:, 1].min().item()) < 0:
                raise ValueError("关系编号不能为负数")
            if int(triples[:, 1].max().item()) >= self.num_relations:
                raise ValueError("三元组包含越界关系编号")

    @property
    def num_entities(self) -> int:
        """返回全局实体数量。"""

        return len(self.entity_to_id)

    @property
    def num_relations(self) -> int:
        """返回全局关系数量。"""

        return len(self.relation_to_id)

    def summary(self) -> Dict[str, object]:
        """返回适合写入JSON的数据集摘要。"""

        return {
            "dataset": self.dataset_name,
            "entity_count": self.num_entities,
            "relation_count": self.num_relations,
            "train_triple_count": int(self.train_triples.shape[0]),
            "valid_triple_count": int(self.valid_triples.shape[0]),
            "test_triple_count": int(self.test_triples.shape[0]),
            "all_true_triple_count": len(self.all_true_triples),
        }


def file_sha256(path: Path) -> str:
    """分块计算冻结输入或检查点的内容哈希。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_text_triples(path: Path) -> List[TextTriple]:
    """读取以制表符或空白分隔的三列知识图谱文本文件。"""

    path = Path(path).expanduser().absolute()
    if not path.is_file():
        raise FileNotFoundError("找不到知识图谱数据文件：{}".format(path))
    triples: List[TextTriple] = []
    seen = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            columns = line.split()
            if len(columns) != 3:
                raise ValueError(
                    "{}第{}行必须包含头实体、关系和尾实体三列".format(
                        path, line_number
                    )
                )
            triple = (columns[0], columns[1], columns[2])
            if triple in seen:
                raise ValueError(
                    "{}包含重复三元组：{}".format(path, triple)
                )
            seen.add(triple)
            triples.append(triple)
    if not triples:
        raise ValueError("知识图谱数据文件不能为空：{}".format(path))
    return triples


def load_frozen_dataset(name: str, directory: Path, *, include_test: bool = False) -> KnowledgeGraphDataset:
    """使用冻结的全局编号读取所需切分，训练阶段不打开测试文件。"""
    manifest = json.loads((directory / "input_manifest.json").read_text(encoding="utf-8"))
    if manifest["dataset"] != name:
        raise ValueError("数据清单与配置的数据集名称不一致")
    splits = ("train", "valid", "test") if include_test else ("train", "valid")
    for filename in ("id_mapping.json",) + tuple(split + ".txt" for split in splits):
        if file_sha256(directory / filename) != manifest["files_sha256"][filename]:
            raise ValueError("冻结输入的内容哈希不匹配：{}".format(directory / filename))

    mapping = json.loads((directory / "id_mapping.json").read_text(encoding="utf-8"))
    entities, relations = mapping["entity_to_id"], mapping["relation_to_id"]
    for ids, count in ((entities, manifest["entity_count"]), (relations, manifest["relation_count"])):
        if len(ids) != count or sorted(ids.values()) != list(range(count)):
            raise ValueError("冻结的全局编号必须从零开始连续且唯一")
    encoded = {"test": torch.empty((0, 3), dtype=torch.long)}
    known = set()
    for split in splits:
        triples = _read_text_triples(directory / (split + ".txt"))
        if len(triples) != manifest["triple_counts"][split]:
            raise ValueError("切分三元组数与冻结清单不一致：{}".format(split))
        # 全局映射包含留出集实体；这里只通过编号查询当前切分中的事实。
        rows = [(entities[h], relations[r], entities[t]) for h, r, t in triples]
        if not known.isdisjoint(rows):
            raise ValueError("切分之间包含重复事实：{}".format(split))
        known.update(rows)
        encoded[split] = torch.tensor(rows, dtype=torch.long)
    return KnowledgeGraphDataset(
        name, encoded["train"], encoded["valid"], encoded["test"], entities, relations, known,
    )
