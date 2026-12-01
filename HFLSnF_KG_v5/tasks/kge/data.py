"""多数据集三元组读取、全局编号和数据完整性校验。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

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
    train_true_triples: Optional[Set[IdTriple]] = None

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

    def training_filter_triples(self) -> Set[IdTriple]:
        """返回训练负采样过滤事实，默认使用历史全量事实集合。"""
        if self.train_true_triples is None:
            return self.all_true_triples
        return self.train_true_triples

    def summary(self) -> Dict[str, object]:
        """返回适合写入JSON的数据集摘要。"""

        summary = {
            "dataset": self.dataset_name,
            "entity_count": self.num_entities,
            "relation_count": self.num_relations,
            "train_triple_count": int(self.train_triples.shape[0]),
            "valid_triple_count": int(self.valid_triples.shape[0]),
            "test_triple_count": int(self.test_triples.shape[0]),
            "all_true_triple_count": len(self.all_true_triples),
        }
        if self.train_true_triples is not None:
            summary.update({
                "training_negative_filter_splits": ["train"],
                "training_negative_filter_triple_count": len(self.train_true_triples),
                "validation_ranking_filter_splits": ["train", "valid"],
                "test_split_loaded": False,
            })
        return summary


def _read_text_triples(path: Path) -> List[TextTriple]:
    """读取以制表符或空白分隔的三列知识图谱文本文件。"""

    path = Path(path).expanduser().resolve()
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


def _assign_id(mapping: Dict[str, int], value: str) -> int:
    """按首次出现顺序为实体或关系分配稳定的全局编号。"""

    if value not in mapping:
        mapping[value] = len(mapping)
    return mapping[value]


def _encode_triples(
    triples: Sequence[TextTriple],
    entity_to_id: Dict[str, int],
    relation_to_id: Dict[str, int],
) -> torch.Tensor:
    """使用统一映射将文本三元组编码为长整型张量。"""

    encoded = [
        (
            _assign_id(entity_to_id, head),
            _assign_id(relation_to_id, relation),
            _assign_id(entity_to_id, tail),
        )
        for head, relation, tail in triples
    ]
    return torch.tensor(encoded, dtype=torch.long)


def build_knowledge_graph_dataset(
    dataset_name: str,
    train_triples: Sequence[TextTriple],
    valid_triples: Sequence[TextTriple],
    test_triples: Sequence[TextTriple],
) -> KnowledgeGraphDataset:
    """从三个文本三元组序列构造统一编号的知识图谱数据集。"""

    if not train_triples:
        raise ValueError("训练三元组不能为空")
    entity_to_id: Dict[str, int] = {}
    relation_to_id: Dict[str, int] = {}
    encoded_train = _encode_triples(
        train_triples, entity_to_id, relation_to_id
    )
    encoded_valid = _encode_triples(
        valid_triples, entity_to_id, relation_to_id
    )
    encoded_test = _encode_triples(
        test_triples, entity_to_id, relation_to_id
    )
    split_sets = [
        set(map(tuple, tensor.tolist()))
        for tensor in (encoded_train, encoded_valid, encoded_test)
    ]
    if split_sets[0].intersection(split_sets[1]):
        raise ValueError("训练集与验证集包含重复三元组")
    if split_sets[0].intersection(split_sets[2]):
        raise ValueError("训练集与测试集包含重复三元组")
    if split_sets[1].intersection(split_sets[2]):
        raise ValueError("验证集与测试集包含重复三元组")
    all_true = set().union(*split_sets)
    return KnowledgeGraphDataset(
        dataset_name=str(dataset_name).strip(),
        train_triples=encoded_train,
        valid_triples=encoded_valid,
        test_triples=encoded_test,
        entity_to_id=entity_to_id,
        relation_to_id=relation_to_id,
        all_true_triples=all_true,
    )


def load_fb15k237(data_dir: Path) -> KnowledgeGraphDataset:
    """从标准train.txt、valid.txt和test.txt目录读取FB15k-237。"""

    data_dir = Path(data_dir).expanduser().resolve()
    train_triples = _read_text_triples(data_dir / "train.txt")
    valid_triples = _read_text_triples(data_dir / "valid.txt")
    test_triples = _read_text_triples(data_dir / "test.txt")
    return build_knowledge_graph_dataset(
        "fb15k-237", train_triples, valid_triples, test_triples
    )


def load_fb15k237_for_training(
    data_dir: Path, id_mapping_file: Path,
) -> KnowledgeGraphDataset:
    """用冻结的实体关系编号加载训练和验证事实。"""
    with id_mapping_file.open("r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    for key in ("entity_to_id", "relation_to_id"):
        index = mapping.get(key) if isinstance(mapping, dict) else None
        if (not isinstance(index, dict)
                or any(type(value) is not int for value in index.values())
                or set(index.values()) != set(range(len(index)))):
            raise ValueError(
                "{} 中的 {} 必须提供连续且唯一的整数编号".format(id_mapping_file, key)
            )
    entities, relations = mapping["entity_to_id"], mapping["relation_to_id"]

    def encode(split: str) -> List[IdTriple]:
        """读取指定划分并用冻结编号编码，遇到未知名称时终止。"""
        path = data_dir / (split + ".txt")
        try:
            return [
                (entities[head], relations[relation], entities[tail])
                for head, relation, tail in _read_text_triples(path)
            ]
        except KeyError as error:
            raise ValueError(
                "{} 包含冻结编号表中缺失的名称 {}".format(path, error)
            ) from error

    train, valid = encode("train"), encode("valid")
    train_set, valid_set = set(train), set(valid)
    if train_set & valid_set:
        raise ValueError("训练集与验证集包含重复三元组")
    # 全候选实体来自冻结词表，训练阶段仅加载训练与验证事实。
    return KnowledgeGraphDataset(
        dataset_name="fb15k-237",
        train_triples=torch.tensor(train, dtype=torch.long),
        valid_triples=torch.tensor(valid, dtype=torch.long),
        test_triples=torch.empty((0, 3), dtype=torch.long),
        entity_to_id=entities,
        relation_to_id=relations,
        all_true_triples=train_set | valid_set,
        train_true_triples=train_set,
    )


def load_wn18rr(data_dir: Path) -> KnowledgeGraphDataset:
    """读取WN18RR原始划分，保留字符串前导零及评估独有实体。"""

    directory = Path(data_dir).expanduser().resolve()
    return build_knowledge_graph_dataset(
        "wn18rr", _read_text_triples(directory / "train.txt"),
        _read_text_triples(directory / "valid.txt"),
        _read_text_triples(directory / "test.txt"),
    )


def normalize_dataset_name(value: object) -> str:
    """规范数据集名称，保留自由知识库与合成数据的旧别名。"""

    name = str(value).strip().lower()
    name = {"fb15k237": "fb15k-237", "synthetic_kg": "synthetic-kg"}.get(name, name)
    if name not in {"fb15k-237", "wn18rr", "synthetic-kg"}:
        raise ValueError("dataset必须是fb15k-237、wn18rr或synthetic-kg")
    return name


def load_dataset(dataset_name: str, data_dir=None) -> KnowledgeGraphDataset:
    """按名称及可选覆盖目录加载图谱，不依赖FedML或其他版本工程。"""

    name = normalize_dataset_name(dataset_name)
    if name == "synthetic-kg":
        return build_synthetic_knowledge_graph()
    package = Path(__file__).resolve().parents[2]
    if data_dir is None or not str(data_dir).strip():
        data_dir = "data/" + {"fb15k-237": "FB15k-237", "wn18rr": "wn18rr"}[name]
    directory = Path(str(data_dir)).expanduser()
    if not directory.is_absolute():
        directory = package / directory
    loaders = {"fb15k-237": load_fb15k237, "wn18rr": load_wn18rr}
    return loaders[name](directory)


def build_synthetic_knowledge_graph() -> KnowledgeGraphDataset:
    """构造无需下载数据的微型知识图谱，用于CPU冒烟和单元测试。"""

    train = [
        ("agent_a", "knows", "agent_b"),
        ("agent_b", "knows", "agent_c"),
        ("agent_c", "knows", "agent_d"),
        ("agent_d", "knows", "agent_e"),
        ("agent_a", "located_in", "region_x"),
        ("agent_b", "located_in", "region_x"),
        ("agent_c", "located_in", "region_y"),
        ("agent_d", "located_in", "region_y"),
    ]
    valid = [
        ("agent_e", "knows", "agent_a"),
        ("agent_e", "located_in", "region_x"),
    ]
    test = [
        ("agent_b", "knows", "agent_d"),
        ("agent_a", "knows", "agent_c"),
    ]
    return build_knowledge_graph_dataset(
        "synthetic-kg", train, valid, test
    )
