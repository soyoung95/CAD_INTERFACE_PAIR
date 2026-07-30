from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch import Tensor
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATv2Conv, global_max_pool, global_mean_pool


EXPERIMENT_PRESETS: dict[str, dict[str, bool]] = {
    "full": {
        "use_type_features": True,
        "use_edge_path": True,
        "use_cross_attention": True,
        "balanced_sampling": True,
    },
    "no_input_features": {
        "use_type_features": False,
        "use_edge_path": True,
        "use_cross_attention": True,
        "balanced_sampling": True,
    },
    "no_edge_path": {
        "use_type_features": True,
        "use_edge_path": False,
        "use_cross_attention": True,
        "balanced_sampling": True,
    },
    "no_cross_attention": {
        "use_type_features": True,
        "use_edge_path": True,
        "use_cross_attention": False,
        "balanced_sampling": True,
    },
    "no_balanced_sampling": {
        "use_type_features": True,
        "use_edge_path": True,
        "use_cross_attention": True,
        "balanced_sampling": False,
    },
}


BODY_A_KEYS = (
    "body_one",
    "body_a",
    "part_a",
    "part_one",
    "body1",
    "part1",
    "source_body",
    "source",
    "a",
    "left",
)
BODY_B_KEYS = (
    "body_two",
    "body_b",
    "part_b",
    "part_two",
    "body2",
    "part2",
    "target_body",
    "target",
    "b",
    "right",
)
LABEL_KEYS = ("label", "target", "y", "is_joint", "joint", "connected", "positive")
ASSEMBLY_KEYS = ("assembly_key", "assembly_id", "assembly", "joint_set", "group_key")
PAIR_KEYS = ("pair_key", "pair_id", "id", "key")
GRAPH_A_PATH_KEYS = ("graph_a_path", "body_one_graph", "part_a_graph", "path_a")
GRAPH_B_PATH_KEYS = ("graph_b_path", "body_two_graph", "part_b_graph", "path_b")


@dataclass
class Config:
    pair_index_dir: str
    graph_dir: str
    output_root: str = "outputs/cad_interface_pair_ablation_v1"
    experiment: str = "full"
    epochs: int = 60
    batch_size: int = 8
    hidden_dim: int = 128
    face_cnn_dim: int = 128
    edge_cnn_dim: int = 128
    auxiliary_hidden_dim: int = 128
    num_layers: int = 3
    gat_heads: int = 4
    cross_heads: int = 4
    dropout: float = 0.1
    lr: float = 0.0003
    weight_decay: float = 0.0001
    swap_probability: float = 0.5
    pooling_type: str = "mean"
    threshold_metric: str = "acc"
    patience: int = 10
    seed: int = 42
    num_workers: int = 0
    cache_size: int = 2048
    strict_uvnet_inputs: bool = True
    min_threshold: float = 0.05
    max_threshold: float = 0.95
    threshold_step: float = 0.005
    save_every_epoch: bool = True
    use_amp: bool = True
    use_type_features: bool = True
    use_edge_path: bool = True
    use_cross_attention: bool = True
    balanced_sampling: bool = True
    enforce_full_reference: bool = True
    reference_test_accuracy: float = 0.6748
    reference_tolerance: float = 0.015


@dataclass
class PairRecord:
    body_a: str
    body_b: str
    label: int
    assembly_key: str
    pair_key: str
    graph_a_path: str = ""
    graph_b_path: str = ""


@dataclass
class EvalResult:
    loss: float
    metrics_at_05: dict[str, float]
    scores: np.ndarray
    labels: np.ndarray
    indices: np.ndarray


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def first_present(record: dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, ""):
            return record[key]
    return default


def normalize_body_id(value: Any) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError("Empty body identifier")
    return Path(text).stem


def normalize_label(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value > 0)
    if isinstance(value, float):
        return int(value >= 0.5)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "positive", "joint", "connected"}:
        return 1
    if text in {"0", "false", "no", "negative", "non_joint", "not_connected"}:
        return 0
    return int(float(text) >= 0.5)


def load_records_from_path(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            return [dict(row) for row in csv.DictReader(file)]
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as file:
            value = json.load(file)
        if isinstance(value, list):
            return [dict(item) for item in value]
        if isinstance(value, dict):
            for key in ("pairs", "records", "data", "items"):
                if isinstance(value.get(key), list):
                    return [dict(item) for item in value[key]]
        raise ValueError(f"Unsupported JSON pair structure: {path}")
    if suffix == ".pt":
        value = torch.load(path, map_location="cpu")
        if isinstance(value, list):
            return [dict(item) for item in value]
        if isinstance(value, dict):
            for key in ("pairs", "records", "data", "items"):
                if isinstance(value.get(key), list):
                    return [dict(item) for item in value[key]]
        raise ValueError(f"Unsupported PT pair structure: {path}")
    raise ValueError(f"Unsupported pair file type: {path}")


def find_pair_file(pair_index_dir: Path, split: str) -> Path:
    aliases = {
        "train": ("train",),
        "validation": ("validation", "val", "valid"),
        "test": ("test",),
    }[split]
    candidates: list[Path] = []
    for suffix in (".json", ".jsonl", ".csv", ".pt"):
        for alias in aliases:
            direct_names = (
                f"{alias}_pairs{suffix}",
                f"{alias}_pair_index{suffix}",
                f"{alias}{suffix}",
                f"pairs_{alias}{suffix}",
            )
            for name in direct_names:
                path = pair_index_dir / name
                if path.exists():
                    return path
            candidates.extend(pair_index_dir.rglob(f"*{alias}*{suffix}"))
    unique = sorted({path.resolve() for path in candidates}, key=lambda p: (len(str(p)), str(p)))
    if not unique:
        raise FileNotFoundError(f"Could not find the {split} pair file under {pair_index_dir}")
    return Path(unique[0])


def normalize_pair_records(raw_records: Sequence[dict[str, Any]]) -> list[PairRecord]:
    records: list[PairRecord] = []
    for index, raw in enumerate(raw_records):
        body_a_value = first_present(raw, BODY_A_KEYS)
        body_b_value = first_present(raw, BODY_B_KEYS)
        label_value = first_present(raw, LABEL_KEYS)
        if body_a_value is None or body_b_value is None or label_value is None:
            raise KeyError(
                f"Pair record {index} does not contain recognizable body/label fields. Keys={sorted(raw.keys())}"
            )
        body_a = normalize_body_id(body_a_value)
        body_b = normalize_body_id(body_b_value)
        label = normalize_label(label_value)
        assembly_key = str(first_present(raw, ASSEMBLY_KEYS, ""))
        pair_key = str(first_present(raw, PAIR_KEYS, f"{body_a}__{body_b}"))
        graph_a_path = str(first_present(raw, GRAPH_A_PATH_KEYS, ""))
        graph_b_path = str(first_present(raw, GRAPH_B_PATH_KEYS, ""))
        records.append(
            PairRecord(
                body_a=body_a,
                body_b=body_b,
                label=label,
                assembly_key=assembly_key,
                pair_key=pair_key,
                graph_a_path=graph_a_path,
                graph_b_path=graph_b_path,
            )
        )
    return records


def build_graph_index(graph_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    duplicates: defaultdict[str, list[Path]] = defaultdict(list)
    for path in graph_dir.rglob("*.pt"):
        key = path.stem
        if key in index:
            duplicates[key].append(path)
        else:
            index[key] = path
    if not index:
        raise FileNotFoundError(f"No .pt graph files found under {graph_dir}")
    if duplicates:
        examples = list(duplicates.items())[:5]
        print(f"Warning: duplicate graph stems detected. First path is used. Examples={examples}")
    return index


def unwrap_graph_object(value: Any) -> Data:
    if isinstance(value, Data):
        return value
    if isinstance(value, dict):
        for key in ("data", "graph", "pyg_data"):
            if isinstance(value.get(key), Data):
                return value[key]
        data = Data()
        for key, item in value.items():
            if torch.is_tensor(item):
                setattr(data, key, item)
        if hasattr(data, "edge_index"):
            return data
    raise TypeError(f"Unsupported graph object type: {type(value)!r}")


def safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def ensure_float_tensor(value: Any, shape: tuple[int, ...] | None = None) -> Tensor:
    if value is None:
        if shape is None:
            raise ValueError("A missing tensor requires a fallback shape")
        return torch.zeros(shape, dtype=torch.float32)
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
    return tensor.to(dtype=torch.float32)


def ensure_graph_tensors(data: Data, strict_uvnet_inputs: bool) -> Data:
    if not hasattr(data, "edge_index"):
        raise KeyError("Graph is missing edge_index")
    edge_index = data.edge_index.long()
    if edge_index.ndim != 2:
        raise ValueError(f"edge_index must be rank 2, got {tuple(edge_index.shape)}")
    if edge_index.shape[0] != 2 and edge_index.shape[1] == 2:
        edge_index = edge_index.t().contiguous()
    if edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")
    data.edge_index = edge_index

    num_nodes = int(data.num_nodes or 0)
    if num_nodes <= 0:
        if hasattr(data, "x") and data.x is not None:
            num_nodes = int(data.x.shape[0])
        elif hasattr(data, "face_uv_grid") and data.face_uv_grid is not None:
            num_nodes = int(data.face_uv_grid.shape[0])
        else:
            raise ValueError("Could not infer graph node count")
        data.num_nodes = num_nodes

    if not hasattr(data, "x") or data.x is None:
        data.x = torch.zeros((num_nodes, 0), dtype=torch.float32)
    else:
        data.x = ensure_float_tensor(data.x)
        if data.x.ndim == 1:
            data.x = data.x.unsqueeze(-1)

    num_edges = int(edge_index.shape[1])
    if not hasattr(data, "edge_attr") or data.edge_attr is None:
        data.edge_attr = torch.zeros((num_edges, 0), dtype=torch.float32)
    else:
        data.edge_attr = ensure_float_tensor(data.edge_attr)
        if data.edge_attr.ndim == 1:
            data.edge_attr = data.edge_attr.unsqueeze(-1)

    if not hasattr(data, "face_uv_grid") or data.face_uv_grid is None:
        if strict_uvnet_inputs:
            raise KeyError("Graph is missing face_uv_grid")
        data.face_uv_grid = torch.zeros((num_nodes, 10, 10, 7), dtype=torch.float32)
    else:
        data.face_uv_grid = ensure_float_tensor(data.face_uv_grid)

    if not hasattr(data, "edge_u_grid") or data.edge_u_grid is None:
        if strict_uvnet_inputs:
            raise KeyError("Graph is missing edge_u_grid")
        data.edge_u_grid = torch.zeros((num_edges, 10, 6), dtype=torch.float32)
    else:
        data.edge_u_grid = ensure_float_tensor(data.edge_u_grid)

    if data.face_uv_grid.shape[0] != num_nodes:
        raise ValueError(
            f"face_uv_grid node count mismatch: nodes={num_nodes}, grid={data.face_uv_grid.shape[0]}"
        )
    if data.edge_u_grid.shape[0] != num_edges:
        raise ValueError(
            f"edge_u_grid edge count mismatch: edges={num_edges}, grid={data.edge_u_grid.shape[0]}"
        )
    return data


class GraphCache:
    def __init__(self, max_items: int) -> None:
        self.max_items = max(0, int(max_items))
        self._cache: OrderedDict[str, Data] = OrderedDict()

    def get(self, key: str) -> Data | None:
        value = self._cache.get(key)
        if value is not None:
            self._cache.move_to_end(key)
        return value

    def put(self, key: str, value: Data) -> None:
        if self.max_items <= 0:
            return
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_items:
            self._cache.popitem(last=False)


class PairGraphDataset(Dataset[tuple[Data, Data, Tensor, Tensor]]):
    def __init__(
        self,
        pair_file: Path,
        graph_index: dict[str, Path],
        graph_dir: Path,
        cache_size: int,
        strict_uvnet_inputs: bool,
    ) -> None:
        self.pair_file = pair_file
        self.records = normalize_pair_records(load_records_from_path(pair_file))
        self.graph_index = graph_index
        self.graph_dir = graph_dir
        self.cache = GraphCache(cache_size)
        self.strict_uvnet_inputs = strict_uvnet_inputs
        self._validate_graph_coverage()

    def _resolve_graph_path(self, body_id: str, explicit_path: str) -> Path:
        if explicit_path:
            path = Path(explicit_path)
            if not path.is_absolute():
                path = self.graph_dir / path
            if path.exists():
                return path
        path = self.graph_index.get(Path(body_id).stem)
        if path is None:
            raise FileNotFoundError(f"No graph file found for body={body_id}")
        return path

    def _validate_graph_coverage(self) -> None:
        missing: list[str] = []
        for record in self.records:
            for body_id, explicit_path in (
                (record.body_a, record.graph_a_path),
                (record.body_b, record.graph_b_path),
            ):
                try:
                    self._resolve_graph_path(body_id, explicit_path)
                except FileNotFoundError:
                    missing.append(body_id)
                    if len(missing) >= 20:
                        break
            if len(missing) >= 20:
                break
        if missing:
            raise FileNotFoundError(f"Graph coverage check failed. Missing examples={missing}")

    def _load_graph(self, body_id: str, explicit_path: str) -> Data:
        path = self._resolve_graph_path(body_id, explicit_path)
        cache_key = str(path.resolve())
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached.clone()
        value = safe_torch_load(path)
        data = ensure_graph_tensors(unwrap_graph_object(value), self.strict_uvnet_inputs)
        self.cache.put(cache_key, data)
        return data.clone()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Data, Data, Tensor, Tensor]:
        record = self.records[index]
        graph_a = self._load_graph(record.body_a, record.graph_a_path)
        graph_b = self._load_graph(record.body_b, record.graph_b_path)
        label = torch.tensor(float(record.label), dtype=torch.float32)
        item_index = torch.tensor(index, dtype=torch.long)
        return graph_a, graph_b, label, item_index

    def labels(self) -> list[int]:
        return [record.label for record in self.records]

    def metadata(self, index: int) -> PairRecord:
        return self.records[index]


def pair_collate(items: Sequence[tuple[Data, Data, Tensor, Tensor]]) -> tuple[Batch, Batch, Tensor, Tensor]:
    graphs_a, graphs_b, labels, indices = zip(*items)
    return (
        Batch.from_data_list(list(graphs_a)),
        Batch.from_data_list(list(graphs_b)),
        torch.stack(labels),
        torch.stack(indices),
    )


def make_train_loader(
    dataset: PairGraphDataset,
    batch_size: int,
    num_workers: int,
    seed: int,
    balanced_sampling: bool,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    common = dict(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=pair_collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    if balanced_sampling:
        labels = dataset.labels()
        counts = Counter(labels)
        if len(counts) < 2:
            raise ValueError(f"Balanced sampling requires both classes. counts={dict(counts)}")
        sample_weights = torch.tensor([1.0 / counts[label] for label in labels], dtype=torch.double)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )
        return DataLoader(sampler=sampler, shuffle=False, **common)
    return DataLoader(shuffle=True, generator=generator, **common)


def make_eval_loader(dataset: PairGraphDataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=pair_collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def normalize_face_grid(grid: Tensor) -> Tensor:
    if grid.ndim != 4:
        raise ValueError(f"face_uv_grid must have rank 4, got {tuple(grid.shape)}")
    channel_first_size = int(grid.shape[1])
    channel_last_size = int(grid.shape[-1])
    if channel_last_size < channel_first_size:
        return grid.permute(0, 3, 1, 2).contiguous()
    if channel_first_size < channel_last_size:
        return grid.contiguous()
    if channel_last_size <= 8:
        return grid.permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"Could not infer face grid channel axis from shape={tuple(grid.shape)}")


def normalize_edge_grid(grid: Tensor) -> Tensor:
    if grid.ndim != 3:
        raise ValueError(f"edge_u_grid must have rank 3, got {tuple(grid.shape)}")
    channel_first_size = int(grid.shape[1])
    channel_last_size = int(grid.shape[-1])
    if channel_last_size < channel_first_size:
        return grid.permute(0, 2, 1).contiguous()
    if channel_first_size < channel_last_size:
        return grid.contiguous()
    if channel_last_size <= 8:
        return grid.permute(0, 2, 1).contiguous()
    raise ValueError(f"Could not infer edge grid channel axis from shape={tuple(grid.shape)}")


class FaceGridEncoder(nn.Module):
    def __init__(self, input_channels: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        mid = max(32, output_dim // 2)
        self.net = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, mid, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, output_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
        )

    def forward(self, grid: Tensor) -> Tensor:
        return self.net(normalize_face_grid(grid))


class EdgeGridEncoder(nn.Module):
    def __init__(self, input_channels: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        mid = max(32, output_dim // 2)
        self.net = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, mid, kernel_size=3, padding=1),
            nn.BatchNorm1d(mid),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid, output_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
        )

    def forward(self, grid: Tensor) -> Tensor:
        return self.net(normalize_edge_grid(grid))


class FeatureProjector(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        if input_dim <= 0:
            self.net = None
        else:
            self.net = nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.LayerNorm(output_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(output_dim, output_dim),
                nn.ReLU(inplace=True),
            )
        self.output_dim = output_dim

    def forward(self, x: Tensor) -> Tensor:
        if self.net is None:
            return x.new_zeros((x.shape[0], self.output_dim))
        return self.net(x)


class SharedGATv2Encoder(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        edge_feature_dim: int,
        face_grid_channels: int,
        edge_grid_channels: int,
        hidden_dim: int,
        face_cnn_dim: int,
        edge_cnn_dim: int,
        auxiliary_hidden_dim: int,
        num_layers: int,
        heads: int,
        dropout: float,
        use_type_features: bool,
        use_edge_path: bool,
    ) -> None:
        super().__init__()
        self.use_type_features = use_type_features
        self.use_edge_path = use_edge_path
        self.dropout = dropout

        self.face_encoder = FaceGridEncoder(face_grid_channels, face_cnn_dim, dropout)
        self.node_feature_encoder = FeatureProjector(node_feature_dim, auxiliary_hidden_dim, dropout)
        node_fusion_dim = face_cnn_dim + (auxiliary_hidden_dim if use_type_features else 0)
        self.node_fusion = nn.Sequential(
            nn.Linear(node_fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        if use_edge_path:
            self.edge_encoder = EdgeGridEncoder(edge_grid_channels, edge_cnn_dim, dropout)
            self.edge_feature_encoder = FeatureProjector(edge_feature_dim, auxiliary_hidden_dim, dropout)
            edge_fusion_dim = edge_cnn_dim + (auxiliary_hidden_dim if use_type_features else 0)
            self.edge_fusion = nn.Sequential(
                nn.Linear(edge_fusion_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
        else:
            self.edge_encoder = None
            self.edge_feature_encoder = None
            self.edge_fusion = None

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    heads=heads,
                    concat=False,
                    dropout=dropout,
                    edge_dim=hidden_dim if use_edge_path else None,
                    add_self_loops=True,
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(self, graph: Batch) -> Tensor:
        face_embedding = self.face_encoder(graph.face_uv_grid)
        node_parts = [face_embedding]
        if self.use_type_features:
            node_parts.append(self.node_feature_encoder(graph.x))
        node_embedding = self.node_fusion(torch.cat(node_parts, dim=-1))

        edge_embedding: Tensor | None = None
        if self.use_edge_path:
            assert self.edge_encoder is not None
            assert self.edge_feature_encoder is not None
            assert self.edge_fusion is not None
            edge_grid_embedding = self.edge_encoder(graph.edge_u_grid)
            edge_parts = [edge_grid_embedding]
            if self.use_type_features:
                edge_parts.append(self.edge_feature_encoder(graph.edge_attr))
            edge_embedding = self.edge_fusion(torch.cat(edge_parts, dim=-1))

        h = node_embedding
        for layer, norm in zip(self.layers, self.norms):
            residual = h
            if self.use_edge_path:
                h = layer(h, graph.edge_index, edge_embedding)
            else:
                h = layer(h, graph.edge_index)
            h = norm(residual + F.dropout(F.elu(h), p=self.dropout, training=self.training))
        return h


class BidirectionalCrossAttention(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by cross_heads={heads}")
        self.a_to_b = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.b_to_a = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.norm_a = nn.LayerNorm(hidden_dim)
        self.norm_b = nn.LayerNorm(hidden_dim)
        self.ffn_a = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_b = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_norm_a = nn.LayerNorm(hidden_dim)
        self.ffn_norm_b = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward_pair(self, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        a_query = a.unsqueeze(0)
        b_query = b.unsqueeze(0)
        a_context, _ = self.a_to_b(a_query, b_query, b_query, need_weights=False)
        b_context, _ = self.b_to_a(b_query, a_query, a_query, need_weights=False)
        a_updated = self.norm_a(a_query + self.dropout(a_context))
        b_updated = self.norm_b(b_query + self.dropout(b_context))
        a_updated = self.ffn_norm_a(a_updated + self.dropout(self.ffn_a(a_updated)))
        b_updated = self.ffn_norm_b(b_updated + self.dropout(self.ffn_b(b_updated)))
        return a_updated.squeeze(0), b_updated.squeeze(0)


class SiameseGATv2PairClassifier(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        edge_feature_dim: int,
        face_grid_channels: int,
        edge_grid_channels: int,
        hidden_dim: int,
        face_cnn_dim: int,
        edge_cnn_dim: int,
        auxiliary_hidden_dim: int,
        num_layers: int,
        gat_heads: int,
        cross_heads: int,
        dropout: float,
        pooling_type: str,
        use_type_features: bool,
        use_edge_path: bool,
        use_cross_attention: bool,
    ) -> None:
        super().__init__()
        self.pooling_type = pooling_type
        self.use_cross_attention = use_cross_attention
        self.encoder = SharedGATv2Encoder(
            node_feature_dim=node_feature_dim,
            edge_feature_dim=edge_feature_dim,
            face_grid_channels=face_grid_channels,
            edge_grid_channels=edge_grid_channels,
            hidden_dim=hidden_dim,
            face_cnn_dim=face_cnn_dim,
            edge_cnn_dim=edge_cnn_dim,
            auxiliary_hidden_dim=auxiliary_hidden_dim,
            num_layers=num_layers,
            heads=gat_heads,
            dropout=dropout,
            use_type_features=use_type_features,
            use_edge_path=use_edge_path,
        )
        self.cross_attention = (
            BidirectionalCrossAttention(hidden_dim, cross_heads, dropout)
            if use_cross_attention
            else None
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, auxiliary_hidden_dim),
            nn.LayerNorm(auxiliary_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(auxiliary_hidden_dim, max(32, auxiliary_hidden_dim // 2)),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(max(32, auxiliary_hidden_dim // 2), 1),
        )

    def _pool(self, h: Tensor, batch: Tensor) -> Tensor:
        if self.pooling_type == "mean":
            return global_mean_pool(h, batch)
        if self.pooling_type == "max":
            return global_max_pool(h, batch)
        if self.pooling_type == "mean_max":
            mean = global_mean_pool(h, batch)
            maximum = global_max_pool(h, batch)
            return 0.5 * (mean + maximum)
        raise ValueError(f"Unsupported pooling_type={self.pooling_type}")

    def _apply_cross_attention(
        self,
        h_a: Tensor,
        h_b: Tensor,
        ptr_a: Tensor,
        ptr_b: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.cross_attention is None:
            return h_a, h_b
        updated_a: list[Tensor] = []
        updated_b: list[Tensor] = []
        pair_count = int(ptr_a.numel() - 1)
        for pair_index in range(pair_count):
            start_a, end_a = int(ptr_a[pair_index]), int(ptr_a[pair_index + 1])
            start_b, end_b = int(ptr_b[pair_index]), int(ptr_b[pair_index + 1])
            pair_a, pair_b = self.cross_attention.forward_pair(
                h_a[start_a:end_a],
                h_b[start_b:end_b],
            )
            updated_a.append(pair_a)
            updated_b.append(pair_b)
        return torch.cat(updated_a, dim=0), torch.cat(updated_b, dim=0)

    def forward(self, graph_a: Batch, graph_b: Batch) -> Tensor:
        h_a = self.encoder(graph_a)
        h_b = self.encoder(graph_b)
        h_a, h_b = self._apply_cross_attention(h_a, h_b, graph_a.ptr, graph_b.ptr)
        z_a = self._pool(h_a, graph_a.batch)
        z_b = self._pool(h_b, graph_b.batch)
        pair_embedding = torch.cat((z_a, z_b, torch.abs(z_a - z_b), z_a * z_b), dim=-1)
        return self.classifier(pair_embedding).squeeze(-1)


def infer_dimensions(dataset: PairGraphDataset) -> dict[str, int]:
    graph_a, _, _, _ = dataset[0]
    face_grid = normalize_face_grid(graph_a.face_uv_grid)
    edge_grid = normalize_edge_grid(graph_a.edge_u_grid)
    return {
        "node_feature_dim": int(graph_a.x.shape[1]),
        "edge_feature_dim": int(graph_a.edge_attr.shape[1]),
        "face_grid_channels": int(face_grid.shape[1]),
        "edge_grid_channels": int(edge_grid.shape[1]),
    }


def move_batch_to_device(batch: tuple[Batch, Batch, Tensor, Tensor], device: torch.device) -> tuple[Batch, Batch, Tensor, Tensor]:
    graph_a, graph_b, labels, indices = batch
    return (
        graph_a.to(device, non_blocking=True),
        graph_b.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        indices,
    )


def binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    auc = float("nan")
    if len(np.unique(labels)) == 2:
        auc = float(roc_auc_score(labels, scores))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "auc": auc,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def select_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    metric_name: str,
    min_threshold: float,
    max_threshold: float,
    threshold_step: float,
) -> tuple[float, dict[str, float]]:
    if metric_name not in {"acc", "f1"}:
        raise ValueError("threshold_metric must be acc or f1")
    thresholds = np.arange(min_threshold, max_threshold + threshold_step / 2, threshold_step)
    best_threshold = 0.5
    best_metrics = binary_metrics(labels, scores, best_threshold)
    metric_key = "accuracy" if metric_name == "acc" else "f1"
    best_value = best_metrics[metric_key]
    for threshold in thresholds:
        metrics = binary_metrics(labels, scores, float(threshold))
        value = metrics[metric_key]
        if value > best_value + 1e-12:
            best_threshold = float(threshold)
            best_metrics = metrics
            best_value = value
        elif abs(value - best_value) <= 1e-12 and abs(float(threshold) - 0.5) < abs(best_threshold - 0.5):
            best_threshold = float(threshold)
            best_metrics = metrics
    return best_threshold, best_metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
    swap_probability: float,
) -> tuple[float, float]:
    model.train()
    losses: list[float] = []
    labels_all: list[np.ndarray] = []
    scores_all: list[np.ndarray] = []
    for batch in loader:
        graph_a, graph_b, labels, _ = move_batch_to_device(batch, device)
        if random.random() < swap_probability:
            graph_a, graph_b = graph_b, graph_a
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp and device.type == "cuda"):
            logits = model(graph_a, graph_b)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach().cpu()))
        labels_all.append(labels.detach().cpu().numpy())
        scores_all.append(torch.sigmoid(logits.detach()).cpu().numpy())
    labels_np = np.concatenate(labels_all)
    scores_np = np.concatenate(scores_all)
    accuracy = binary_metrics(labels_np, scores_np, 0.5)["accuracy"]
    return float(np.mean(losses)), float(accuracy)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> EvalResult:
    model.eval()
    losses: list[float] = []
    labels_all: list[np.ndarray] = []
    scores_all: list[np.ndarray] = []
    indices_all: list[np.ndarray] = []
    for batch in loader:
        graph_a, graph_b, labels, indices = move_batch_to_device(batch, device)
        with autocast(enabled=use_amp and device.type == "cuda"):
            logits = model(graph_a, graph_b)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
        losses.append(float(loss.detach().cpu()))
        labels_all.append(labels.detach().cpu().numpy())
        scores_all.append(torch.sigmoid(logits).detach().cpu().numpy())
        indices_all.append(indices.detach().cpu().numpy())
    labels_np = np.concatenate(labels_all)
    scores_np = np.concatenate(scores_all)
    indices_np = np.concatenate(indices_all)
    return EvalResult(
        loss=float(np.mean(losses)),
        metrics_at_05=binary_metrics(labels_np, scores_np, 0.5),
        scores=scores_np,
        labels=labels_np,
        indices=indices_np,
    )


def assembly_ranking_metrics(
    dataset: PairGraphDataset,
    indices: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    k_values: Sequence[int] = (1, 5),
) -> dict[str, float]:
    grouped: defaultdict[str, list[tuple[float, int]]] = defaultdict(list)
    for index, label, score in zip(indices.tolist(), labels.tolist(), scores.tolist()):
        metadata = dataset.metadata(int(index))
        assembly_key = metadata.assembly_key or "__missing_assembly__"
        grouped[assembly_key].append((float(score), int(label)))

    eligible = 0
    hit_counts = {k: 0 for k in k_values}
    reciprocal_ranks: list[float] = []
    top5_positive = 0
    total_positive = 0

    for rows in grouped.values():
        ranked = sorted(rows, key=lambda item: item[0], reverse=True)
        positives = sum(label for _, label in ranked)
        total_positive += positives
        top5_positive += sum(label for _, label in ranked[:5])
        if positives <= 0:
            continue
        eligible += 1
        first_positive_rank = next(index + 1 for index, (_, label) in enumerate(ranked) if label == 1)
        reciprocal_ranks.append(1.0 / first_positive_rank)
        for k in k_values:
            if any(label == 1 for _, label in ranked[:k]):
                hit_counts[k] += 1

    result: dict[str, float] = {}
    for k in k_values:
        result[f"hit_at_{k}"] = hit_counts[k] / eligible if eligible else float("nan")
    result["positive_recall_at_5"] = top5_positive / total_positive if total_positive else float("nan")
    result["mrr"] = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else float("nan")
    result["eligible_assemblies"] = float(eligible)
    return result


def save_predictions(
    path: Path,
    dataset: PairGraphDataset,
    indices: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "dataset_index",
        "assembly_key",
        "pair_key",
        "body_one",
        "body_two",
        "label",
        "score",
        "threshold",
        "prediction",
    )
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index, label, score in zip(indices.tolist(), labels.tolist(), scores.tolist()):
            metadata = dataset.metadata(int(index))
            writer.writerow(
                {
                    "dataset_index": int(index),
                    "assembly_key": metadata.assembly_key,
                    "pair_key": metadata.pair_key,
                    "body_one": metadata.body_a,
                    "body_two": metadata.body_b,
                    "label": int(label),
                    "score": float(score),
                    "threshold": float(threshold),
                    "prediction": int(score >= threshold),
                }
            )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=True)


def save_history(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def state_dict_to_cpu(model: nn.Module) -> dict[str, Tensor]:
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def checkpoint_payload(
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    config: Config,
    row: dict[str, Any],
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "model_state_dict": state_dict_to_cpu(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": asdict(config),
        "metrics": row,
    }


def resolve_config(args: argparse.Namespace) -> Config:
    project_config = read_json(Path(args.project_config)) if args.project_config else {}
    train_config = read_json(Path(args.train_config)) if args.train_config else {}
    ablation_config = read_json(Path(args.ablation_config)) if args.ablation_config else {}
    merged: dict[str, Any] = {}
    merged.update(project_config)
    merged.update(train_config)
    merged.update(ablation_config)

    for key, value in vars(args).items():
        if key in {"project_config", "train_config", "ablation_config"}:
            continue
        if value is not None:
            merged[key] = value

    experiment = str(merged.get("experiment", "full"))
    if experiment not in EXPERIMENT_PRESETS:
        raise ValueError(f"Unknown experiment={experiment}. Choices={sorted(EXPERIMENT_PRESETS)}")
    merged.update(EXPERIMENT_PRESETS[experiment])

    pair_index_dir = merged.get("pair_index_dir") or merged.get("pairs_dir")
    graph_dir = merged.get("graph_dir") or merged.get("graphs_dir")
    if not pair_index_dir:
        raise ValueError("pair_index_dir is required in args/project_paths.json or on the command line")
    if not graph_dir:
        raise ValueError("graph_dir is required in args/project_paths.json or on the command line")

    valid_fields = set(Config.__dataclass_fields__.keys())
    filtered = {key: value for key, value in merged.items() if key in valid_fields}
    filtered["pair_index_dir"] = str(pair_index_dir)
    filtered["graph_dir"] = str(graph_dir)
    filtered["experiment"] = experiment
    return Config(**filtered)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train controlled ablation variants for CAD interface pair prediction")
    parser.add_argument("--project_config", default="args/project_paths.json")
    parser.add_argument("--train_config", default="args/train_full.json")
    parser.add_argument("--ablation_config", default="args/ablation_study.json")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENT_PRESETS), default=None)
    parser.add_argument("--pair_index_dir", default=None)
    parser.add_argument("--graph_dir", default=None)
    parser.add_argument("--output_root", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--face_cnn_dim", type=int, default=None)
    parser.add_argument("--edge_cnn_dim", type=int, default=None)
    parser.add_argument("--auxiliary_hidden_dim", type=int, default=None)
    parser.add_argument("--num_layers", type=int, default=None)
    parser.add_argument("--gat_heads", type=int, default=None)
    parser.add_argument("--cross_heads", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--swap_probability", type=float, default=None)
    parser.add_argument("--pooling_type", choices=("mean", "max", "mean_max"), default=None)
    parser.add_argument("--threshold_metric", choices=("acc", "f1"), default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--cache_size", type=int, default=None)
    parser.add_argument("--min_threshold", type=float, default=None)
    parser.add_argument("--max_threshold", type=float, default=None)
    parser.add_argument("--threshold_step", type=float, default=None)
    return parser


def main() -> None:
    parser = make_parser()
    config = resolve_config(parser.parse_args())
    set_global_seed(config.seed)

    project_root = Path.cwd()
    pair_index_dir = Path(config.pair_index_dir)
    graph_dir = Path(config.graph_dir)
    if not pair_index_dir.is_absolute():
        pair_index_dir = project_root / pair_index_dir
    if not graph_dir.is_absolute():
        graph_dir = project_root / graph_dir
    output_root = Path(config.output_root)
    if not output_root.is_absolute():
        output_root = project_root / output_root
    output_dir = output_root / config.experiment
    checkpoint_dir = output_dir / "checkpoints"

    if config.experiment != "full" and config.enforce_full_reference:
        full_metrics_path = output_root / "full" / "final_metrics.json"
        if not full_metrics_path.exists():
            raise FileNotFoundError(
                f"Run the full experiment first. Missing reference file: {full_metrics_path}"
            )
        full_metrics = read_json(full_metrics_path)
        reproduced_accuracy = float(full_metrics["test_selected"]["accuracy"])
        accuracy_gap = abs(reproduced_accuracy - config.reference_test_accuracy)
        if accuracy_gap > config.reference_tolerance:
            raise RuntimeError(
                "The full experiment did not reproduce the current reference closely enough. "
                f"reference={config.reference_test_accuracy:.4f}, "
                f"reproduced={reproduced_accuracy:.4f}, gap={accuracy_gap:.4f}, "
                f"tolerance={config.reference_tolerance:.4f}. "
                "Do not compare ablations until the implementation difference is resolved."
            )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(config.use_amp and device.type == "cuda")

    print("=" * 100)
    print("CAD INTERFACE PAIR ABLATION TRAINING")
    print("=" * 100)
    print(f"Experiment              : {config.experiment}")
    print(f"Use type features       : {config.use_type_features}")
    print(f"Use edge path           : {config.use_edge_path}")
    print(f"Use cross-attention     : {config.use_cross_attention}")
    print(f"Balanced sampling       : {config.balanced_sampling}")
    print(f"Pair index directory    : {pair_index_dir}")
    print(f"Graph directory         : {graph_dir}")
    print(f"Output directory        : {output_dir}")
    print(f"Device                  : {device}")
    print("=" * 100)

    graph_index = build_graph_index(graph_dir)
    train_pair_file = find_pair_file(pair_index_dir, "train")
    validation_pair_file = find_pair_file(pair_index_dir, "validation")
    test_pair_file = find_pair_file(pair_index_dir, "test")

    train_dataset = PairGraphDataset(
        train_pair_file,
        graph_index,
        graph_dir,
        config.cache_size,
        config.strict_uvnet_inputs,
    )
    validation_dataset = PairGraphDataset(
        validation_pair_file,
        graph_index,
        graph_dir,
        config.cache_size,
        config.strict_uvnet_inputs,
    )
    test_dataset = PairGraphDataset(
        test_pair_file,
        graph_index,
        graph_dir,
        config.cache_size,
        config.strict_uvnet_inputs,
    )

    print(f"Train pairs             : {len(train_dataset)} | labels={dict(Counter(train_dataset.labels()))}")
    print(f"Validation pairs        : {len(validation_dataset)} | labels={dict(Counter(validation_dataset.labels()))}")
    print(f"Test pairs              : {len(test_dataset)} | labels={dict(Counter(test_dataset.labels()))}")

    dimensions = infer_dimensions(train_dataset)
    print(f"Inferred dimensions     : {dimensions}")

    train_loader = make_train_loader(
        train_dataset,
        config.batch_size,
        config.num_workers,
        config.seed,
        config.balanced_sampling,
    )
    validation_loader = make_eval_loader(validation_dataset, config.batch_size, config.num_workers)
    test_loader = make_eval_loader(test_dataset, config.batch_size, config.num_workers)
    final_train_loader = make_eval_loader(train_dataset, config.batch_size, config.num_workers)

    model = SiameseGATv2PairClassifier(
        **dimensions,
        hidden_dim=config.hidden_dim,
        face_cnn_dim=config.face_cnn_dim,
        edge_cnn_dim=config.edge_cnn_dim,
        auxiliary_hidden_dim=config.auxiliary_hidden_dim,
        num_layers=config.num_layers,
        gat_heads=config.gat_heads,
        cross_heads=config.cross_heads,
        dropout=config.dropout,
        pooling_type=config.pooling_type,
        use_type_features=config.use_type_features,
        use_edge_path=config.use_edge_path,
        use_cross_attention=config.use_cross_attention,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scaler = GradScaler(enabled=use_amp)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(2, config.patience // 3),
        min_lr=1e-6,
    )

    write_json(output_dir / "resolved_config.json", asdict(config))
    write_json(
        output_dir / "data_files.json",
        {
            "train_pair_file": str(train_pair_file),
            "validation_pair_file": str(validation_pair_file),
            "test_pair_file": str(test_pair_file),
            "graph_count": len(graph_index),
            "dimensions": dimensions,
        },
    )

    history: list[dict[str, Any]] = []
    best_epoch = 0
    best_validation_accuracy = -math.inf
    best_validation_auc = -math.inf
    epochs_without_improvement = 0
    training_start = time.time()

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.time()
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            use_amp,
            config.swap_probability,
        )
        validation_result = evaluate(model, validation_loader, device, use_amp)
        validation_metrics = validation_result.metrics_at_05
        validation_accuracy = validation_metrics["accuracy"]
        validation_auc = validation_metrics["auc"]
        scheduler.step(validation_accuracy)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy_at_05": train_accuracy,
            "validation_loss": validation_result.loss,
            "validation_accuracy_at_05": validation_accuracy,
            "validation_precision_at_05": validation_metrics["precision"],
            "validation_recall_at_05": validation_metrics["recall"],
            "validation_f1_at_05": validation_metrics["f1"],
            "validation_auc": validation_auc,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_time_sec": time.time() - epoch_start,
        }
        history.append(row)
        save_history(output_dir / "training_history.csv", history)

        payload = checkpoint_payload(epoch, model, optimizer, scaler, config, row)
        torch.save(payload, checkpoint_dir / "latest_model.pt")
        if config.save_every_epoch:
            torch.save(payload, checkpoint_dir / f"epoch_{epoch:03d}.pt")

        improved = (
            validation_accuracy > best_validation_accuracy + 1e-12
            or (
                abs(validation_accuracy - best_validation_accuracy) <= 1e-12
                and validation_auc > best_validation_auc + 1e-12
            )
        )
        if improved:
            best_epoch = epoch
            best_validation_accuracy = validation_accuracy
            best_validation_auc = validation_auc
            epochs_without_improvement = 0
            torch.save(payload, checkpoint_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | train_acc={train_accuracy:.4f} | "
            f"val_acc={validation_accuracy:.4f} | val_f1={validation_metrics['f1']:.4f} | "
            f"val_auc={validation_auc:.4f} | best_epoch={best_epoch:03d} | "
            f"time={row['epoch_time_sec']:.1f}s"
        )

        if epochs_without_improvement >= config.patience:
            print(f"Early stopping at epoch {epoch}; patience={config.patience}")
            break

    training_time = time.time() - training_start
    best_checkpoint = safe_torch_load(checkpoint_dir / "best_model.pt")
    model.load_state_dict(best_checkpoint["model_state_dict"])
    model.to(device)

    final_train_result = evaluate(model, final_train_loader, device, use_amp)
    validation_result = evaluate(model, validation_loader, device, use_amp)
    test_result = evaluate(model, test_loader, device, use_amp)

    selected_threshold, validation_selected_metrics = select_threshold(
        validation_result.labels,
        validation_result.scores,
        config.threshold_metric,
        config.min_threshold,
        config.max_threshold,
        config.threshold_step,
    )
    final_train_selected_metrics = binary_metrics(
        final_train_result.labels,
        final_train_result.scores,
        selected_threshold,
    )
    test_selected_metrics = binary_metrics(test_result.labels, test_result.scores, selected_threshold)
    ranking_metrics = assembly_ranking_metrics(
        test_dataset,
        test_result.indices,
        test_result.labels,
        test_result.scores,
    )

    save_predictions(
        output_dir / "train_predictions.csv",
        train_dataset,
        final_train_result.indices,
        final_train_result.labels,
        final_train_result.scores,
        selected_threshold,
    )
    save_predictions(
        output_dir / "validation_predictions.csv",
        validation_dataset,
        validation_result.indices,
        validation_result.labels,
        validation_result.scores,
        selected_threshold,
    )
    save_predictions(
        output_dir / "test_predictions.csv",
        test_dataset,
        test_result.indices,
        test_result.labels,
        test_result.scores,
        selected_threshold,
    )

    total_elapsed_time = time.time() - training_start
    final_metrics = {
        "experiment": config.experiment,
        "best_epoch": best_epoch,
        "selected_threshold": selected_threshold,
        "ablation_flags": {
            "use_type_features": config.use_type_features,
            "use_edge_path": config.use_edge_path,
            "use_cross_attention": config.use_cross_attention,
            "balanced_sampling": config.balanced_sampling,
        },
        "train_at_05": final_train_result.metrics_at_05,
        "train_selected": final_train_selected_metrics,
        "validation_at_05": validation_result.metrics_at_05,
        "validation_selected": validation_selected_metrics,
        "test_at_05": test_result.metrics_at_05,
        "test_selected": test_selected_metrics,
        "test_ranking": ranking_metrics,
        "training_time_sec": training_time,
        "total_elapsed_time_sec": total_elapsed_time,
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "final_metrics.json", final_metrics)

    print("\nTRAINING DONE")
    print("=" * 100)
    print(f"Experiment              : {config.experiment}")
    print(f"Best epoch              : {best_epoch}")
    print(f"Final train acc @0.5    : {final_train_result.metrics_at_05['accuracy']:.4f}")
    print(f"Final train acc selected: {final_train_selected_metrics['accuracy']:.4f}")
    print(f"Selected threshold      : {selected_threshold:.4f}")
    print(f"Validation acc @0.5     : {validation_result.metrics_at_05['accuracy']:.4f}")
    print(f"Validation acc selected : {validation_selected_metrics['accuracy']:.4f}")
    print(f"Validation auc          : {validation_result.metrics_at_05['auc']:.4f}")
    print(f"Test acc @0.5           : {test_result.metrics_at_05['accuracy']:.4f}")
    print(f"Test acc selected       : {test_selected_metrics['accuracy']:.4f}")
    print(f"Test f1 selected        : {test_selected_metrics['f1']:.4f}")
    print(f"Test precision selected : {test_selected_metrics['precision']:.4f}")
    print(f"Test recall selected    : {test_selected_metrics['recall']:.4f}")
    print(f"Test auc                : {test_result.metrics_at_05['auc']:.4f}")
    print(f"Test assembly hit@1     : {ranking_metrics['hit_at_1']:.4f}")
    print(f"Test assembly hit@5     : {ranking_metrics['hit_at_5']:.4f}")
    print(f"Test positive recall@5  : {ranking_metrics['positive_recall_at_5']:.4f}")
    print(f"Test MRR                : {ranking_metrics['mrr']:.4f}")
    print(
        "Test confusion selected : "
        f"TP={test_selected_metrics['tp']} FP={test_selected_metrics['fp']} "
        f"TN={test_selected_metrics['tn']} FN={test_selected_metrics['fn']}"
    )
    print(f"Training time           : {time.strftime('%H:%M:%S', time.gmtime(training_time))}")
    print(f"Total elapsed time      : {time.strftime('%H:%M:%S', time.gmtime(total_elapsed_time))}")
    print(f"Output dir              : {output_dir}")
    print("=" * 100)


if __name__ == "__main__":
    main()
