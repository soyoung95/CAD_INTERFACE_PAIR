from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import to_dense_batch
from tqdm import tqdm


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        obj = json.load(file)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("pairs", "data", "items", "records", "examples"):
            if isinstance(obj.get(key), list):
                return obj[key]
    raise ValueError(f"Unsupported pair JSON structure: {path}")


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def normalize_key(value: Any) -> str:
    text = str(value).strip().replace("\\", "/").lower()
    text = re.sub(r"\.json$|\.pt$|\.csv$", "", text)
    return text


def key_variants(value: Any) -> list[str]:
    text = str(value).strip()
    path = Path(text.replace("\\", "/"))
    variants = {
        normalize_key(text),
        normalize_key(path.name),
        normalize_key(path.stem),
    }
    parts = text.replace("\\", "/").split("/")
    if len(parts) >= 2:
        variants.add(normalize_key("/".join(parts[-2:])))
    if len(parts) >= 3:
        variants.add(normalize_key("/".join(parts[-3:])))
    return sorted(v for v in variants if v and v != ".")


def stable_pair_key(row: dict[str, Any]) -> str:
    pair_key = str(row.get("pair_key", "")).strip()
    if pair_key:
        return pair_key
    assembly_key = str(row.get("assembly_key", "")).strip()
    body_one = str(row["body_one"])
    body_two = str(row["body_two"])
    a, b = sorted((body_one, body_two))
    return f"{assembly_key}::{a}::{b}"


def parse_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class GraphRecord:
    path: Path
    num_faces: int
    num_edges: int


def resolve_path(raw_path: str, manifest_path: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    for candidate in (Path.cwd() / path, manifest_path.parent / path):
        if candidate.exists():
            return candidate.resolve()
    return (manifest_path.parent / path).resolve()


def build_graph_index(manifest_path: Path) -> dict[str, GraphRecord]:
    index: dict[str, GraphRecord] = {}
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if str(row.get("status", "OK")).upper() != "OK":
                continue
            raw_path = str(row.get("graph_path", "")).strip()
            if not raw_path:
                continue
            graph_path = resolve_path(raw_path, manifest_path)
            if not graph_path.exists():
                continue
            body_values = [
                row.get("body_id", ""),
                row.get("source_path", ""),
                row.get("graph_path", ""),
                graph_path.name,
                graph_path.stem,
            ]
            record = GraphRecord(
                path=graph_path,
                num_faces=parse_int(row.get("num_faces")),
                num_edges=parse_int(row.get("num_edges")),
            )
            for value in body_values:
                for key in key_variants(value):
                    index.setdefault(key, record)
    if not index:
        raise RuntimeError("No valid graph paths were indexed.")
    return index


def resolve_graph_record(body_id: str, graph_index: dict[str, GraphRecord]) -> GraphRecord | None:
    for key in key_variants(body_id):
        if key in graph_index:
            return graph_index[key]
    return None


@dataclass
class RawGraph:
    face_uv_grid: torch.Tensor
    edge_u_grid: torch.Tensor
    edge_index: torch.Tensor
    face_features: torch.Tensor
    edge_features: torch.Tensor


class GraphStore:
    def __init__(self, graph_index: dict[str, GraphRecord], cache_size: int) -> None:
        self.graph_index = graph_index
        self.cache_size = max(0, cache_size)
        self.cache: OrderedDict[str, RawGraph] = OrderedDict()

    def get(self, body_id: str) -> RawGraph:
        key = next((k for k in key_variants(body_id) if k in self.graph_index), None)
        if key is None:
            raise KeyError(f"Graph not found for body_id={body_id}")
        cached = self.cache.get(key)
        if cached is not None:
            self.cache.move_to_end(key)
            return cached

        graph = torch.load(self.graph_index[key].path, map_location="cpu", weights_only=False)
        raw = RawGraph(
            face_uv_grid=graph.face_uv_grid.detach().float().contiguous(),
            edge_u_grid=graph.edge_u_grid.detach().float().contiguous(),
            edge_index=graph.edge_index.detach().long().contiguous(),
            face_features=graph.x.detach().float().contiguous(),
            edge_features=graph.edge_attr.detach().float().contiguous(),
        )
        if raw.face_uv_grid.ndim != 4 or tuple(raw.face_uv_grid.shape[1:]) != (10, 10, 7):
            raise ValueError(f"Invalid face grid for {body_id}: {tuple(raw.face_uv_grid.shape)}")
        if raw.edge_u_grid.ndim != 3 or tuple(raw.edge_u_grid.shape[1:]) != (10, 6):
            raise ValueError(f"Invalid edge grid for {body_id}: {tuple(raw.edge_u_grid.shape)}")
        if raw.edge_index.shape[1] != raw.edge_u_grid.shape[0]:
            raise ValueError(f"Edge count mismatch for {body_id}")
        if raw.face_features.shape[0] != raw.face_uv_grid.shape[0]:
            raise ValueError(f"Face feature mismatch for {body_id}")
        if raw.edge_features.shape[0] != raw.edge_u_grid.shape[0]:
            raise ValueError(f"Edge feature mismatch for {body_id}")

        if self.cache_size > 0:
            self.cache[key] = raw
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return raw


class AuxiliaryFeatureStore:
    def __init__(self, path: Path | None) -> None:
        self.enabled = path is not None
        self.features = np.empty((0, 0), dtype=np.float32)
        self.labels = np.empty((0,), dtype=np.int64)
        self.stable_keys: list[str] = []
        self.feature_names: list[str] = []
        self.key_to_index: dict[str, int] = {}
        if path is None:
            return

        archive = np.load(path, allow_pickle=True)
        for key in ("features", "labels", "stable_keys", "feature_names"):
            if key not in archive.files:
                raise KeyError(f"Missing auxiliary archive key: {key}")
        self.features = archive["features"].astype(np.float32)
        self.labels = archive["labels"].astype(np.int64)
        self.stable_keys = archive["stable_keys"].astype(str).tolist()
        self.feature_names = archive["feature_names"].astype(str).tolist()
        if self.features.ndim != 2:
            raise ValueError(f"Auxiliary features must be 2D: {self.features.shape}")
        if len(self.labels) != self.features.shape[0] or len(self.stable_keys) != self.features.shape[0]:
            raise ValueError("Auxiliary row count mismatch.")
        if not np.isfinite(self.features).all():
            raise ValueError(f"Non-finite auxiliary features: {path}")
        for index, key in enumerate(self.stable_keys):
            if key in self.key_to_index:
                raise ValueError(f"Duplicate auxiliary stable key: {key}")
            self.key_to_index[key] = index

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[1]) if self.enabled else 0

    def contains(self, key: str) -> bool:
        return not self.enabled or key in self.key_to_index

    def get(self, key: str, label: int) -> np.ndarray:
        if not self.enabled:
            return np.empty((0,), dtype=np.float32)
        index = self.key_to_index[key]
        if int(self.labels[index]) != int(label):
            raise ValueError(f"Auxiliary label mismatch for {key}: {self.labels[index]} != {label}")
        return self.features[index].copy()


def robust_standardize(features: torch.Tensor, protected_prefix: int = 0) -> torch.Tensor:
    if features.numel() == 0 or features.shape[0] <= 1:
        return features
    out = features.clone()
    start = min(max(0, protected_prefix), out.shape[1])
    if start < out.shape[1]:
        block = out[:, start:]
        mean = block.mean(dim=0, keepdim=True)
        std = block.std(dim=0, keepdim=True).clamp_min(1e-6)
        out[:, start:] = ((block - mean) / std).clamp(-8.0, 8.0)
    return out


def pair_bbox_normalize(graph_a: RawGraph, graph_b: RawGraph) -> tuple[Data, Data]:
    point_sets = [
        graph_a.face_uv_grid[..., 0:3].reshape(-1, 3),
        graph_b.face_uv_grid[..., 0:3].reshape(-1, 3),
    ]
    if graph_a.edge_u_grid.numel() > 0:
        point_sets.append(graph_a.edge_u_grid[..., 0:3].reshape(-1, 3))
    if graph_b.edge_u_grid.numel() > 0:
        point_sets.append(graph_b.edge_u_grid[..., 0:3].reshape(-1, 3))
    points = torch.cat(point_sets, dim=0)
    points = points[torch.isfinite(points).all(dim=1)]
    if points.numel() == 0:
        raise ValueError("No finite points found for pair-level normalization.")
    center = (points.min(dim=0).values + points.max(dim=0).values) * 0.5
    scale = ((points.max(dim=0).values - points.min(dim=0).values).max() * 0.5).clamp_min(1e-6)

    def convert(raw: RawGraph) -> Data:
        face = raw.face_uv_grid.clone()
        edge = raw.edge_u_grid.clone()
        face[..., 0:3] = (face[..., 0:3] - center) / scale
        if edge.numel() > 0:
            edge[..., 0:3] = (edge[..., 0:3] - center) / scale
        face_type_dim = max(0, raw.face_features.shape[1] - 20 * 2)
        edge_type_dim = max(0, raw.edge_features.shape[1] - 17 * 2)
        return Data(
            face_uv_grid=face,
            edge_u_grid=edge,
            edge_index=raw.edge_index.clone(),
            x=robust_standardize(raw.face_features, protected_prefix=face_type_dim),
            edge_attr=robust_standardize(raw.edge_features, protected_prefix=edge_type_dim),
            num_nodes=int(face.shape[0]),
        )

    return convert(graph_a), convert(graph_b)


@dataclass(frozen=True)
class PairRecord:
    body_one: str
    body_two: str
    label: int
    assembly_key: str
    pair_key: str
    stable_key: str


class PairDataset(Dataset):
    def __init__(
        self,
        pair_json: Path,
        graph_store: GraphStore,
        split_name: str,
        summary_output: Path,
        max_faces: int,
        max_edges: int,
        aux_store: AuxiliaryFeatureStore,
        swap_probability: float = 0.0,
    ) -> None:
        rows = load_json_records(pair_json)
        self.graph_store = graph_store
        self.aux_store = aux_store
        self.swap_probability = float(swap_probability)
        self.records: list[PairRecord] = []
        self.auxiliary_features: list[np.ndarray] = []
        skip_counts = Counter()

        for row in rows:
            body_one = str(row.get("body_one", "")).strip()
            body_two = str(row.get("body_two", "")).strip()
            label = parse_int(row.get("label"))
            key = stable_pair_key(row)
            record_a = resolve_graph_record(body_one, graph_store.graph_index)
            record_b = resolve_graph_record(body_two, graph_store.graph_index)
            if record_a is None or record_b is None:
                skip_counts["missing_graph"] += 1
                continue
            if label not in (0, 1):
                skip_counts["invalid_label"] += 1
                continue
            if max_faces > 0 and (record_a.num_faces > max_faces or record_b.num_faces > max_faces):
                skip_counts["too_many_faces"] += 1
                continue
            if max_edges > 0 and (record_a.num_edges > max_edges or record_b.num_edges > max_edges):
                skip_counts["too_many_edges"] += 1
                continue
            if not aux_store.contains(key):
                skip_counts["missing_auxiliary"] += 1
                continue
            self.records.append(
                PairRecord(
                    body_one=body_one,
                    body_two=body_two,
                    label=label,
                    assembly_key=str(row.get("assembly_key", "")),
                    pair_key=str(row.get("pair_key", "")),
                    stable_key=key,
                )
            )
            self.auxiliary_features.append(aux_store.get(key, label))

        if not self.records:
            raise RuntimeError(f"No usable records found for split={split_name}")

        labels = Counter(record.label for record in self.records)
        save_json(
            summary_output,
            {
                "split": split_name,
                "source_pair_json": str(pair_json),
                "source_count": len(rows),
                "resolved_count": len(self.records),
                "positive_count": labels.get(1, 0),
                "negative_count": labels.get(0, 0),
                "skip_counts": dict(skip_counts),
                "auxiliary_enabled": aux_store.enabled,
                "auxiliary_feature_dim": aux_store.feature_dim,
                "swap_probability": self.swap_probability,
            },
        )
        print(
            f"Resolved {split_name:10s}: {len(self.records):6d} | "
            f"pos={labels.get(1, 0):6d} neg={labels.get(0, 0):6d} | skips={dict(skip_counts)}"
        )

    def __len__(self) -> int:
        return len(self.records)

    def labels(self) -> list[int]:
        return [record.label for record in self.records]

    def metadata(self, index: int) -> PairRecord:
        return self.records[index]

    def __getitem__(self, index: int) -> tuple[Data, Data, torch.Tensor, float, int]:
        record = self.records[index]
        data_a, data_b = pair_bbox_normalize(
            self.graph_store.get(record.body_one),
            self.graph_store.get(record.body_two),
        )
        if self.swap_probability > 0.0 and random.random() < self.swap_probability:
            data_a, data_b = data_b, data_a
        auxiliary = torch.from_numpy(self.auxiliary_features[index]).float()
        return data_a, data_b, auxiliary, float(record.label), index


def collate_pairs(batch: list[tuple[Data, Data, torch.Tensor, float, int]]) -> tuple[Batch, Batch, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        Batch.from_data_list([item[0] for item in batch]),
        Batch.from_data_list([item[1] for item in batch]),
        torch.stack([item[2] for item in batch], dim=0),
        torch.tensor([item[3] for item in batch], dtype=torch.float32),
        torch.tensor([item[4] for item in batch], dtype=torch.long),
    )


class FaceGridCNN(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(7, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(16, hidden_dim),
            nn.SiLU(),
            nn.Dropout2d(dropout),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, face_uv_grid: torch.Tensor) -> torch.Tensor:
        x = face_uv_grid.permute(0, 3, 1, 2).contiguous()
        return self.network(x).flatten(1)


class EdgeGridCNN(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.network = nn.Sequential(
            nn.Conv1d(6, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv1d(64, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(16, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, edge_u_grid: torch.Tensor) -> torch.Tensor:
        if edge_u_grid.shape[0] == 0:
            return edge_u_grid.new_empty((0, self.hidden_dim))
        x = edge_u_grid.permute(0, 2, 1).contiguous()
        return self.network(x).flatten(1)


class UVNetGATv2Encoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        gat_heads: int,
        dropout: float,
        face_feature_dim: int,
        edge_feature_dim: int,
    ) -> None:
        super().__init__()
        if hidden_dim % gat_heads != 0:
            raise ValueError("hidden_dim must be divisible by gat_heads.")
        if hidden_dim % 16 != 0:
            raise ValueError("hidden_dim must be divisible by 16 for GroupNorm.")

        self.face_cnn = FaceGridCNN(hidden_dim, dropout)
        self.edge_cnn = EdgeGridCNN(hidden_dim, dropout)
        self.face_fusion = nn.Sequential(
            nn.Linear(hidden_dim + face_feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.edge_fusion = nn.Sequential(
            nn.Linear(hidden_dim + edge_feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.gat_layers = nn.ModuleList(
            [
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // gat_heads,
                    heads=gat_heads,
                    concat=True,
                    edge_dim=hidden_dim,
                    dropout=dropout,
                    add_self_loops=True,
                    fill_value="mean",
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_layers = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, data: Batch) -> torch.Tensor:
        node_h = self.face_fusion(torch.cat([self.face_cnn(data.face_uv_grid), data.x], dim=-1))
        edge_h = self.edge_fusion(torch.cat([self.edge_cnn(data.edge_u_grid), data.edge_attr], dim=-1))
        for gat, norm in zip(self.gat_layers, self.norm_layers):
            updated = gat(node_h, data.edge_index, edge_attr=edge_h)
            node_h = norm(node_h + self.dropout(F.silu(updated)))
        return node_h


class AttentionPool(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.score(x).squeeze(-1).masked_fill(~mask, torch.finfo(x.dtype).min)
        weights = torch.softmax(logits, dim=1).unsqueeze(-1)
        weights = weights * mask.float().unsqueeze(-1)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return (x * weights).sum(dim=1)


def limit_dense_nodes(h_dense: torch.Tensor, mask: torch.Tensor, max_nodes: int, training: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if max_nodes <= 0 or h_dense.size(1) <= max_nodes:
        return h_dense, mask
    selected_h = []
    selected_m = []
    for i in range(h_dense.size(0)):
        valid_idx = torch.nonzero(mask[i], as_tuple=False).flatten()
        if len(valid_idx) <= max_nodes:
            pad_count = max_nodes - len(valid_idx)
            pad = valid_idx[-1:].repeat(pad_count) if len(valid_idx) else torch.zeros(pad_count, dtype=torch.long, device=h_dense.device)
            idx = torch.cat([valid_idx, pad], dim=0) if pad_count else valid_idx
            selected_mask = torch.cat(
                [torch.ones(len(valid_idx), dtype=torch.bool, device=h_dense.device), torch.zeros(pad_count, dtype=torch.bool, device=h_dense.device)],
                dim=0,
            )
        elif training:
            idx = valid_idx[torch.randperm(len(valid_idx), device=h_dense.device)[:max_nodes]]
            selected_mask = torch.ones(max_nodes, dtype=torch.bool, device=h_dense.device)
        else:
            idx = valid_idx[torch.linspace(0, len(valid_idx) - 1, max_nodes, device=h_dense.device).long()]
            selected_mask = torch.ones(max_nodes, dtype=torch.bool, device=h_dense.device)
        selected_h.append(h_dense[i, idx, :])
        selected_m.append(selected_mask)
    return torch.stack(selected_h, dim=0), torch.stack(selected_m, dim=0)


class PairClassifier(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        gat_heads: int,
        cross_heads: int,
        dropout: float,
        face_feature_dim: int,
        edge_feature_dim: int,
        max_cross_nodes: int,
        auxiliary_feature_dim: int,
        auxiliary_hidden_dim: int,
        auxiliary_mean: torch.Tensor,
        auxiliary_std: torch.Tensor,
    ) -> None:
        super().__init__()
        if hidden_dim % cross_heads != 0:
            raise ValueError("hidden_dim must be divisible by cross_heads.")
        self.encoder = UVNetGATv2Encoder(hidden_dim, num_layers, gat_heads, dropout, face_feature_dim, edge_feature_dim)
        self.cross_attention = nn.MultiheadAttention(hidden_dim, cross_heads, dropout=dropout, batch_first=True)
        self.cross_norm_a = nn.LayerNorm(hidden_dim)
        self.cross_norm_b = nn.LayerNorm(hidden_dim)
        self.pool = AttentionPool(hidden_dim)
        self.max_cross_nodes = max_cross_nodes
        self.use_auxiliary = auxiliary_feature_dim > 0
        self.register_buffer("auxiliary_mean", auxiliary_mean.float())
        self.register_buffer("auxiliary_std", auxiliary_std.float().clamp_min(1e-6))
        self.auxiliary_mlp = nn.Sequential(
            nn.Linear(max(1, auxiliary_feature_dim), auxiliary_hidden_dim),
            nn.LayerNorm(auxiliary_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(auxiliary_hidden_dim, auxiliary_hidden_dim),
            nn.SiLU(),
        )
        pair_dim = hidden_dim * 4
        classifier_dim = pair_dim + (auxiliary_hidden_dim if self.use_auxiliary else 0)
        self.classifier = nn.Sequential(
            nn.Linear(classifier_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode_dense(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        nodes = self.encoder(batch)
        dense, mask = to_dense_batch(nodes, batch.batch)
        return limit_dense_nodes(dense, mask, self.max_cross_nodes, self.training)

    def forward(self, batch_a: Batch, batch_b: Batch, auxiliary: torch.Tensor) -> torch.Tensor:
        seq_a, mask_a = self.encode_dense(batch_a)
        seq_b, mask_b = self.encode_dense(batch_b)
        cross_a, _ = self.cross_attention(seq_a, seq_b, seq_b, key_padding_mask=~mask_b, need_weights=False)
        cross_b, _ = self.cross_attention(seq_b, seq_a, seq_a, key_padding_mask=~mask_a, need_weights=False)
        seq_a = self.cross_norm_a(seq_a + cross_a)
        seq_b = self.cross_norm_b(seq_b + cross_b)
        z_a = self.pool(seq_a, mask_a)
        z_b = self.pool(seq_b, mask_b)
        pair_h = torch.cat([z_a, z_b, torch.abs(z_a - z_b), z_a * z_b], dim=-1)
        if self.use_auxiliary:
            aux = ((auxiliary - self.auxiliary_mean) / self.auxiliary_std).clamp(-8.0, 8.0)
            pair_h = torch.cat([pair_h, self.auxiliary_mlp(aux)], dim=-1)
        return self.classifier(pair_h).squeeze(-1)


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    pos = int((labels == 1).sum())
    neg = int((labels == 0).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def compute_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    predictions = (scores >= threshold).astype(np.int64)
    labels = labels.astype(np.int64)
    tp = int(((predictions == 1) & (labels == 1)).sum())
    tn = int(((predictions == 0) & (labels == 0)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    balanced_acc = 0.5 * (recall + specificity)
    return {
        "threshold": float(threshold),
        "acc": float((tp + tn) / max(1, len(labels))),
        "balanced_acc": float(balanced_acc),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "auc": binary_auc(labels, scores),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def select_threshold(labels: np.ndarray, scores: np.ndarray, metric_name: str) -> tuple[float, dict[str, float | int]]:
    best_threshold = 0.5
    best_metrics = compute_metrics(labels, scores, best_threshold)
    best_value = float(best_metrics[metric_name])
    for threshold in np.arange(0.05, 0.951, 0.01):
        metrics = compute_metrics(labels, scores, float(threshold))
        value = float(metrics[metric_name])
        if value > best_value + 1e-12 or (abs(value - best_value) <= 1e-12 and abs(float(threshold) - 0.5) < abs(best_threshold - 0.5)):
            best_value = value
            best_threshold = float(threshold)
            best_metrics = metrics
    return best_threshold, best_metrics


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool, pos_weight: torch.Tensor | None, description: str) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_indices: list[np.ndarray] = []
    for batch_a, batch_b, auxiliary, labels, indices in tqdm(loader, desc=description, dynamic_ncols=True, leave=False):
        batch_a = batch_a.to(device, non_blocking=True)
        batch_b = batch_b.to(device, non_blocking=True)
        auxiliary = auxiliary.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
            logits = model(batch_a, batch_b, auxiliary)
            loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
        scores = torch.sigmoid(logits)
        total_loss += float(loss.item()) * labels.numel()
        total_count += labels.numel()
        all_scores.append(scores.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
        all_indices.append(indices.detach().cpu().numpy())
    return total_loss / max(1, total_count), np.concatenate(all_labels), np.concatenate(all_scores), np.concatenate(all_indices)


def make_train_loader(dataset: PairDataset, batch_size: int, num_workers: int, seed: int, balanced_sampling: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    if balanced_sampling:
        labels = dataset.labels()
        counts = Counter(labels)
        weights = torch.tensor([1.0 / counts[label] for label in labels], dtype=torch.double)
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True, generator=generator)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, collate_fn=collate_pairs, pin_memory=torch.cuda.is_available())
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator, num_workers=num_workers, collate_fn=collate_pairs, pin_memory=torch.cuda.is_available())


def append_history(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_predictions(path: Path, dataset: PairDataset, labels: np.ndarray, scores: np.ndarray, indices: np.ndarray, threshold: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["dataset_index", "assembly_key", "pair_key", "stable_key", "body_one", "body_two", "label", "score", "threshold", "prediction"],
        )
        writer.writeheader()
        for label, score, index in zip(labels, scores, indices):
            record = dataset.metadata(int(index))
            writer.writerow(
                {
                    "dataset_index": int(index),
                    "assembly_key": record.assembly_key,
                    "pair_key": record.pair_key,
                    "stable_key": record.stable_key,
                    "body_one": record.body_one,
                    "body_two": record.body_two,
                    "label": int(label),
                    "score": float(score),
                    "threshold": float(threshold),
                    "prediction": int(score >= threshold),
                }
            )


def infer_feature_dims(graph_store: GraphStore) -> tuple[int, int]:
    sample_key = next(iter(graph_store.graph_index))
    sample = graph_store.get(sample_key)
    return int(sample.face_features.shape[1]), int(sample.edge_features.shape[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Improved UV-NET + GATv2 + cross-attention pair classifier with optional auxiliary-48 fusion.")
    parser.add_argument("--train_pairs", type=Path, required=True)
    parser.add_argument("--val_pairs", type=Path, required=True)
    parser.add_argument("--test_pairs", type=Path, required=True)
    parser.add_argument("--graph_manifest_csv", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--train_aux_features", type=Path, default=None)
    parser.add_argument("--val_aux_features", type=Path, default=None)
    parser.add_argument("--test_aux_features", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=192)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--gat_heads", type=int, default=4)
    parser.add_argument("--cross_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-5)
    parser.add_argument("--max_faces", type=int, default=768)
    parser.add_argument("--max_edges", type=int, default=20000)
    parser.add_argument("--max_cross_nodes", type=int, default=384)
    parser.add_argument("--graph_cache_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--best_metric", choices=["auc", "balanced_acc", "acc", "f1"], default="auc")
    parser.add_argument("--threshold_metric", choices=["balanced_acc", "acc", "f1"], default="balanced_acc")
    parser.add_argument("--balanced_sampling", action="store_true", default=True)
    parser.add_argument("--no_balanced_sampling", dest="balanced_sampling", action="store_false")
    parser.add_argument("--use_pos_weight", action="store_true")
    parser.add_argument("--swap_probability", type=float, default=0.5)
    parser.add_argument("--disable_amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.0 <= args.swap_probability <= 1.0:
        raise ValueError("swap_probability must be between 0 and 1.")
    aux_paths = [args.train_aux_features, args.val_aux_features, args.test_aux_features]
    if any(path is None for path in aux_paths) and any(path is not None for path in aux_paths):
        raise ValueError("Provide all three auxiliary feature paths, or none of them.")

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = not args.disable_amp
    started_at = time.perf_counter()

    print("=" * 100)
    print("IMPROVED UV-NET + FULL INTRINSIC FUSION + GATV2 + CROSS-ATTENTION + OPTIONAL AUX")
    print("=" * 100)
    print(f"Device             : {device}")
    print(f"Output dir         : {args.output_dir}")
    print(f"Auxiliary enabled  : {args.train_aux_features is not None}")
    print(f"Best metric        : {args.best_metric}")
    print(f"Threshold metric   : {args.threshold_metric}")
    print(f"Balanced sampling  : {args.balanced_sampling}")
    print(f"Loss pos_weight    : {args.use_pos_weight}")
    print(f"Swap probability   : {args.swap_probability}")
    print("=" * 100)

    graph_index = build_graph_index(args.graph_manifest_csv)
    graph_store = GraphStore(graph_index, cache_size=args.graph_cache_size)
    face_feature_dim, edge_feature_dim = infer_feature_dims(graph_store)
    print(f"Indexed graph keys : {len(graph_index)}")
    print(f"Face feature dim   : {face_feature_dim} (full intrinsic, not type-only)")
    print(f"Edge feature dim   : {edge_feature_dim} (full intrinsic, not type-only)")

    train_aux = AuxiliaryFeatureStore(args.train_aux_features)
    val_aux = AuxiliaryFeatureStore(args.val_aux_features)
    test_aux = AuxiliaryFeatureStore(args.test_aux_features)
    if train_aux.enabled and (train_aux.feature_names != val_aux.feature_names or train_aux.feature_names != test_aux.feature_names):
        raise ValueError("Auxiliary feature schemas differ across splits.")

    train_dataset = PairDataset(args.train_pairs, graph_store, "train", args.output_dir / "train_resolution_summary.json", args.max_faces, args.max_edges, train_aux, args.swap_probability)
    val_dataset = PairDataset(args.val_pairs, graph_store, "validation", args.output_dir / "validation_resolution_summary.json", args.max_faces, args.max_edges, val_aux)
    test_dataset = PairDataset(args.test_pairs, graph_store, "test", args.output_dir / "test_resolution_summary.json", args.max_faces, args.max_edges, test_aux)

    if train_aux.enabled:
        aux_matrix = np.stack(train_dataset.auxiliary_features, axis=0).astype(np.float32)
        auxiliary_mean = torch.from_numpy(aux_matrix.mean(axis=0))
        auxiliary_std = torch.from_numpy(aux_matrix.std(axis=0))
    else:
        auxiliary_mean = torch.zeros(0)
        auxiliary_std = torch.ones(0)

    train_loader = make_train_loader(train_dataset, args.batch_size, args.num_workers, args.seed, args.balanced_sampling)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_pairs, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_pairs, pin_memory=torch.cuda.is_available())

    model = PairClassifier(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        gat_heads=args.gat_heads,
        cross_heads=args.cross_heads,
        dropout=args.dropout,
        face_feature_dim=face_feature_dim,
        edge_feature_dim=edge_feature_dim,
        max_cross_nodes=args.max_cross_nodes,
        auxiliary_feature_dim=train_aux.feature_dim,
        auxiliary_hidden_dim=max(64, args.hidden_dim // 2),
        auxiliary_mean=auxiliary_mean,
        auxiliary_std=auxiliary_std,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    counts = Counter(train_dataset.labels())
    pos_weight = None
    if args.use_pos_weight:
        pos_weight = torch.tensor(float(counts.get(0, 1) / max(1, counts.get(1, 1))), dtype=torch.float32, device=device)
    best_value = -math.inf
    best_auc = -math.inf
    best_epoch = 0
    stale_epochs = 0
    history_path = args.output_dir / "training_history.csv"
    if history_path.exists():
        history_path.unlink()

    train_started_at = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started_at = time.perf_counter()
        model.train()
        loss_sum = 0.0
        total = 0
        correct = 0
        for batch_a, batch_b, auxiliary, labels, _ in tqdm(train_loader, desc=f"Training epoch {epoch:03d}", dynamic_ncols=True):
            batch_a = batch_a.to(device, non_blocking=True)
            batch_b = batch_b.to(device, non_blocking=True)
            auxiliary = auxiliary.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
                logits = model(batch_a, batch_b, auxiliary)
                loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            scores = torch.sigmoid(logits.detach())
            loss_sum += float(loss.item()) * labels.numel()
            correct += int(((scores >= 0.5).float() == labels).sum().item())
            total += labels.numel()

        train_loss = loss_sum / max(1, total)
        train_acc = correct / max(1, total)
        val_loss, val_labels, val_scores, _ = evaluate(model, val_loader, device, use_amp, pos_weight, f"Validation epoch {epoch:03d}")
        val_metrics = compute_metrics(val_labels, val_scores, 0.5)
        current_value = float(val_metrics[args.best_metric])
        current_auc = float(val_metrics["auc"])
        if math.isnan(current_value):
            current_value = -math.inf
        if math.isnan(current_auc):
            current_auc = -math.inf

        improved = current_value > best_value + 1e-12 or (abs(current_value - best_value) <= 1e-12 and current_auc > best_auc + 1e-12)
        if improved:
            best_value = current_value
            best_auc = current_auc
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_metric": args.best_metric,
                    "best_value": best_value,
                    "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                },
                args.output_dir / "best_model.pt",
            )
        else:
            stale_epochs += 1

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc_05": train_acc,
            "val_loss": val_loss,
            "val_acc_05": val_metrics["acc"],
            "val_balanced_acc_05": val_metrics["balanced_acc"],
            "val_f1_05": val_metrics["f1"],
            "val_auc": val_metrics["auc"],
            "best_epoch": best_epoch,
            "epoch_elapsed_seconds": time.perf_counter() - epoch_started_at,
        }
        append_history(history_path, row)
        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.6f} train_acc={train_acc:.4f} | "
            f"val_acc={float(val_metrics['acc']):.4f} val_bacc={float(val_metrics['balanced_acc']):.4f} "
            f"val_f1={float(val_metrics['f1']):.4f} val_auc={float(val_metrics['auc']):.4f} | best_epoch={best_epoch}"
        )
        if args.patience > 0 and stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    train_dataset.swap_probability = 0.0
    checkpoint = torch.load(args.output_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    train_eval_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_pairs, pin_memory=torch.cuda.is_available())

    train_loss, train_labels, train_scores, train_indices = evaluate(model, train_eval_loader, device, use_amp, pos_weight, "Final train")
    val_loss, val_labels, val_scores, val_indices = evaluate(model, val_loader, device, use_amp, pos_weight, "Final validation")
    test_loss, test_labels, test_scores, test_indices = evaluate(model, test_loader, device, use_amp, pos_weight, "Final test")

    selected_threshold, val_selected = select_threshold(val_labels, val_scores, args.threshold_metric)
    train_default = compute_metrics(train_labels, train_scores, 0.5)
    train_selected = compute_metrics(train_labels, train_scores, selected_threshold)
    val_default = compute_metrics(val_labels, val_scores, 0.5)
    test_default = compute_metrics(test_labels, test_scores, 0.5)
    test_selected = compute_metrics(test_labels, test_scores, selected_threshold)

    save_predictions(args.output_dir / "train_predictions.csv", train_dataset, train_labels, train_scores, train_indices, selected_threshold)
    save_predictions(args.output_dir / "validation_predictions.csv", val_dataset, val_labels, val_scores, val_indices, selected_threshold)
    save_predictions(args.output_dir / "test_predictions.csv", test_dataset, test_labels, test_scores, test_indices, selected_threshold)

    training_elapsed = time.perf_counter() - train_started_at
    total_elapsed = time.perf_counter() - started_at
    save_json(
        args.output_dir / "final_metrics.json",
        {
            "best_epoch": best_epoch,
            "best_metric": args.best_metric,
            "best_value": best_value,
            "model_variant": "uvnet_full_intrinsic_gatv2_cross_attention_aux_optional_attention_pool",
            "face_feature_dim": face_feature_dim,
            "edge_feature_dim": edge_feature_dim,
            "auxiliary_enabled": train_aux.enabled,
            "auxiliary_feature_dim": train_aux.feature_dim,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "test_loss": test_loss,
            "selected_threshold_from_validation": selected_threshold,
            "threshold_selection_metric": args.threshold_metric,
            "train_metrics_threshold_05": train_default,
            "train_metrics_selected_threshold": train_selected,
            "validation_metrics_threshold_05": val_default,
            "validation_metrics_selected_threshold": val_selected,
            "test_metrics_threshold_05": test_default,
            "test_metrics_selected_threshold": test_selected,
            "training_elapsed_seconds": training_elapsed,
            "total_elapsed_seconds": total_elapsed,
            "training_elapsed_hms": time.strftime("%H:%M:%S", time.gmtime(training_elapsed)),
            "total_elapsed_hms": time.strftime("%H:%M:%S", time.gmtime(total_elapsed)),
            "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        },
    )
    print("=" * 100)
    print("TRAINING DONE")
    print("=" * 100)
    print(f"Best epoch              : {best_epoch}")
    print(f"Selected threshold      : {selected_threshold:.4f}")
    print(f"Validation acc selected : {float(val_selected['acc']):.4f}")
    print(f"Validation bacc selected: {float(val_selected['balanced_acc']):.4f}")
    print(f"Validation auc          : {float(val_selected['auc']):.4f}")
    print(f"Test acc @0.5           : {float(test_default['acc']):.4f}")
    print(f"Test acc selected       : {float(test_selected['acc']):.4f}")
    print(f"Test bacc selected      : {float(test_selected['balanced_acc']):.4f}")
    print(f"Test f1 selected        : {float(test_selected['f1']):.4f}")
    print(f"Output dir              : {args.output_dir}")
    print("=" * 100)


if __name__ == "__main__":
    main()
