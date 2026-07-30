from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATv2Conv, global_mean_pool
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from project_utils import load_project_config
from manifest_integrity import ensure_manifest_ready


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def resolve_path(raw_path: str, manifest_path: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path

    candidates = (Path.cwd() / path, manifest_path.parent / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


@dataclass(frozen=True)
class GraphRecord:
    path: Path
    num_faces: int
    num_edges: int


def parse_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def build_graph_index(manifest_path: Path) -> dict[str, GraphRecord]:
    index: dict[str, GraphRecord] = {}

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        if "graph_path" not in columns:
            raise KeyError(f"graph_path column not found: {columns}")
        if "body_id" not in columns:
            raise KeyError(
                "body_id column not found after automatic manifest repair."
            )

        for row in reader:
            if str(row.get("status", "OK")).upper() != "OK":
                continue

            raw_path = str(row.get("graph_path", "")).strip()
            if not raw_path:
                continue

            graph_path = resolve_path(raw_path, manifest_path)
            if not graph_path.exists():
                continue

            body_id = str(row.get("body_id", "")).strip()
            if not body_id:
                raise ValueError(f"Empty body_id for graph path: {graph_path}")
            if body_id in index:
                raise ValueError(f"Duplicate body_id in graph manifest: {body_id}")
            index[body_id] = GraphRecord(
                path=graph_path,
                num_faces=parse_int(row.get("num_faces")),
                num_edges=parse_int(row.get("num_edges")),
            )

    if not index:
        raise RuntimeError("No valid graph paths were indexed.")

    return index


@dataclass
class RawGraph:
    face_uv_grid: torch.Tensor
    edge_u_grid: torch.Tensor
    edge_index: torch.Tensor


class GraphStore:
    def __init__(
        self,
        graph_index: dict[str, GraphRecord],
        cache_size: int,
    ) -> None:
        self.graph_index = graph_index
        self.cache_size = max(0, cache_size)
        self.cache: OrderedDict[str, RawGraph] = OrderedDict()

    def get(self, body_id: str) -> RawGraph:
        cached = self.cache.get(body_id)
        if cached is not None:
            self.cache.move_to_end(body_id)
            return cached

        record = self.graph_index.get(body_id)
        if record is None:
            raise KeyError(f"Graph not found for body_id={body_id}")

        graph = torch.load(record.path, map_location="cpu", weights_only=False)
        face_uv_grid = graph.face_uv_grid.detach().float().contiguous()
        edge_u_grid = graph.edge_u_grid.detach().float().contiguous()
        edge_index = graph.edge_index.detach().long().contiguous()

        if face_uv_grid.ndim != 4 or tuple(face_uv_grid.shape[1:]) != (10, 10, 7):
            raise ValueError(f"Invalid face grid for {body_id}: {tuple(face_uv_grid.shape)}")
        if edge_u_grid.ndim != 3 or tuple(edge_u_grid.shape[1:]) != (10, 6):
            raise ValueError(f"Invalid edge grid for {body_id}: {tuple(edge_u_grid.shape)}")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"Invalid edge index for {body_id}: {tuple(edge_index.shape)}")
        if edge_index.shape[1] != edge_u_grid.shape[0]:
            raise ValueError(
                f"Edge count mismatch for {body_id}: "
                f"edge_index={edge_index.shape[1]}, edge_grid={edge_u_grid.shape[0]}"
            )
        if not torch.isfinite(face_uv_grid).all():
            raise ValueError(f"Non-finite face grid for {body_id}")
        if not torch.isfinite(edge_u_grid).all():
            raise ValueError(f"Non-finite edge grid for {body_id}")

        raw = RawGraph(
            face_uv_grid=face_uv_grid,
            edge_u_grid=edge_u_grid,
            edge_index=edge_index,
        )

        if self.cache_size > 0:
            self.cache[body_id] = raw
            self.cache.move_to_end(body_id)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

        return raw


def independent_bbox_normalize(
    graph_a: RawGraph,
    graph_b: RawGraph,
) -> tuple[Data, Data]:
    def convert(raw: RawGraph) -> Data:
        point_sets = [
            raw.face_uv_grid[..., 0:3].reshape(-1, 3),
        ]

        if raw.edge_u_grid.numel() > 0:
            point_sets.append(
                raw.edge_u_grid[..., 0:3].reshape(-1, 3)
            )

        all_points = torch.cat(point_sets, dim=0)
        finite_points = all_points[
            torch.isfinite(all_points).all(dim=1)
        ]

        if finite_points.numel() == 0:
            raise ValueError(
                "No finite points found for independent normalization."
            )

        bbox_min = finite_points.min(dim=0).values
        bbox_max = finite_points.max(dim=0).values
        center = (bbox_min + bbox_max) * 0.5
        scale = (
            (bbox_max - bbox_min).max() * 0.5
        ).clamp_min(1e-6)

        face = raw.face_uv_grid.clone()
        edge = raw.edge_u_grid.clone()

        face[..., 0:3] = (
            face[..., 0:3] - center
        ) / scale

        if edge.numel() > 0:
            edge[..., 0:3] = (
                edge[..., 0:3] - center
            ) / scale

        return Data(
            face_uv_grid=face,
            edge_u_grid=edge,
            edge_index=raw.edge_index.clone(),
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

    @property
    def stable_key(self) -> str:
        if self.pair_key:
            return self.pair_key
        ordered = sorted((self.body_one, self.body_two))
        return f"{self.assembly_key}::{ordered[0]}::{ordered[1]}"


class InterfaceFeatureStore:
    def __init__(self, feature_path: Path) -> None:
        if not feature_path.exists():
            raise FileNotFoundError(f"Interface feature file not found: {feature_path}")
        archive = np.load(feature_path, allow_pickle=False)
        features = archive["features"].astype(np.float32, copy=False)
        stable_keys = archive["stable_keys"].astype(str)
        feature_names = archive["feature_names"].astype(str)
        if features.ndim != 2:
            raise ValueError(f"Invalid interface feature matrix: {features.shape}")
        if features.shape[0] != stable_keys.shape[0]:
            raise ValueError("Interface feature key count does not match feature row count.")
        if not np.isfinite(features).all():
            raise ValueError(f"Non-finite interface features found: {feature_path}")
        self.features = features
        self.feature_names = feature_names.tolist()
        self.key_to_index = {key: index for index, key in enumerate(stable_keys.tolist())}
        self.swap_index_pairs: list[tuple[int, int]] = []
        name_to_index = {name: index for index, name in enumerate(self.feature_names)}
        for name, index_a in name_to_index.items():
            if not name.endswith("_a"):
                continue
            paired_name = f"{name[:-2]}_b"
            index_b = name_to_index.get(paired_name)
            if index_b is not None:
                self.swap_index_pairs.append((index_a, index_b))

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[1])

    def get(self, stable_key: str, swapped: bool = False) -> torch.Tensor:
        index = self.key_to_index.get(stable_key)
        if index is None:
            raise KeyError(f"Interface features not found for pair key: {stable_key}")
        values = self.features[index].copy()
        if swapped:
            for index_a, index_b in self.swap_index_pairs:
                values[index_a], values[index_b] = values[index_b], values[index_a]
        return torch.from_numpy(values)


class PairDataset(Dataset):
    def __init__(
        self,
        pair_json: Path,
        graph_store: GraphStore,
        max_faces: int,
        max_edges: int,
        split_name: str,
        summary_output: Path,
        interface_feature_path: Path,
        swap_probability: float = 0.0,
    ) -> None:
        rows = load_json(pair_json)
        if not isinstance(rows, list):
            raise TypeError(f"{pair_json} must contain a JSON list.")

        self.graph_store = graph_store
        self.interface_features = InterfaceFeatureStore(interface_feature_path)
        self.swap_probability = float(swap_probability)
        self.records: list[PairRecord] = []
        skip_counts = Counter()

        for row in rows:
            body_one = str(row.get("body_one", "")).strip()
            body_two = str(row.get("body_two", "")).strip()
            label = parse_int(row.get("label"))

            record_a = graph_store.graph_index.get(body_one)
            record_b = graph_store.graph_index.get(body_two)
            if record_a is None or record_b is None:
                skip_counts["missing_graph"] += 1
                continue
            if label not in (0, 1):
                skip_counts["invalid_label"] += 1
                continue
            if max_faces > 0 and (
                record_a.num_faces > max_faces or record_b.num_faces > max_faces
            ):
                skip_counts["too_many_faces"] += 1
                continue
            if max_edges > 0 and (
                record_a.num_edges > max_edges or record_b.num_edges > max_edges
            ):
                skip_counts["too_many_edges"] += 1
                continue

            self.records.append(
                PairRecord(
                    body_one=body_one,
                    body_two=body_two,
                    label=label,
                    assembly_key=str(row.get("assembly_key", "")),
                    pair_key=str(row.get("pair_key", "")),
                )
            )

        if not self.records:
            raise RuntimeError(f"No usable records found for split={split_name}")

        labels = Counter(record.label for record in self.records)
        summary = {
            "split": split_name,
            "source_pair_json": str(pair_json),
            "source_count": len(rows),
            "resolved_count": len(self.records),
            "positive_count": labels.get(1, 0),
            "negative_count": labels.get(0, 0),
            "skip_counts": dict(skip_counts),
            "max_faces": max_faces,
            "max_edges": max_edges,
            "swap_probability": self.swap_probability,
            "interface_feature_path": str(interface_feature_path),
            "interface_feature_dim": self.interface_features.feature_dim,
        }
        save_json(summary_output, summary)

        print(
            f"Resolved {split_name:10s}: {len(self.records):6d} | "
            f"pos={labels.get(1, 0):6d} neg={labels.get(0, 0):6d} | "
            f"skips={dict(skip_counts)}"
        )

    def __len__(self) -> int:
        return len(self.records)

    def labels(self) -> list[int]:
        return [record.label for record in self.records]

    def metadata(self, index: int) -> PairRecord:
        return self.records[index]

    def __getitem__(self, index: int) -> tuple[Data, Data, torch.Tensor, float, int]:
        record = self.records[index]
        raw_a = self.graph_store.get(record.body_one)
        raw_b = self.graph_store.get(record.body_two)
        data_a, data_b = independent_bbox_normalize(raw_a, raw_b)
        should_swap = (
            self.swap_probability > 0.0
            and random.random() < self.swap_probability
        )
        if should_swap:
            data_a, data_b = data_b, data_a
        auxiliary_features = self.interface_features.get(
            record.stable_key,
            swapped=should_swap,
        )

        return data_a, data_b, auxiliary_features, float(record.label), index


def collate_pairs(
    batch: list[tuple[Data, Data, torch.Tensor, float, int]],
) -> tuple[Batch, Batch, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_a = Batch.from_data_list([item[0] for item in batch])
    batch_b = Batch.from_data_list([item[1] for item in batch])
    auxiliary_features = torch.stack([item[2] for item in batch], dim=0)
    labels = torch.tensor([item[3] for item in batch], dtype=torch.float32)
    indices = torch.tensor([item[4] for item in batch], dtype=torch.long)
    return batch_a, batch_b, auxiliary_features, labels, indices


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


class PureUVNetGATv2Encoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        gat_heads: int,
        dropout: float,
        use_grid_cnn: bool = True,
        use_edge_path: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim % gat_heads != 0:
            raise ValueError("hidden_dim must be divisible by gat_heads.")
        if hidden_dim % 16 != 0:
            raise ValueError("hidden_dim must be divisible by 16 for GroupNorm.")

        self.use_grid_cnn = use_grid_cnn
        self.use_edge_path = use_edge_path
        self.face_cnn = FaceGridCNN(hidden_dim, dropout)
        self.edge_cnn = EdgeGridCNN(hidden_dim, dropout)
        self.face_fallback = nn.Linear(7, hidden_dim)
        self.edge_fallback = nn.Linear(6, hidden_dim)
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
        self.norm_layers = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, data: Batch) -> torch.Tensor:
        if self.use_grid_cnn:
            node_h = self.face_cnn(data.face_uv_grid)
            edge_h = self.edge_cnn(data.edge_u_grid)
        else:
            node_h = self.face_fallback(data.face_uv_grid.mean(dim=(1, 2)))
            if data.edge_u_grid.shape[0] == 0:
                edge_h = data.edge_u_grid.new_empty((0, node_h.shape[-1]))
            else:
                edge_h = self.edge_fallback(data.edge_u_grid.mean(dim=1))

        if not self.use_edge_path:
            edge_h = torch.zeros_like(edge_h)

        for gat, norm in zip(self.gat_layers, self.norm_layers):
            updated = gat(node_h, data.edge_index, edge_attr=edge_h)
            node_h = norm(node_h + self.dropout(F.silu(updated)))

        return node_h


class GlobalMeanGraphPooling(nn.Module):
    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        graph_batch = torch.zeros(
            node_features.shape[0],
            dtype=torch.long,
            device=node_features.device,
        )
        return global_mean_pool(node_features, graph_batch).squeeze(0)


class GlobalMaxGraphPooling(nn.Module):
    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        return node_features.max(dim=0).values


class CADInterfacePairClassifier(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        gat_heads: int,
        cross_heads: int,
        dropout: float,
        auxiliary_dim: int,
        auxiliary_hidden_dim: int,
        auxiliary_mean: torch.Tensor,
        auxiliary_std: torch.Tensor,
        use_cross_attention: bool = True,
        use_edge_path: bool = True,
        use_grid_cnn: bool = True,
        use_auxiliary_features: bool = True,
        pooling_type: str = "mean",
    ) -> None:
        super().__init__()
        if hidden_dim % cross_heads != 0:
            raise ValueError("hidden_dim must be divisible by cross_heads.")
        if auxiliary_dim <= 0:
            raise ValueError("auxiliary_dim must be positive.")

        self.use_cross_attention = use_cross_attention
        self.use_auxiliary_features = use_auxiliary_features
        self.encoder = PureUVNetGATv2Encoder(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            gat_heads=gat_heads,
            dropout=dropout,
            use_grid_cnn=use_grid_cnn,
            use_edge_path=use_edge_path,
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=cross_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm_a = nn.LayerNorm(hidden_dim)
        self.cross_norm_b = nn.LayerNorm(hidden_dim)
        if pooling_type == "mean":
            self.graph_pool = GlobalMeanGraphPooling()
        elif pooling_type == "max":
            self.graph_pool = GlobalMaxGraphPooling()
        else:
            raise ValueError(f"Unsupported pooling_type: {pooling_type}")
        self.register_buffer("auxiliary_mean", auxiliary_mean.float())
        self.register_buffer("auxiliary_std", auxiliary_std.float().clamp_min(1e-6))
        self.auxiliary_mlp = nn.Sequential(
            nn.Linear(auxiliary_dim, auxiliary_hidden_dim),
            nn.LayerNorm(auxiliary_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(auxiliary_hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        batch_a: Batch,
        batch_b: Batch,
        auxiliary_features: torch.Tensor,
    ) -> torch.Tensor:
        nodes_a = self.encoder(batch_a)
        nodes_b = self.encoder(batch_b)
        normalized_auxiliary = (
            auxiliary_features - self.auxiliary_mean
        ) / self.auxiliary_std
        normalized_auxiliary = normalized_auxiliary.clamp(-8.0, 8.0)
        auxiliary_h = self.auxiliary_mlp(normalized_auxiliary)
        if not self.use_auxiliary_features:
            auxiliary_h = torch.zeros_like(auxiliary_h)
        logits: list[torch.Tensor] = []

        for pair_index in range(batch_a.num_graphs):
            start_a = int(batch_a.ptr[pair_index].item())
            end_a = int(batch_a.ptr[pair_index + 1].item())
            start_b = int(batch_b.ptr[pair_index].item())
            end_b = int(batch_b.ptr[pair_index + 1].item())

            seq_a = nodes_a[start_a:end_a].unsqueeze(0)
            seq_b = nodes_b[start_b:end_b].unsqueeze(0)

            if self.use_cross_attention:
                cross_a, _ = self.cross_attention(seq_a, seq_b, seq_b, need_weights=False)
                cross_b, _ = self.cross_attention(seq_b, seq_a, seq_a, need_weights=False)
                seq_a = self.cross_norm_a(seq_a + cross_a)
                seq_b = self.cross_norm_b(seq_b + cross_b)

            z_a = self.graph_pool(seq_a.squeeze(0))
            z_b = self.graph_pool(seq_b.squeeze(0))
            graph_pair_h = torch.cat(
                [z_a, z_b, torch.abs(z_a - z_b), z_a * z_b],
                dim=-1,
            )
            fused_h = torch.cat([graph_pair_h, auxiliary_h[pair_index]], dim=-1)
            logits.append(self.classifier(fused_h).squeeze(-1))

        return torch.stack(logits)


def load_compatible_baseline_weights(
    model: nn.Module,
    checkpoint_path: Path,
) -> dict[str, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_state = checkpoint.get("model_state_dict", checkpoint)
    target_state = model.state_dict()
    compatible = {
        key: value
        for key, value in source_state.items()
        if key in target_state and target_state[key].shape == value.shape
    }
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    return {
        "loaded_parameter_tensors": len(compatible),
        "missing_parameter_tensors": len(missing),
        "unexpected_parameter_tensors": len(unexpected),
    }

def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    positive_count = int((labels == 1).sum())
    negative_count = int((labels == 0).sum())
    if positive_count == 0 or negative_count == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)

    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = 0.5 * ((start + 1) + end)
        ranks[order[start:end]] = average_rank
        start = end

    positive_rank_sum = ranks[labels == 1].sum()
    auc = (
        positive_rank_sum - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)
    return float(auc)


def compute_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    predictions = (scores >= threshold).astype(np.int64)
    labels = labels.astype(np.int64)

    tp = int(((predictions == 1) & (labels == 1)).sum())
    tn = int(((predictions == 0) & (labels == 0)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())
    total = max(1, len(labels))

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)

    return {
        "threshold": float(threshold),
        "acc": float((tp + tn) / total),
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


def select_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    metric_name: str,
) -> tuple[float, dict[str, float | int]]:
    best_threshold = 0.5
    best_metrics = compute_metrics(labels, scores, best_threshold)
    best_value = float(best_metrics[metric_name])

    for threshold in np.arange(0.05, 0.951, 0.01):
        metrics = compute_metrics(labels, scores, float(threshold))
        value = float(metrics[metric_name])
        if value > best_value + 1e-12:
            best_value = value
            best_threshold = float(threshold)
            best_metrics = metrics
        elif abs(value - best_value) <= 1e-12:
            if abs(float(threshold) - 0.5) < abs(best_threshold - 0.5):
                best_threshold = float(threshold)
                best_metrics = metrics

    return best_threshold, best_metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    description: str = "Evaluation",
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_indices: list[np.ndarray] = []

    progress = tqdm(loader, desc=description, dynamic_ncols=True, leave=False)
    for batch_a, batch_b, auxiliary_features, labels, indices in progress:
        batch_a = batch_a.to(device)
        batch_b = batch_b.to(device)
        auxiliary_features = auxiliary_features.to(device)
        labels = labels.to(device)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp and device.type == "cuda",
        ):
            logits = model(batch_a, batch_b, auxiliary_features)
            loss = F.binary_cross_entropy_with_logits(logits, labels)

        scores = torch.sigmoid(logits)
        total_loss += float(loss.item()) * labels.numel()
        total_count += labels.numel()
        all_scores.append(scores.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
        all_indices.append(indices.detach().cpu().numpy())

    return (
        total_loss / max(1, total_count),
        np.concatenate(all_labels),
        np.concatenate(all_scores),
        np.concatenate(all_indices),
    )


def compute_candidate_ranking_metrics(
    dataset: PairDataset,
    labels: np.ndarray,
    scores: np.ndarray,
    indices: np.ndarray,
    top_k_values: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float | int]:
    assembly_rows: dict[str, list[tuple[float, int]]] = {}
    for label, score, index in zip(labels, scores, indices):
        record = dataset.metadata(int(index))
        assembly_rows.setdefault(record.assembly_key, []).append(
            (float(score), int(label))
        )

    eligible_assemblies = 0
    total_positive_pairs = 0
    reciprocal_rank_sum = 0.0
    hit_counts = {top_k: 0 for top_k in top_k_values}
    recalled_positive_counts = {top_k: 0 for top_k in top_k_values}

    for rows in assembly_rows.values():
        positive_count = sum(label for _, label in rows)
        if positive_count == 0:
            continue
        eligible_assemblies += 1
        total_positive_pairs += positive_count
        ranked = sorted(rows, key=lambda item: item[0], reverse=True)
        first_positive_rank = next(
            rank
            for rank, (_, label) in enumerate(ranked, start=1)
            if label == 1
        )
        reciprocal_rank_sum += 1.0 / first_positive_rank

        for top_k in top_k_values:
            selected = ranked[:top_k]
            selected_positive_count = sum(label for _, label in selected)
            if selected_positive_count > 0:
                hit_counts[top_k] += 1
            recalled_positive_counts[top_k] += selected_positive_count

    metrics: dict[str, float | int] = {
        "eligible_assembly_count": eligible_assemblies,
        "total_positive_pair_count": total_positive_pairs,
        "mrr": reciprocal_rank_sum / max(1, eligible_assemblies),
    }
    for top_k in top_k_values:
        metrics[f"assembly_hit_at_{top_k}"] = hit_counts[top_k] / max(
            1, eligible_assemblies
        )
        metrics[f"positive_pair_recall_at_{top_k}"] = recalled_positive_counts[
            top_k
        ] / max(1, total_positive_pairs)
    return metrics


def save_predictions(
    path: Path,
    dataset: PairDataset,
    labels: np.ndarray,
    scores: np.ndarray,
    indices: np.ndarray,
    threshold: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "dataset_index",
                "assembly_key",
                "pair_key",
                "body_one",
                "body_two",
                "label",
                "score",
                "threshold",
                "prediction",
            ],
        )
        writer.writeheader()
        for label, score, index in zip(labels, scores, indices):
            record = dataset.metadata(int(index))
            writer.writerow(
                {
                    "dataset_index": int(index),
                    "assembly_key": record.assembly_key,
                    "pair_key": record.pair_key,
                    "body_one": record.body_one,
                    "body_two": record.body_two,
                    "label": int(label),
                    "score": float(score),
                    "threshold": float(threshold),
                    "prediction": int(score >= threshold),
                }
            )


def make_train_loader(
    dataset: PairDataset,
    batch_size: int,
    num_workers: int,
    seed: int,
    balanced_sampling: bool,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)

    if balanced_sampling:
        labels = dataset.labels()
        counts = Counter(labels)
        sample_weights = [1.0 / counts[label] for label in labels]
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_pairs,
            pin_memory=torch.cuda.is_available(),
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_pairs,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )


def append_history(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Pure UV-Net raw-grid CNN + shared Siamese GATv2 + "
            "Cross-Attention + explicit global mean graph pooling full training."
        )
    )
    parser.add_argument("--project_config", type=Path, default=None)
    parser.add_argument("--train_pairs", type=Path, default=None)
    parser.add_argument("--val_pairs", type=Path, default=None)
    parser.add_argument("--test_pairs", type=Path, default=None)
    parser.add_argument("--graph_manifest_csv", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--train_interface_features", type=Path, default=None)
    parser.add_argument("--val_interface_features", type=Path, default=None)
    parser.add_argument("--test_interface_features", type=Path, default=None)
    parser.add_argument("--auxiliary_hidden_dim", type=int, default=128)
    parser.add_argument("--initialize_from_baseline", type=Path, default=None)
    parser.add_argument("--ablate_no_cross_attention", action="store_true")
    parser.add_argument("--ablate_no_edge_path", action="store_true")
    parser.add_argument("--ablate_no_grid_cnn", action="store_true")
    parser.add_argument("--ablate_no_auxiliary", action="store_true")
    parser.add_argument("--pooling_type", choices=["mean", "max"], default="mean")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--gat_heads", type=int, default=4)
    parser.add_argument("--cross_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--max_faces", type=int, default=512)
    parser.add_argument("--max_edges", type=int, default=10000)
    parser.add_argument("--graph_cache_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--threshold_metric", choices=["acc", "f1"], default="acc")
    parser.add_argument("--balanced_sampling", action="store_true")
    parser.add_argument("--swap_probability", type=float, default=0.5)
    parser.add_argument("--disable_amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_started_at = time.perf_counter()

    if args.project_config is not None:
        ensure_manifest_ready(args.project_config, verbose=True)
        project_config, project_root = load_project_config(args.project_config)
        feature_dir = Path(project_config["interface_feature_dir"])
        args.train_pairs = args.train_pairs or Path(project_config["train_pairs"])
        args.val_pairs = args.val_pairs or Path(project_config["val_pairs"])
        args.test_pairs = args.test_pairs or Path(project_config["test_pairs"])
        args.graph_manifest_csv = args.graph_manifest_csv or Path(
            project_config["graph_manifest_csv"]
        )
        args.train_interface_features = args.train_interface_features or (
            feature_dir / "train_interface_features.npz"
        )
        args.val_interface_features = args.val_interface_features or (
            feature_dir / "validation_interface_features.npz"
        )
        args.test_interface_features = args.test_interface_features or (
            feature_dir / "test_interface_features.npz"
        )
        if args.output_dir is None:
            args.output_dir = Path(project_config["output_root"]) / "cad_interface_pair_v1"
        if args.initialize_from_baseline is None:
            baseline_path = str(project_config.get("baseline_checkpoint", "")).strip()
            if baseline_path:
                args.initialize_from_baseline = Path(baseline_path)

    required_paths = {
        "train_pairs": args.train_pairs,
        "val_pairs": args.val_pairs,
        "test_pairs": args.test_pairs,
        "graph_manifest_csv": args.graph_manifest_csv,
        "output_dir": args.output_dir,
        "train_interface_features": args.train_interface_features,
        "val_interface_features": args.val_interface_features,
        "test_interface_features": args.test_interface_features,
    }
    missing_paths = [name for name, value in required_paths.items() if value is None]
    if missing_paths:
        raise ValueError(f"Missing required path arguments: {missing_paths}")

    if not 0.0 <= args.swap_probability <= 1.0:
        raise ValueError("swap_probability must be between 0 and 1.")

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = not args.disable_amp

    print("=" * 100)
    print("PURE UV-NET + SIAMESE GATV2 + CROSS-ATTENTION + GLOBAL MEAN GRAPH POOLING")
    print("=" * 100)
    print(f"Device              : {device}")
    print(f"Output dir          : {args.output_dir}")
    print(f"Train pairs         : {args.train_pairs}")
    print(f"Validation pairs    : {args.val_pairs}")
    print(f"Test pairs          : {args.test_pairs}")
    print(f"Graph manifest      : {args.graph_manifest_csv}")
    print(f"Train interface     : {args.train_interface_features}")
    print(f"Validation interface: {args.val_interface_features}")
    print(f"Test interface      : {args.test_interface_features}")
    print("Pair normalization  : independent bbox per part")
    print(f"Uses data.x         : False")
    print(f"Uses data.edge_attr : False")
    print(f"Balanced sampling   : {args.balanced_sampling}")
    print(f"AMP                 : {use_amp and device.type == 'cuda'}")
    print(f"Grid CNN enabled    : {not args.ablate_no_grid_cnn}")
    print(f"Edge path enabled   : {not args.ablate_no_edge_path}")
    print(f"Cross-attention     : {not args.ablate_no_cross_attention}")
    print(f"Graph pooling       : {args.pooling_type}")
    print(f"Auxiliary branch    : {not args.ablate_no_auxiliary}")
    print("=" * 100)

    graph_index = build_graph_index(args.graph_manifest_csv)
    print(f"Indexed graphs      : {len(graph_index)}")
    graph_store = GraphStore(graph_index, cache_size=args.graph_cache_size)

    train_dataset = PairDataset(
        args.train_pairs,
        graph_store,
        args.max_faces,
        args.max_edges,
        "train",
        args.output_dir / "train_resolution_summary.json",
        interface_feature_path=args.train_interface_features,
        swap_probability=args.swap_probability,
    )
    val_dataset = PairDataset(
        args.val_pairs,
        graph_store,
        args.max_faces,
        args.max_edges,
        "validation",
        args.output_dir / "validation_resolution_summary.json",
        interface_feature_path=args.val_interface_features,
    )
    test_dataset = PairDataset(
        args.test_pairs,
        graph_store,
        args.max_faces,
        args.max_edges,
        "test",
        args.output_dir / "test_resolution_summary.json",
        interface_feature_path=args.test_interface_features,
    )

    train_loader = make_train_loader(
        train_dataset,
        args.batch_size,
        args.num_workers,
        args.seed,
        args.balanced_sampling,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_pairs,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_pairs,
        pin_memory=torch.cuda.is_available(),
    )

    auxiliary_dim = train_dataset.interface_features.feature_dim
    if val_dataset.interface_features.feature_dim != auxiliary_dim:
        raise ValueError("Validation interface feature dimension mismatch.")
    if test_dataset.interface_features.feature_dim != auxiliary_dim:
        raise ValueError("Test interface feature dimension mismatch.")
    if (
        val_dataset.interface_features.feature_names
        != train_dataset.interface_features.feature_names
    ):
        raise ValueError("Validation interface feature names do not match training features.")
    if (
        test_dataset.interface_features.feature_names
        != train_dataset.interface_features.feature_names
    ):
        raise ValueError("Test interface feature names do not match training features.")
    auxiliary_train_matrix = train_dataset.interface_features.features
    auxiliary_mean = torch.from_numpy(auxiliary_train_matrix.mean(axis=0))
    auxiliary_std = torch.from_numpy(auxiliary_train_matrix.std(axis=0))

    model = CADInterfacePairClassifier(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        gat_heads=args.gat_heads,
        cross_heads=args.cross_heads,
        dropout=args.dropout,
        auxiliary_dim=auxiliary_dim,
        auxiliary_hidden_dim=args.auxiliary_hidden_dim,
        auxiliary_mean=auxiliary_mean,
        auxiliary_std=auxiliary_std,
        use_cross_attention=not args.ablate_no_cross_attention,
        use_edge_path=not args.ablate_no_edge_path,
        use_grid_cnn=not args.ablate_no_grid_cnn,
        use_auxiliary_features=not args.ablate_no_auxiliary,
        pooling_type=args.pooling_type,
    ).to(device)

    baseline_load_summary = None
    if args.initialize_from_baseline is not None:
        if args.initialize_from_baseline.exists():
            baseline_load_summary = load_compatible_baseline_weights(
                model, args.initialize_from_baseline
            )
            print(f"Baseline initialization: {baseline_load_summary}")
        else:
            print(f"Baseline checkpoint not found, training from scratch: {args.initialize_from_baseline}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp and device.type == "cuda",
    )

    best_val_acc = -math.inf
    best_val_auc = -math.inf
    best_epoch = 0
    stale_epochs = 0
    history_path = args.output_dir / "training_history.csv"
    if history_path.exists():
        history_path.unlink()

    training_started_at = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started_at = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        train_correct = 0

        progress = tqdm(
            train_loader,
            desc=f"Training epoch {epoch:03d}",
            dynamic_ncols=True,
        )
        for batch_a, batch_b, auxiliary_features, labels, _ in progress:
            batch_a = batch_a.to(device, non_blocking=True)
            batch_b = batch_b.to(device, non_blocking=True)
            auxiliary_features = auxiliary_features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp and device.type == "cuda",
            ):
                logits = model(batch_a, batch_b, auxiliary_features)
                loss = F.binary_cross_entropy_with_logits(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            predictions = (torch.sigmoid(logits.detach()) >= 0.5).float()
            train_loss_sum += float(loss.item()) * labels.numel()
            train_correct += int((predictions == labels).sum().item())
            train_count += labels.numel()
            progress.set_postfix(
                loss=f"{train_loss_sum / max(1, train_count):.4f}",
                acc=f"{train_correct / max(1, train_count):.4f}",
            )

        train_loss = train_loss_sum / max(1, train_count)
        train_acc = train_correct / max(1, train_count)
        val_loss, val_labels, val_scores, _ = evaluate(
            model, val_loader, device, use_amp, description=f"Validation epoch {epoch:03d}"
        )
        val_metrics = compute_metrics(val_labels, val_scores, 0.5)
        val_acc = float(val_metrics["acc"])
        val_auc = float(val_metrics["auc"])

        epoch_elapsed_seconds = time.perf_counter() - epoch_started_at
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc_05": val_acc,
            "val_f1_05": val_metrics["f1"],
            "val_auc": val_auc,
            "epoch_elapsed_seconds": epoch_elapsed_seconds,
        }
        append_history(history_path, row)

        improved = (
            val_acc > best_val_acc + 1e-12
            or (
                abs(val_acc - best_val_acc) <= 1e-12
                and val_auc > best_val_auc + 1e-12
            )
        )
        if improved:
            best_val_acc = val_acc
            best_val_auc = val_auc
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_acc_05": val_acc,
                    "val_auc": val_auc,
                    "args": {
                        key: str(value) if isinstance(value, Path) else value
                        for key, value in vars(args).items()
                    },
                },
                args.output_dir / "best_model.pt",
            )
        else:
            stale_epochs += 1

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.6f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.6f} val_acc={val_acc:.4f} "
            f"val_f1={float(val_metrics['f1']):.4f} val_auc={val_auc:.4f} | "
            f"epoch_time={epoch_elapsed_seconds:.1f}s | best_epoch={best_epoch}"
        )

        if args.patience > 0 and stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    training_elapsed_seconds = time.perf_counter() - training_started_at

    checkpoint = torch.load(
        args.output_dir / "best_model.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    train_dataset.swap_probability = 0.0
    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_pairs,
        pin_memory=torch.cuda.is_available(),
    )

    train_loss, train_labels, train_scores, train_indices = evaluate(
        model, train_eval_loader, device, use_amp, description="Final train"
    )
    val_loss, val_labels, val_scores, val_indices = evaluate(
        model, val_loader, device, use_amp, description="Final validation"
    )
    test_loss, test_labels, test_scores, test_indices = evaluate(
        model, test_loader, device, use_amp, description="Final test"
    )

    selected_threshold, val_selected = select_threshold(
        val_labels,
        val_scores,
        args.threshold_metric,
    )
    train_default = compute_metrics(train_labels, train_scores, 0.5)
    train_selected = compute_metrics(train_labels, train_scores, selected_threshold)
    val_default = compute_metrics(val_labels, val_scores, 0.5)
    test_default = compute_metrics(test_labels, test_scores, 0.5)
    test_selected = compute_metrics(test_labels, test_scores, selected_threshold)
    validation_ranking_metrics = compute_candidate_ranking_metrics(
        val_dataset, val_labels, val_scores, val_indices
    )
    test_ranking_metrics = compute_candidate_ranking_metrics(
        test_dataset, test_labels, test_scores, test_indices
    )

    save_predictions(
        args.output_dir / "train_predictions.csv",
        train_dataset,
        train_labels,
        train_scores,
        train_indices,
        selected_threshold,
    )
    save_predictions(
        args.output_dir / "validation_predictions.csv",
        val_dataset,
        val_labels,
        val_scores,
        val_indices,
        selected_threshold,
    )
    save_predictions(
        args.output_dir / "test_predictions.csv",
        test_dataset,
        test_labels,
        test_scores,
        test_indices,
        selected_threshold,
    )

    total_elapsed_seconds = time.perf_counter() - run_started_at

    final_metrics = {
        "best_epoch": best_epoch,
        "train_loss": train_loss,
        "train_metrics_threshold_05": train_default,
        "train_metrics_selected_threshold": train_selected,
        "training_elapsed_seconds": training_elapsed_seconds,
        "total_elapsed_seconds": total_elapsed_seconds,
        "training_elapsed_hms": time.strftime("%H:%M:%S", time.gmtime(training_elapsed_seconds)),
        "total_elapsed_hms": time.strftime("%H:%M:%S", time.gmtime(total_elapsed_seconds)),
        "selected_threshold_from_validation": selected_threshold,
        "threshold_selection_metric": args.threshold_metric,
        "pipeline": [
            "raw_uv_grids",
            "face_2d_cnn_and_edge_1d_cnn",
            "shared_siamese_gatv2",
            "bidirectional_cross_attention",
            "explicit_global_mean_graph_pooling",
            "interface_auxiliary_mlp",
            "feature_fusion",
            "mlp_classifier",
            "compatibility_score",
        ],
        "auxiliary_feature_dim": auxiliary_dim,
        "auxiliary_feature_names": train_dataset.interface_features.feature_names,
        "baseline_initialization": baseline_load_summary,
        "validation_loss": val_loss,
        "validation_metrics_threshold_05": val_default,
        "validation_metrics_selected_threshold": val_selected,
        "validation_candidate_ranking_metrics": validation_ranking_metrics,
        "test_loss": test_loss,
        "test_metrics_threshold_05": test_default,
        "test_metrics_selected_threshold": test_selected,
        "test_candidate_ranking_metrics": test_ranking_metrics,
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    save_json(args.output_dir / "final_metrics.json", final_metrics)

    print("=" * 100)
    print("TRAINING DONE")
    print("=" * 100)
    print(f"Best epoch              : {best_epoch}")
    print(f"Final train acc @0.5    : {float(train_default['acc']):.4f}")
    print(f"Final train acc selected: {float(train_selected['acc']):.4f}")
    print(f"Selected threshold      : {selected_threshold:.4f}")
    print(f"Validation acc @0.5     : {float(val_default['acc']):.4f}")
    print(f"Validation acc selected : {float(val_selected['acc']):.4f}")
    print(f"Validation auc          : {float(val_selected['auc']):.4f}")
    print(f"Test acc @0.5           : {float(test_default['acc']):.4f}")
    print(f"Test acc selected       : {float(test_selected['acc']):.4f}")
    print(f"Test f1 selected        : {float(test_selected['f1']):.4f}")
    print(f"Test precision selected : {float(test_selected['precision']):.4f}")
    print(f"Test recall selected    : {float(test_selected['recall']):.4f}")
    print(f"Test auc                : {float(test_selected['auc']):.4f}")
    print(f"Test assembly hit@1     : {float(test_ranking_metrics['assembly_hit_at_1']):.4f}")
    print(f"Test assembly hit@5     : {float(test_ranking_metrics['assembly_hit_at_5']):.4f}")
    print(f"Test positive recall@5  : {float(test_ranking_metrics['positive_pair_recall_at_5']):.4f}")
    print(f"Test MRR                : {float(test_ranking_metrics['mrr']):.4f}")
    print(
        "Test confusion selected : "
        f"TP={test_selected['tp']} FP={test_selected['fp']} "
        f"TN={test_selected['tn']} FN={test_selected['fn']}"
    )
    print(f"Training time           : {time.strftime('%H:%M:%S', time.gmtime(training_elapsed_seconds))}")
    print(f"Total elapsed time      : {time.strftime('%H:%M:%S', time.gmtime(total_elapsed_seconds))}")
    print(f"Output dir              : {args.output_dir}")
    print("=" * 100)


if __name__ == "__main__":
    main()
