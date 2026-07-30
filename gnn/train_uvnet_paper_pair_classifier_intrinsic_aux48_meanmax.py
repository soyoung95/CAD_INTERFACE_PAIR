import argparse
import csv
import json
import math
import time
import warnings
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Batch
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import to_dense_batch
from tqdm import tqdm

# PROFESSOR_AUX48_RUNTIME_CLEAN_PATCH_V1
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*torch\.load.*weights_only=False.*",
)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r".*Torch was not compiled with flash attention.*",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json_records(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        return obj

    if isinstance(obj, dict):
        for key in ["pairs", "data", "items", "records", "examples"]:
            if key in obj and isinstance(obj[key], list):
                return obj[key]

    raise ValueError(f"Unsupported pair JSON structure: {path}")


def normalize_key(value: Any) -> str:
    text = str(value).strip().replace("\\", "/").lower()
    text = re.sub(r"\.json$|\.pt$|\.csv$", "", text)
    return text


def key_variants(value: Any) -> List[str]:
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


def build_graph_index(manifest_csv: Path) -> Dict[str, str]:
    df = pd.read_csv(manifest_csv)
    ok_df = df[df["status"] == "OK"].copy()

    index: Dict[str, str] = {}
    for _, row in tqdm(ok_df.iterrows(), total=len(ok_df), desc="Indexing graphs", unit="graph", ncols=100, leave=False):
        source_path = str(row.get("source_path", ""))
        graph_path = str(row.get("graph_path", ""))

        values = [
            source_path,
            graph_path,
            Path(source_path).name,
            Path(source_path).stem,
            Path(graph_path).name,
            Path(graph_path).stem,
        ]

        for value in values:
            for key in key_variants(value):
                if key not in index:
                    index[key] = graph_path

    return index


def resolve_graph_path(body_id: str, graph_index: Dict[str, str]) -> str:
    for key in key_variants(body_id):
        if key in graph_index:
            return graph_index[key]
    raise KeyError(f"Cannot resolve graph path for body_id={body_id}")



def build_stable_pair_key(record: Dict[str, Any]) -> str:
    pair_key = str(record.get("pair_key", "")).strip()

    if pair_key:
        return pair_key

    assembly_key = str(record.get("assembly_key", "")).strip()
    body_one = str(record["body_one"])
    body_two = str(record["body_two"])
    ordered_bodies = sorted((body_one, body_two))

    return (
        f"{assembly_key}::"
        f"{ordered_bodies[0]}::"
        f"{ordered_bodies[1]}"
    )


class AuxiliaryFeatureStore:
    def __init__(self, feature_path: Path) -> None:
        if not feature_path.exists():
            raise FileNotFoundError(feature_path)

        archive = np.load(feature_path, allow_pickle=True)

        required_keys = {
            "features",
            "labels",
            "stable_keys",
            "feature_names",
        }
        missing_keys = required_keys.difference(archive.files)

        if missing_keys:
            raise KeyError(
                f"Missing auxiliary archive keys: {sorted(missing_keys)}"
            )

        self.features = archive["features"].astype(np.float32)
        self.labels = archive["labels"].astype(np.int64)
        self.stable_keys = archive["stable_keys"].astype(str)
        self.feature_names = (
            archive["feature_names"].astype(str).tolist()
        )

        row_count = int(self.features.shape[0])

        if self.features.ndim != 2:
            raise ValueError(
                f"Auxiliary features must be 2D: {self.features.shape}"
            )

        if len(self.labels) != row_count:
            raise ValueError("Auxiliary label count mismatch.")

        if len(self.stable_keys) != row_count:
            raise ValueError("Auxiliary stable key count mismatch.")

        if self.features.shape[1] != len(self.feature_names):
            raise ValueError("Auxiliary feature name count mismatch.")

        if not np.isfinite(self.features).all():
            raise ValueError(
                f"Non-finite auxiliary features: {feature_path}"
            )

        self.key_to_index: Dict[str, int] = {}

        for index, stable_key in enumerate(self.stable_keys.tolist()):
            stable_key = str(stable_key)

            if stable_key in self.key_to_index:
                raise ValueError(
                    f"Duplicate auxiliary stable key: {stable_key}"
                )

            self.key_to_index[stable_key] = index

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[1])

    def contains(self, stable_key: str) -> bool:
        return stable_key in self.key_to_index

    def get(
        self,
        stable_key: str,
        expected_label: int,
    ) -> np.ndarray:
        index = self.key_to_index.get(stable_key)

        if index is None:
            raise KeyError(
                f"Auxiliary feature not found: {stable_key}"
            )

        stored_label = int(self.labels[index])

        if stored_label != int(expected_label):
            raise ValueError(
                f"Auxiliary label mismatch for {stable_key}: "
                f"{stored_label} != {expected_label}"
            )

        return self.features[index].copy()



class PairGraphDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        pair_json: Path,
        graph_index: Dict[str, str],
        max_pairs: Optional[int] = None,
        cache_graphs: bool = False,
        aux_feature_path: Optional[Path] = None,
    ) -> None:
        if aux_feature_path is None:
            raise ValueError(
                "aux_feature_path is required."
            )

        source_records = load_json_records(pair_json)
        self.auxiliary_store = AuxiliaryFeatureStore(
            aux_feature_path
        )

        records = []
        excluded_missing_auxiliary = 0

        for record in source_records:
            stable_key = build_stable_pair_key(record)

            if self.auxiliary_store.contains(stable_key):
                records.append(record)
            else:
                excluded_missing_auxiliary += 1

        aligned_count = len(records)

        if max_pairs is not None:
            records = records[:max_pairs]

        selected_count = len(records)

        print(
            f"Auxiliary alignment {pair_json.name}: "
            f"source={len(source_records)} "
            f"aligned={aligned_count} "
            f"selected={selected_count} "
            f"missing_aux={excluded_missing_auxiliary}"
        )

        self.records = records
        self.graph_index = graph_index
        self.cache_graphs = cache_graphs
        self.graph_cache: Dict[str, Any] = {}
        self.pair_json = str(pair_json)

        required = ["body_one", "body_two", "label"]
        if records:
            missing = [key for key in required if key not in records[0]]
            if missing:
                raise ValueError(f"Missing required keys in {pair_json}: {missing}")

        self.graph_paths_a = []
        self.graph_paths_b = []
        self.labels = []
        self.auxiliary_features = []
        self.metadata = []

        for record in tqdm(records, desc=f"Resolving {pair_json.name}", unit="pair", ncols=100, leave=False):
            body_one = str(record["body_one"])
            body_two = str(record["body_two"])
            label = int(record["label"])
            stable_key = build_stable_pair_key(record)
            auxiliary_feature = self.auxiliary_store.get(
                stable_key=stable_key,
                expected_label=label,
            )

            graph_a = resolve_graph_path(body_one, graph_index)
            graph_b = resolve_graph_path(body_two, graph_index)

            self.graph_paths_a.append(graph_a)
            self.graph_paths_b.append(graph_b)
            self.labels.append(label)
            self.auxiliary_features.append(auxiliary_feature)
            self.metadata.append({
                "stable_key": stable_key,
                "assembly_key": str(record.get("assembly_key", "")),
                "pair_key": str(record.get("pair_key", "")),
                "body_one": body_one,
                "body_two": body_two,
                "source": str(record.get("source", record.get("negative_type", record.get("pair_type", "")))),
            })

    def __len__(self) -> int:
        return len(self.labels)

    def load_graph(self, path: str):
        if self.cache_graphs and path in self.graph_cache:
            return self.graph_cache[path]

        data = torch.load(path, map_location="cpu", weights_only=False)
        if self.cache_graphs:
            self.graph_cache[path] = data
        return data

    def __getitem__(self, idx: int):
        graph_a = self.load_graph(self.graph_paths_a[idx])
        graph_b = self.load_graph(self.graph_paths_b[idx])
        auxiliary = torch.from_numpy(
            self.auxiliary_features[idx]
        ).float()
        y = torch.tensor(
            float(self.labels[idx]),
            dtype=torch.float32,
        )
        return (
            graph_a,
            graph_b,
            auxiliary,
            y,
            self.metadata[idx],
        )


def pair_collate(batch):
    graphs_a, graphs_b, auxiliary, labels, metadata = zip(
        *batch
    )
    batch_a = Batch.from_data_list(list(graphs_a))
    batch_b = Batch.from_data_list(list(graphs_b))
    auxiliary_batch = torch.stack(
        list(auxiliary),
        dim=0,
    )
    y = torch.stack(list(labels), dim=0)

    return (
        batch_a,
        batch_b,
        auxiliary_batch,
        y,
        list(metadata),
    )


class FaceGridCNN(nn.Module):
    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(7, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(64, out_dim)

    def forward(self, face_uv_grid: torch.Tensor) -> torch.Tensor:
        if face_uv_grid.numel() == 0:
            return torch.empty((0, self.proj.out_features), device=face_uv_grid.device)

        x = face_uv_grid.permute(0, 3, 1, 2).contiguous()
        h = self.net(x).flatten(1)
        return self.proj(h)


class EdgeGridCNN(nn.Module):
    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(6, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Linear(64, out_dim)

    def forward(self, edge_u_grid: torch.Tensor) -> torch.Tensor:
        if edge_u_grid.numel() == 0:
            return torch.empty((0, self.proj.out_features), device=edge_u_grid.device)

        x = edge_u_grid.permute(0, 2, 1).contiguous()
        h = self.net(x).flatten(1)
        return self.proj(h)


class UVNetPaperGATEncoder(nn.Module):
    def __init__(
        self,
        node_base_dim: int,
        edge_base_dim: int,
        face_cnn_dim: int,
        edge_cnn_dim: int,
        hidden_dim: int,
        num_layers: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.face_cnn = FaceGridCNN(face_cnn_dim)
        self.edge_cnn = EdgeGridCNN(edge_cnn_dim)

        self.node_input = nn.Linear(node_base_dim + face_cnn_dim, hidden_dim)
        self.edge_input_dim = edge_base_dim + edge_cnn_dim

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // heads,
                    heads=heads,
                    edge_dim=self.edge_input_dim,
                    dropout=dropout,
                    add_self_loops=True,
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = dropout

    def forward(self, data: Batch) -> torch.Tensor:
        face_h = self.face_cnn(data.face_uv_grid)
        x = torch.cat([data.x, face_h], dim=-1)
        h = self.node_input(x)

        edge_h = self.edge_cnn(data.edge_u_grid)
        edge_attr = torch.cat([data.edge_attr, edge_h], dim=-1)

        for conv, norm in zip(self.layers, self.norms):
            residual = h
            h = conv(h, data.edge_index, edge_attr)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = norm(h + residual)

        return h


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float().unsqueeze(-1)
    summed = (x * mask_f).sum(dim=1)
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    return summed / denom


def masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_expanded = mask.unsqueeze(-1)
    min_value = torch.finfo(x.dtype).min
    x_masked = x.masked_fill(~mask_expanded, min_value)
    pooled = x_masked.max(dim=1).values

    has_valid = mask.any(dim=1, keepdim=True)
    pooled = torch.where(has_valid, pooled, torch.zeros_like(pooled))
    return pooled


def masked_mean_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mean = masked_mean(x, mask)
    max_ = masked_max(x, mask)
    return torch.cat([mean, max_], dim=-1)


def limit_dense_nodes(
    h_dense: torch.Tensor,
    mask: torch.Tensor,
    max_nodes: int,
    training: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if max_nodes <= 0 or h_dense.size(1) <= max_nodes:
        return h_dense, mask

    selected_h = []
    selected_m = []

    for i in range(h_dense.size(0)):
        valid_idx = torch.nonzero(mask[i], as_tuple=False).flatten()
        if len(valid_idx) == 0:
            idx = torch.arange(max_nodes, device=h_dense.device).clamp(max=h_dense.size(1) - 1)
        elif len(valid_idx) <= max_nodes:
            pad_count = max_nodes - len(valid_idx)
            if pad_count > 0:
                pad = valid_idx[-1:].repeat(pad_count)
                idx = torch.cat([valid_idx, pad], dim=0)
            else:
                idx = valid_idx
        else:
            if training:
                perm = torch.randperm(len(valid_idx), device=h_dense.device)[:max_nodes]
                idx = valid_idx[perm]
            else:
                lin = torch.linspace(0, len(valid_idx) - 1, max_nodes, device=h_dense.device).long()
                idx = valid_idx[lin]

        h_i = h_dense[i, idx, :]
        m_i = torch.ones(max_nodes, dtype=torch.bool, device=h_dense.device)
        selected_h.append(h_i)
        selected_m.append(m_i)

    return torch.stack(selected_h, dim=0), torch.stack(selected_m, dim=0)


class PairClassifier(nn.Module):
    def __init__(
        self,
        node_base_dim: int,
        edge_base_dim: int,
        face_cnn_dim: int,
        edge_cnn_dim: int,
        hidden_dim: int,
        num_layers: int,
        heads: int,
        cross_heads: int,
        dropout: float,
        max_cross_nodes: int,
        auxiliary_feature_dim: int,
        auxiliary_hidden_dim: int,
        auxiliary_mean: torch.Tensor,
        auxiliary_std: torch.Tensor,
        use_auxiliary_features: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = UVNetPaperGATEncoder(
            node_base_dim=node_base_dim,
            edge_base_dim=edge_base_dim,
            face_cnn_dim=face_cnn_dim,
            edge_cnn_dim=edge_cnn_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            heads=heads,
            dropout=dropout,
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=cross_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.max_cross_nodes = max_cross_nodes
        self.use_auxiliary_features = use_auxiliary_features

        self.register_buffer(
            "auxiliary_mean",
            auxiliary_mean.float(),
        )
        self.register_buffer(
            "auxiliary_std",
            auxiliary_std.float().clamp_min(1e-6),
        )

        self.auxiliary_mlp = nn.Sequential(
            nn.Linear(
                auxiliary_feature_dim,
                auxiliary_hidden_dim,
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(
                auxiliary_hidden_dim,
                auxiliary_hidden_dim,
            ),
            nn.ReLU(),
        )

        pair_dim = hidden_dim * 8
        classifier_input_dim = pair_dim

        if self.use_auxiliary_features:
            classifier_input_dim += auxiliary_hidden_dim

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def encode_graph_batch(self, data: Batch) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(data)
        h_dense, mask = to_dense_batch(h, data.batch)
        h_dense, mask = limit_dense_nodes(
            h_dense=h_dense,
            mask=mask,
            max_nodes=self.max_cross_nodes,
            training=self.training,
        )
        return h_dense, mask

    def forward(
        self,
        data_a: Batch,
        data_b: Batch,
        auxiliary_features: torch.Tensor,
    ) -> torch.Tensor:
        h_a, mask_a = self.encode_graph_batch(data_a)
        h_b, mask_b = self.encode_graph_batch(data_b)

        attn_a, _ = self.cross_attention(
            query=h_a,
            key=h_b,
            value=h_b,
            key_padding_mask=~mask_b,
            need_weights=False,
        )
        attn_b, _ = self.cross_attention(
            query=h_b,
            key=h_a,
            value=h_a,
            key_padding_mask=~mask_a,
            need_weights=False,
        )

        z_a = masked_mean_max(attn_a, mask_a)
        z_b = masked_mean_max(attn_b, mask_b)

        pair = torch.cat(
            [
                z_a,
                z_b,
                torch.abs(z_a - z_b),
                z_a * z_b,
            ],
            dim=-1,
        )

        if self.use_auxiliary_features:
            normalized_auxiliary = (
                auxiliary_features - self.auxiliary_mean
            ) / self.auxiliary_std
            normalized_auxiliary = normalized_auxiliary.clamp(
                -8.0,
                8.0,
            )
            auxiliary_h = self.auxiliary_mlp(
                normalized_auxiliary
            )
            fused = torch.cat(
                [pair, auxiliary_h],
                dim=-1,
            )
        else:
            fused = pair

        logits = self.classifier(fused).squeeze(-1)
        return logits


def move_batch_to_device(
    batch_a: Batch,
    batch_b: Batch,
    auxiliary: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
):
    return (
        batch_a.to(device),
        batch_b.to(device),
        auxiliary.to(device),
        y.to(device),
    )


def compute_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    preds = (scores >= threshold).astype(np.int64)
    labels_i = labels.astype(np.int64)

    tp = int(((preds == 1) & (labels_i == 1)).sum())
    tn = int(((preds == 0) & (labels_i == 0)).sum())
    fp = int(((preds == 1) & (labels_i == 0)).sum())
    fn = int(((preds == 0) & (labels_i == 1)).sum())

    acc = (tp + tn) / max(len(labels_i), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    try:
        auc = roc_auc_score(labels_i, scores)
    except Exception:
        auc = float("nan")

    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "auc": auc,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "threshold": threshold,
    }


def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    threshold: float,
    desc: str,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    model.eval()
    all_labels = []
    all_scores = []
    all_meta = []

    with torch.no_grad():
        for batch_a, batch_b, auxiliary, y, metadata in tqdm(
            loader,
            desc=desc,
            unit="batch",
            ncols=100,
            leave=False,
        ):
            batch_a, batch_b, auxiliary, y = (
                move_batch_to_device(
                    batch_a,
                    batch_b,
                    auxiliary,
                    y,
                    device,
                )
            )
            logits = model(
                batch_a,
                batch_b,
                auxiliary,
            )
            scores = torch.sigmoid(logits)

            all_labels.append(y.detach().cpu().numpy())
            all_scores.append(scores.detach().cpu().numpy())
            all_meta.extend(metadata)

    labels = np.concatenate(all_labels, axis=0) if all_labels else np.asarray([])
    scores = np.concatenate(all_scores, axis=0) if all_scores else np.asarray([])
    metrics = compute_metrics(labels, scores, threshold=threshold)
    return metrics, labels, scores, all_meta


def train_one_epoch(model, loader, optimizer, device, pos_weight: Optional[torch.Tensor]) -> float:
    model.train()
    losses = []

    for batch_a, batch_b, auxiliary, y, _ in tqdm(
        loader,
        desc="Training",
        unit="batch",
        ncols=100,
        leave=False,
    ):
        batch_a, batch_b, auxiliary, y = (
            move_batch_to_device(
                batch_a,
                batch_b,
                auxiliary,
                y,
                device,
            )
        )

        optimizer.zero_grad(set_to_none=True)
        logits = model(
            batch_a,
            batch_b,
            auxiliary,
        )
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        loss.backward()
        optimizer.step()

        losses.append(float(loss.detach().cpu()))

    return float(np.mean(losses)) if losses else 0.0


def sweep_thresholds(labels: np.ndarray, scores: np.ndarray, metric_name: str) -> Tuple[float, List[Dict[str, float]]]:
    rows = []
    best_threshold = 0.5
    best_value = -1.0

    for threshold in np.round(np.arange(0.05, 0.951, 0.01), 4):
        metrics = compute_metrics(labels, scores, threshold=float(threshold))
        row = dict(metrics)
        rows.append(row)

        value = metrics.get(metric_name, -1.0)
        if math.isnan(value):
            continue
        if value > best_value:
            best_value = value
            best_threshold = float(threshold)

    return best_threshold, rows


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_predictions(path: Path, labels: np.ndarray, scores: np.ndarray, metadata: List[Dict[str, Any]], threshold: float) -> None:
    rows = []
    for idx, (label, score, meta) in enumerate(zip(labels, scores, metadata)):
        pred = int(score >= threshold)
        rows.append({
            "index": idx,
            "label": int(label),
            "score": float(score),
            "pred": pred,
            "threshold": threshold,
            "case_type": "TP" if pred == 1 and label == 1 else "TN" if pred == 0 and label == 0 else "FP" if pred == 1 else "FN",
            "assembly_key": meta.get("assembly_key", ""),
            "pair_key": meta.get("pair_key", ""),
            "body_one": meta.get("body_one", ""),
            "body_two": meta.get("body_two", ""),
            "source": meta.get("source", ""),
        })
    write_csv(
        path,
        rows,
        ["index", "label", "score", "pred", "threshold", "case_type", "assembly_key", "pair_key", "body_one", "body_two", "source"],
    )


def infer_dims(graph_manifest_csv: Path) -> Tuple[int, int]:
    df = pd.read_csv(graph_manifest_csv)
    ok_df = df[df["status"] == "OK"]
    if ok_df.empty:
        raise ValueError("No OK graph rows found in graph manifest.")

    x_dim = int(pd.to_numeric(ok_df["x_dim"], errors="coerce").dropna().mode().iloc[0])
    edge_attr_dim = int(pd.to_numeric(ok_df["edge_attr_dim"], errors="coerce").dropna().mode().iloc[0])
    return x_dim, edge_attr_dim



def format_elapsed(seconds: float) -> str:
    total_seconds = max(int(round(seconds)), 0)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_pairs", required=True)
    parser.add_argument("--val_pairs", required=True)
    parser.add_argument("--test_pairs", required=True)
    parser.add_argument("--graph_manifest_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--train_aux_features",
        required=True,
    )
    parser.add_argument(
        "--val_aux_features",
        required=True,
    )
    parser.add_argument(
        "--test_aux_features",
        required=True,
    )
    parser.add_argument(
        "--auxiliary_hidden_dim",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--disable_auxiliary",
        action="store_true",
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--face_cnn_dim", type=int, default=64)
    parser.add_argument("--edge_cnn_dim", type=int, default=32)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--cross_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_cross_nodes", type=int, default=256)

    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--threshold_metric", choices=["acc", "f1"], default="acc")
    parser.add_argument("--best_metric", choices=["auc", "f1", "acc"], default="auc")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min_delta", type=float, default=0.0001)

    parser.add_argument("--max_train_pairs", type=int, default=None)
    parser.add_argument("--max_val_pairs", type=int, default=None)
    parser.add_argument("--max_test_pairs", type=int, default=None)
    parser.add_argument("--cache_graphs", action="store_true")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    total_start_time = time.perf_counter()

    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("UV-NET PAPER B-REP PAIR CLASSIFIER TRAINING")
    print("=" * 80)
    print(f"Device              : {device}")
    print(f"Output dir          : {output_dir}")
    print(f"Train pairs         : {args.train_pairs}")
    print(f"Validation pairs    : {args.val_pairs}")
    print(f"Test pairs          : {args.test_pairs}")
    print(f"Graph manifest      : {args.graph_manifest_csv}")
    print(f"Train auxiliary     : {args.train_aux_features}")
    print(f"Validation auxiliary: {args.val_aux_features}")
    print(f"Test auxiliary      : {args.test_aux_features}")
    print(f"Auxiliary enabled   : {not args.disable_auxiliary}")
    print(f"Max cross nodes     : {args.max_cross_nodes}")
    print(f"Early stopping      : patience={args.patience}")
    print(f"Minimum improvement : {args.min_delta}")
    print("=" * 80)

    graph_manifest_csv = Path(args.graph_manifest_csv)
    node_base_dim, edge_base_dim = infer_dims(graph_manifest_csv)
    graph_index = build_graph_index(graph_manifest_csv)

    train_ds = PairGraphDataset(
        Path(args.train_pairs),
        graph_index,
        max_pairs=args.max_train_pairs,
        cache_graphs=args.cache_graphs,
        aux_feature_path=Path(args.train_aux_features),
    )
    val_ds = PairGraphDataset(
        Path(args.val_pairs),
        graph_index,
        max_pairs=args.max_val_pairs,
        cache_graphs=args.cache_graphs,
        aux_feature_path=Path(args.val_aux_features),
    )
    test_ds = PairGraphDataset(
        Path(args.test_pairs),
        graph_index,
        max_pairs=args.max_test_pairs,
        cache_graphs=args.cache_graphs,
        aux_feature_path=Path(args.test_aux_features),
    )

    if (
        train_ds.auxiliary_store.feature_names
        != val_ds.auxiliary_store.feature_names
    ):
        raise ValueError(
            "Train and validation auxiliary schemas differ."
        )

    if (
        train_ds.auxiliary_store.feature_names
        != test_ds.auxiliary_store.feature_names
    ):
        raise ValueError(
            "Train and test auxiliary schemas differ."
        )

    train_auxiliary_matrix = np.stack(
        train_ds.auxiliary_features,
        axis=0,
    ).astype(np.float32)

    auxiliary_feature_dim = int(
        train_auxiliary_matrix.shape[1]
    )
    auxiliary_mean = torch.from_numpy(
        train_auxiliary_matrix.mean(axis=0)
    )
    auxiliary_std = torch.from_numpy(
        train_auxiliary_matrix.std(axis=0)
    )

    print(
        f"Auxiliary feature dim: "
        f"{auxiliary_feature_dim}"
    )

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=pair_collate, num_workers=args.num_workers)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=pair_collate, num_workers=args.num_workers)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=pair_collate, num_workers=args.num_workers)

    model = PairClassifier(
        node_base_dim=node_base_dim,
        edge_base_dim=edge_base_dim,
        face_cnn_dim=args.face_cnn_dim,
        edge_cnn_dim=args.edge_cnn_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        cross_heads=args.cross_heads,
        dropout=args.dropout,
        max_cross_nodes=args.max_cross_nodes,
        auxiliary_feature_dim=auxiliary_feature_dim,
        auxiliary_hidden_dim=args.auxiliary_hidden_dim,
        auxiliary_mean=auxiliary_mean,
        auxiliary_std=auxiliary_std,
        use_auxiliary_features=not args.disable_auxiliary,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    labels_train = np.asarray(train_ds.labels)
    pos = max(int((labels_train == 1).sum()), 1)
    neg = max(int((labels_train == 0).sum()), 1)
    pos_weight = torch.tensor(float(neg / pos), dtype=torch.float32, device=device)

    config = vars(args).copy()
    config.update({
        "device": str(device),
        "node_base_dim": node_base_dim,
        "edge_base_dim": edge_base_dim,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "pos_weight": float(pos_weight.detach().cpu()),
        "auxiliary_feature_dim": auxiliary_feature_dim,
        "auxiliary_feature_names": (
            train_ds.auxiliary_store.feature_names
        ),
        "use_auxiliary_features": (
            not args.disable_auxiliary
        ),
    })
    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    log_rows = []
    best_value = -1.0
    best_epoch = -1
    best_path = output_dir / "best_model.pt"
    epochs_without_improvement = 0
    epochs_completed = 0
    early_stopped = False

    # PROFESSOR_AUX48_EARLY_STOPPING_V1
    if device.type == "cuda":
        torch.cuda.synchronize()

    training_start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, device, pos_weight=pos_weight)

        val_metrics, val_labels, val_scores, _ = evaluate(model, val_loader, device, threshold=args.threshold, desc="Validation")

        current_value = val_metrics[args.best_metric]
        if math.isnan(current_value):
            current_value = -1.0

        improved = (
            best_epoch < 0
            or current_value > best_value + args.min_delta
        )

        if improved:
            best_value = current_value
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "best_metric": args.best_metric,
                    "best_value": best_value,
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "best_epoch": best_epoch,
            "best_value": best_value,
        }
        log_rows.append(row)
        epochs_completed = epoch

        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.6f} | "
            f"val_acc={val_metrics['acc']:.4f} | val_f1={val_metrics['f1']:.4f} | "
            f"val_auc={val_metrics['auc']:.4f} | "
            f"best_epoch={best_epoch} | "
            f"no_improve={epochs_without_improvement}/{args.patience}"
        )

        write_csv(
            output_dir / "training_log.csv",
            log_rows,
            [
                "epoch", "train_loss",
                "val_acc", "val_precision", "val_recall", "val_specificity", "val_f1", "val_auc",
                "val_tp", "val_tn", "val_fp", "val_fn", "val_threshold",
                "best_epoch", "best_value",
            ],
        )

        if (
            args.patience > 0
            and epochs_without_improvement >= args.patience
        ):
            early_stopped = True
            print(
                f"Early stopping at epoch {epoch}: "
                f"{args.best_metric} did not improve for "
                f"{args.patience} consecutive epochs."
            )
            break

    if device.type == "cuda":
        torch.cuda.synchronize()

    training_elapsed_seconds = (
        time.perf_counter() - training_start_time
    )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    val_metrics_05, val_labels, val_scores, val_meta = evaluate(model, val_loader, device, threshold=0.5, desc="Final validation @0.5")
    best_threshold, sweep_rows = sweep_thresholds(val_labels, val_scores, metric_name=args.threshold_metric)

    write_csv(
        output_dir / "validation_threshold_sweep.csv",
        sweep_rows,
        ["acc", "precision", "recall", "specificity", "f1", "auc", "tp", "tn", "fp", "fn", "threshold"],
    )

    val_metrics_selected, val_labels, val_scores, val_meta = evaluate(model, val_loader, device, threshold=best_threshold, desc="Final validation @selected")
    test_metrics_05, test_labels, test_scores, test_meta = evaluate(model, test_loader, device, threshold=0.5, desc="Final test @0.5")
    test_metrics_selected, test_labels, test_scores, test_meta = evaluate(model, test_loader, device, threshold=best_threshold, desc="Final test @selected")

    save_predictions(output_dir / "validation_predictions_selected_threshold.csv", val_labels, val_scores, val_meta, threshold=best_threshold)
    save_predictions(output_dir / "test_predictions_threshold_05.csv", test_labels, test_scores, test_meta, threshold=0.5)
    save_predictions(output_dir / "test_predictions_selected_threshold.csv", test_labels, test_scores, test_meta, threshold=best_threshold)

    if device.type == "cuda":
        torch.cuda.synchronize()

    total_elapsed_seconds = (
        time.perf_counter() - total_start_time
    )

    final_metrics = {
        "early_stopped": early_stopped,
        "epochs_completed": epochs_completed,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "training_elapsed_seconds": training_elapsed_seconds,
        "training_elapsed_hms": format_elapsed(training_elapsed_seconds),
        "total_elapsed_seconds": total_elapsed_seconds,
        "total_elapsed_hms": format_elapsed(total_elapsed_seconds),
        "best_epoch": best_epoch,
        "best_metric": args.best_metric,
        "best_value": best_value,
        "default_threshold": 0.5,
        "selected_threshold_from_validation": best_threshold,
        "threshold_selection_metric": args.threshold_metric,
        "validation_metrics_threshold_05": val_metrics_05,
        "validation_metrics_selected_threshold": val_metrics_selected,
        "test_metrics_threshold_05": test_metrics_05,
        "test_metrics_selected_threshold": test_metrics_selected,
    }

    with (output_dir / "final_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    print("=" * 80)
    print("TRAINING DONE")
    print("=" * 80)
    print(f"Best epoch                      : {best_epoch}")
    print(f"Selected threshold from val      : {best_threshold:.4f}")
    print(f"Validation acc @0.5              : {val_metrics_05['acc']:.4f}")
    print(f"Validation acc @selected         : {val_metrics_selected['acc']:.4f}")
    print(f"Test acc @0.5                    : {test_metrics_05['acc']:.4f}")
    print(f"Test acc @selected               : {test_metrics_selected['acc']:.4f}")
    print(
        f"Training elapsed                 : "
        f"{format_elapsed(training_elapsed_seconds)}"
    )
    print(
        f"Total elapsed                    : "
        f"{format_elapsed(total_elapsed_seconds)}"
    )
    print(f"Final metrics                    : {output_dir / 'final_metrics.json'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
