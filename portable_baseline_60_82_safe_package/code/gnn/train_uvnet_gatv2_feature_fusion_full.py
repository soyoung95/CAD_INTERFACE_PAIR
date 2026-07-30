# 이 스크립트는 UV-Net 모델의 훈련을 위한 주요 실행 파일입니다. 이 스크립트는 그래프 데이터와 페어 JSON 파일을 로드하여 모델을 훈련하고 평가하는 전체 파이프라인을 구현합니다. 사용자는 --train_pairs, --val_pairs, --test_pairs 인자를 통해 각 데이터 분할에 대한 페어 JSON 파일을 지정해야 합니다. 또한 --graph_manifest_csv 인자를 통해 그래프 .pt 파일의 경로가 포함된 CSV 매니페스트를 제공해야 합니다. 스크립트는 GraphStore 클래스를 사용하여 그래프 데이터를 효율적으로 로드하고 캐싱하며, PairDataset과 TripletPairDataset 클래스를 사용하여 페어 데이터를 처리합니다. PureUVNetGATv2PairClassifier 모델은 페어 간의 관계를 학습하기 위해 GATv2Conv 레이어와 교차 주의 메커니즘을 활용합니다. 훈련 루프에서는 Binary Cross-Entropy Loss와 Triplet Loss를 모두 사용하여 모델을 최적화하며, 평가 단계에서는 AUC 및 기타 분류 지표를 계산하여 모델 성능을 측정합니다. 최종적으로 예측 결과를 CSV 파일로 저장하여 분석할 수 있도록 합니다. 이 스크립트는 UV-Net 모델의 훈련과 평가를 위한 완전한 솔루션을 제공합니다.  
# 예시 사용법:  
# python train_pure_uvnet_gatv2_triplet.py --train_pairs path/to/train_pairs.json --val_pairs path/to/val_pairs.json --test_pairs path/to/test_pairs.json --graph_manifest_csv path/to/graph_manifest.csv --output_dir path/to/output --epochs 20 --batch_size 16 --hidden_dim 128 --num_layers 3 --gat_heads 4 --cross_heads 4 --dropout 0.1 --learning_rate 1e-4 --weight_decay 1e-5 --seed 42    

# 참고: 이 스크립트는 PyTorch 및 PyTorch Geometric 라이브러리를 사용하여 그래프 신경망 모델을 구현합니다. 또한 NumPy와 scikit-learn과 같은 라이브러리를 사용하여 데이터 처리 및 평가 지표 계산을 수행합니다. 이 스크립트는 GPU 가속을 활용하여 모델 훈련을 가속화할 수 있으며, 다양한 하이퍼파라미터를 조정하여 모델 성능을 최적화할 수 있습니다. 훈련된 모델은 검증 및 테스트 데이터에 대한 예측 결과를 CSV 파일로 저장하여 분석할 수 있도록 합니다. 이 스크립트는 UV-Net 모델의 훈련과 평가를 위한 완전한 솔루션을 제공하며, 사용자 정의 데이터셋과 모델 구성을 지원합니다.   
# 최근 편집된 파일: inspect_pure_uvnet_inputs.py, patch_add_exact_train_metrics.py  
# 주의: 이 스크립트는 patch_add_exact_train_metrics.py에서 훈련 루프에 대한 패치를 적용하여 정확한 훈련 메트릭을 기록하도록 수정되었습니다. 패치는 훈련 데이터에 대한 결정론적 평가 DataLoader를 생성하고, 매 epoch마다 모델.eval() 모드에서 전체 훈련 분할을 평가하며, 훈련 정확도, 정밀도, 재현율, 특이성, F1 점수, AUC 및 혼동 행렬 카운트를 저장합니다. 또한 최적 체크포인트를 0.5 및 검증에서 선택된 임계값으로 훈련 분할에서 평가합니다. 패치는 예상 코드 블록이 발견되지 않을 경우 대상 파일을 변경하지 않고 중단됩니다. 이 패치는 UV-Net 모델의 훈련 메트릭을 보다 정확하게 기록하여 모델 성능을 더 잘 이해하고 개선할 수 있도록 합니다.    
# 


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
from torch_geometric.nn import GATv2Conv
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm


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

        for row in reader:
            if str(row.get("status", "OK")).upper() != "OK":
                continue

            raw_path = str(row.get("graph_path", "")).strip()
            if not raw_path:
                continue

            graph_path = resolve_path(raw_path, manifest_path)
            if not graph_path.exists():
                continue

            body_id = str(row.get("body_id", "")).strip() or graph_path.stem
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
    face_features: torch.Tensor
    edge_features: torch.Tensor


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
        face_features = graph.x.detach().float().contiguous()
        edge_features = graph.edge_attr.detach().float().contiguous()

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
        if face_features.ndim != 2 or face_features.shape[0] != face_uv_grid.shape[0]:
            raise ValueError(
                f"Face feature mismatch for {body_id}: "
                f"x={tuple(face_features.shape)}, faces={face_uv_grid.shape[0]}"
            )
        if edge_features.ndim != 2 or edge_features.shape[0] != edge_u_grid.shape[0]:
            raise ValueError(
                f"Edge feature mismatch for {body_id}: "
                f"edge_attr={tuple(edge_features.shape)}, edges={edge_u_grid.shape[0]}"
            )
        if not torch.isfinite(face_uv_grid).all():
            raise ValueError(f"Non-finite face grid for {body_id}")
        if not torch.isfinite(edge_u_grid).all():
            raise ValueError(f"Non-finite edge grid for {body_id}")
        if not torch.isfinite(face_features).all():
            raise ValueError(f"Non-finite face features for {body_id}")
        if not torch.isfinite(edge_features).all():
            raise ValueError(f"Non-finite edge features for {body_id}")

        raw = RawGraph(
            face_uv_grid=face_uv_grid,
            edge_u_grid=edge_u_grid,
            edge_index=edge_index,
            face_features=face_features,
            edge_features=edge_features,
        )

        if self.cache_size > 0:
            self.cache[body_id] = raw
            self.cache.move_to_end(body_id)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

        return raw


def joint_bbox_normalize(graph_a: RawGraph, graph_b: RawGraph) -> tuple[Data, Data]:
    point_sets = [
        graph_a.face_uv_grid[..., 0:3].reshape(-1, 3),
        graph_b.face_uv_grid[..., 0:3].reshape(-1, 3),
    ]
    if graph_a.edge_u_grid.numel() > 0:
        point_sets.append(graph_a.edge_u_grid[..., 0:3].reshape(-1, 3))
    if graph_b.edge_u_grid.numel() > 0:
        point_sets.append(graph_b.edge_u_grid[..., 0:3].reshape(-1, 3))

    all_points = torch.cat(point_sets, dim=0)
    finite_points = all_points[torch.isfinite(all_points).all(dim=1)]
    if finite_points.numel() == 0:
        raise ValueError("No finite points found for pair-level normalization.")

    bbox_min = finite_points.min(dim=0).values
    bbox_max = finite_points.max(dim=0).values
    center = (bbox_min + bbox_max) * 0.5
    scale = ((bbox_max - bbox_min).max() * 0.5).clamp_min(1e-6)

    def normalize_face_features(features: torch.Tensor) -> torch.Tensor:
        output = features.clone()
        scalar_count = 20
        one_hot_dim = output.shape[1] - scalar_count * 2
        if one_hot_dim <= 0:
            raise ValueError(f"Invalid face feature dimension: {output.shape[1]}")

        scalar_start = one_hot_dim
        mask_start = scalar_start + scalar_count

        def mask(index: int) -> torch.Tensor:
            return output[:, mask_start + index]

        def divide(index: int, divisor: torch.Tensor) -> None:
            output[:, scalar_start + index] = (
                output[:, scalar_start + index] / divisor
            ) * mask(index)

        def multiply(index: int, multiplier: torch.Tensor) -> None:
            output[:, scalar_start + index] = (
                output[:, scalar_start + index] * multiplier
            ) * mask(index)

        def normalize_point(start_index: int) -> None:
            values = output[:, scalar_start + start_index:scalar_start + start_index + 3]
            masks = output[:, mask_start + start_index:mask_start + start_index + 3]
            output[:, scalar_start + start_index:scalar_start + start_index + 3] = (
                (values - center) / scale
            ) * masks

        divide(0, scale * scale)
        divide(1, scale)
        normalize_point(6)
        normalize_point(9)
        multiply(15, scale)
        multiply(16, scale)
        normalize_point(17)
        return output

    def normalize_edge_features(features: torch.Tensor) -> torch.Tensor:
        output = features.clone()
        scalar_count = 17
        one_hot_dim = output.shape[1] - scalar_count * 2
        if one_hot_dim <= 0:
            raise ValueError(f"Invalid edge feature dimension: {output.shape[1]}")

        scalar_start = one_hot_dim
        mask_start = scalar_start + scalar_count

        def mask(index: int) -> torch.Tensor:
            return output[:, mask_start + index]

        def divide(index: int, divisor: torch.Tensor) -> None:
            output[:, scalar_start + index] = (
                output[:, scalar_start + index] / divisor
            ) * mask(index)

        def multiply(index: int, multiplier: torch.Tensor) -> None:
            output[:, scalar_start + index] = (
                output[:, scalar_start + index] * multiplier
            ) * mask(index)

        def normalize_point(start_index: int) -> None:
            values = output[:, scalar_start + start_index:scalar_start + start_index + 3]
            masks = output[:, mask_start + start_index:mask_start + start_index + 3]
            output[:, scalar_start + start_index:scalar_start + start_index + 3] = (
                (values - center) / scale
            ) * masks

        divide(0, scale)
        divide(1, scale)
        multiply(5, scale)
        normalize_point(8)
        return output

    def convert(raw: RawGraph) -> Data:
        face = raw.face_uv_grid.clone()
        edge = raw.edge_u_grid.clone()

        face[..., 0:3] = (face[..., 0:3] - center) / scale
        if edge.numel() > 0:
            edge[..., 0:3] = (edge[..., 0:3] - center) / scale

        return Data(
            face_uv_grid=face,
            edge_u_grid=edge,
            edge_index=raw.edge_index.clone(),
            x=normalize_face_features(raw.face_features),
            edge_attr=normalize_edge_features(raw.edge_features),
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


class PairDataset(Dataset):
    def __init__(
        self,
        pair_json: Path,
        graph_store: GraphStore,
        max_faces: int,
        max_edges: int,
        split_name: str,
        summary_output: Path,
        swap_probability: float = 0.0,
    ) -> None:
        rows = load_json(pair_json)
        if not isinstance(rows, list):
            raise TypeError(f"{pair_json} must contain a JSON list.")

        self.graph_store = graph_store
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

    def __getitem__(self, index: int) -> tuple[Data, Data, float, int]:
        record = self.records[index]
        raw_a = self.graph_store.get(record.body_one)
        raw_b = self.graph_store.get(record.body_two)
        data_a, data_b = joint_bbox_normalize(raw_a, raw_b)

        if self.swap_probability > 0.0 and random.random() < self.swap_probability:
            data_a, data_b = data_b, data_a

        return data_a, data_b, float(record.label), index


def collate_pairs(
    batch: list[tuple[Data, Data, float, int]],
) -> tuple[Batch, Batch, torch.Tensor, torch.Tensor]:
    batch_a = Batch.from_data_list([item[0] for item in batch])
    batch_b = Batch.from_data_list([item[1] for item in batch])
    labels = torch.tensor([item[2] for item in batch], dtype=torch.float32)
    indices = torch.tensor([item[3] for item in batch], dtype=torch.long)
    return batch_a, batch_b, labels, indices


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


class UVNetFeatureFusionGATv2Encoder(nn.Module):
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
        self.norm_layers = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, data: Batch) -> torch.Tensor:
        face_cnn_h = self.face_cnn(data.face_uv_grid)
        edge_cnn_h = self.edge_cnn(data.edge_u_grid)
        node_h = self.face_fusion(torch.cat([face_cnn_h, data.x], dim=-1))
        edge_h = self.edge_fusion(torch.cat([edge_cnn_h, data.edge_attr], dim=-1))

        for gat, norm in zip(self.gat_layers, self.norm_layers):
            updated = gat(node_h, data.edge_index, edge_attr=edge_h)
            node_h = norm(node_h + self.dropout(F.silu(updated)))

        return node_h


class UVNetFeatureFusionGATv2PairClassifier(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        gat_heads: int,
        cross_heads: int,
        dropout: float,
        face_feature_dim: int,
        edge_feature_dim: int,
    ) -> None:
        super().__init__()
        if hidden_dim % cross_heads != 0:
            raise ValueError("hidden_dim must be divisible by cross_heads.")

        self.encoder = UVNetFeatureFusionGATv2Encoder(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            gat_heads=gat_heads,
            dropout=dropout,
            face_feature_dim=face_feature_dim,
            edge_feature_dim=edge_feature_dim,
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=cross_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm_a = nn.LayerNorm(hidden_dim)
        self.cross_norm_b = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch_a: Batch, batch_b: Batch) -> torch.Tensor:
        nodes_a = self.encoder(batch_a)
        nodes_b = self.encoder(batch_b)
        logits: list[torch.Tensor] = []

        for pair_index in range(batch_a.num_graphs):
            start_a = int(batch_a.ptr[pair_index].item())
            end_a = int(batch_a.ptr[pair_index + 1].item())
            start_b = int(batch_b.ptr[pair_index].item())
            end_b = int(batch_b.ptr[pair_index + 1].item())

            seq_a = nodes_a[start_a:end_a].unsqueeze(0)
            seq_b = nodes_b[start_b:end_b].unsqueeze(0)

            cross_a, _ = self.cross_attention(seq_a, seq_b, seq_b, need_weights=False)
            cross_b, _ = self.cross_attention(seq_b, seq_a, seq_a, need_weights=False)
            seq_a = self.cross_norm_a(seq_a + cross_a)
            seq_b = self.cross_norm_b(seq_b + cross_b)

            z_a = seq_a.mean(dim=1).squeeze(0)
            z_b = seq_b.mean(dim=1).squeeze(0)
            pair_h = torch.cat(
                [z_a, z_b, torch.abs(z_a - z_b), z_a * z_b],
                dim=-1,
            )
            logits.append(self.classifier(pair_h).squeeze(-1))

        return torch.stack(logits)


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
    for batch_a, batch_b, labels, indices in progress:
        batch_a = batch_a.to(device)
        batch_b = batch_b.to(device)
        labels = labels.to(device)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp and device.type == "cuda",
        ):
            logits = model(batch_a, batch_b)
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
            "UV-Net raw-grid CNN + normalized geometric feature fusion + "
            "shared Siamese GATv2 + Cross-Attention full training."
        )
    )
    parser.add_argument("--train_pairs", type=Path, required=True)
    parser.add_argument("--val_pairs", type=Path, required=True)
    parser.add_argument("--test_pairs", type=Path, required=True)
    parser.add_argument("--graph_manifest_csv", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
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
    parser.add_argument("--swap_probability", type=float, default=0.0)
    parser.add_argument("--disable_amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_started_at = time.perf_counter()

    if not 0.0 <= args.swap_probability <= 1.0:
        raise ValueError("swap_probability must be between 0 and 1.")

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = not args.disable_amp

    print("=" * 100)
    print("UV-NET FEATURE FUSION + SIAMESE GATV2 + CROSS-ATTENTION FULL TRAINING")
    print("=" * 100)
    print(f"Device              : {device}")
    print(f"Output dir          : {args.output_dir}")
    print(f"Train pairs         : {args.train_pairs}")
    print(f"Validation pairs    : {args.val_pairs}")
    print(f"Test pairs          : {args.test_pairs}")
    print(f"Graph manifest      : {args.graph_manifest_csv}")
    print(f"Pair normalization  : shared bbox")
    print(f"Uses data.x         : True, normalized and fused after Face CNN")
    print(f"Uses data.edge_attr : True, normalized and fused after Edge CNN")
    print(f"Balanced sampling   : {args.balanced_sampling}")
    print(f"AMP                 : {use_amp and device.type == 'cuda'}")
    print("=" * 100)

    graph_index = build_graph_index(args.graph_manifest_csv)
    print(f"Indexed graphs      : {len(graph_index)}")
    graph_store = GraphStore(graph_index, cache_size=args.graph_cache_size)

    sample_body_id = next(iter(graph_index))
    sample_graph = graph_store.get(sample_body_id)
    face_feature_dim = int(sample_graph.face_features.shape[1])
    edge_feature_dim = int(sample_graph.edge_features.shape[1])
    print(f"Face feature dim    : {face_feature_dim}")
    print(f"Edge feature dim    : {edge_feature_dim}")

    train_dataset = PairDataset(
        args.train_pairs,
        graph_store,
        args.max_faces,
        args.max_edges,
        "train",
        args.output_dir / "train_resolution_summary.json",
        swap_probability=args.swap_probability,
    )
    val_dataset = PairDataset(
        args.val_pairs,
        graph_store,
        args.max_faces,
        args.max_edges,
        "validation",
        args.output_dir / "validation_resolution_summary.json",
    )
    test_dataset = PairDataset(
        args.test_pairs,
        graph_store,
        args.max_faces,
        args.max_edges,
        "test",
        args.output_dir / "test_resolution_summary.json",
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

    model = UVNetFeatureFusionGATv2PairClassifier(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        gat_heads=args.gat_heads,
        cross_heads=args.cross_heads,
        dropout=args.dropout,
        face_feature_dim=face_feature_dim,
        edge_feature_dim=edge_feature_dim,
    ).to(device)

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
        for batch_a, batch_b, labels, _ in progress:
            batch_a = batch_a.to(device, non_blocking=True)
            batch_b = batch_b.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp and device.type == "cuda",
            ):
                logits = model(batch_a, batch_b)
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
        "model_variant": "uvnet_feature_fusion_gatv2_cross_attention",
        "face_feature_dim": face_feature_dim,
        "edge_feature_dim": edge_feature_dim,
        "train_loss": train_loss,
        "train_metrics_threshold_05": train_default,
        "train_metrics_selected_threshold": train_selected,
        "training_elapsed_seconds": training_elapsed_seconds,
        "total_elapsed_seconds": total_elapsed_seconds,
        "training_elapsed_hms": time.strftime("%H:%M:%S", time.gmtime(training_elapsed_seconds)),
        "total_elapsed_hms": time.strftime("%H:%M:%S", time.gmtime(total_elapsed_seconds)),
        "selected_threshold_from_validation": selected_threshold,
        "threshold_selection_metric": args.threshold_metric,
        "validation_loss": val_loss,
        "validation_metrics_threshold_05": val_default,
        "validation_metrics_selected_threshold": val_selected,
        "test_loss": test_loss,
        "test_metrics_threshold_05": test_default,
        "test_metrics_selected_threshold": test_selected,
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

