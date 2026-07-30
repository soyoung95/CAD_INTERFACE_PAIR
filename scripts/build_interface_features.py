from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from tqdm import tqdm

from project_utils import load_project_config
from manifest_integrity import ensure_manifest_ready


EPS = 1e-8
DISTANCE_THRESHOLDS = (0.01, 0.02, 0.05, 0.10, 0.20)
SUMMARY_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
SUMMARY_TOP_K = (1, 2, 4, 8)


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


@dataclass
class RawGraph:
    face_uv_grid: torch.Tensor
    edge_u_grid: torch.Tensor
    edge_index: torch.Tensor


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


class GraphStore:
    def __init__(self, graph_index: dict[str, GraphRecord], cache_size: int) -> None:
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


def load_pair_records(
    pair_json: Path,
    graph_index: dict[str, GraphRecord],
    max_faces: int,
    max_edges: int,
) -> list[PairRecord]:
    rows = load_json(pair_json)
    if not isinstance(rows, list):
        raise TypeError(f"{pair_json} must contain a JSON list.")

    records: list[PairRecord] = []
    for row in rows:
        body_one = str(row.get("body_one", "")).strip()
        body_two = str(row.get("body_two", "")).strip()
        label = parse_int(row.get("label"))
        record_a = graph_index.get(body_one)
        record_b = graph_index.get(body_two)
        if record_a is None or record_b is None or label not in (0, 1):
            continue
        if max_faces > 0 and (
            record_a.num_faces > max_faces or record_b.num_faces > max_faces
        ):
            continue
        if max_edges > 0 and (
            record_a.num_edges > max_edges or record_b.num_edges > max_edges
        ):
            continue
        records.append(
            PairRecord(
                body_one=body_one,
                body_two=body_two,
                label=label,
                assembly_key=str(row.get("assembly_key", "")),
                pair_key=str(row.get("pair_key", "")),
            )
        )
    if not records:
        raise RuntimeError(f"No usable pair records found: {pair_json}")
    return records


def pair_bbox_normalize(graph_a: RawGraph, graph_b: RawGraph) -> tuple[RawGraph, RawGraph]:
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

    def convert(raw: RawGraph) -> RawGraph:
        face = raw.face_uv_grid.clone()
        edge = raw.edge_u_grid.clone()
        face[..., 0:3] = (face[..., 0:3] - center) / scale
        if edge.numel() > 0:
            edge[..., 0:3] = (edge[..., 0:3] - center) / scale
        return RawGraph(face, edge, raw.edge_index)

    return convert(graph_a), convert(graph_b)


def normalize_vectors(vectors: torch.Tensor) -> torch.Tensor:
    norms = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True).clamp_min(EPS)
    return vectors / norms


def valid_face_samples(face_grid: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    point_sets: list[torch.Tensor] = []
    normal_sets: list[torch.Tensor] = []
    for face in face_grid:
        points = face[..., 0:3].reshape(-1, 3)
        normals = face[..., 3:6].reshape(-1, 3)
        mask = face[..., 6].reshape(-1) > 0.5
        finite = torch.isfinite(points).all(dim=1) & torch.isfinite(normals).all(dim=1)
        valid = mask & finite
        if not bool(valid.any()):
            valid = finite
        if not bool(valid.any()):
            valid = torch.ones(points.shape[0], dtype=torch.bool)
        point_sets.append(points[valid])
        normal_sets.append(normalize_vectors(normals[valid]))
    return point_sets, normal_sets


def edge_samples(edge_grid: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    point_sets: list[torch.Tensor] = []
    tangent_sets: list[torch.Tensor] = []
    for edge in edge_grid:
        points = edge[..., 0:3].reshape(-1, 3)
        tangents = edge[..., 3:6].reshape(-1, 3)
        finite = torch.isfinite(points).all(dim=1) & torch.isfinite(tangents).all(dim=1)
        if not bool(finite.any()):
            finite = torch.ones(points.shape[0], dtype=torch.bool)
        point_sets.append(points[finite])
        tangent_sets.append(normalize_vectors(tangents[finite]))
    return point_sets, tangent_sets


def centroids(point_sets: list[torch.Tensor]) -> torch.Tensor:
    if not point_sets:
        return torch.empty((0, 3), dtype=torch.float32)
    return torch.stack([points.mean(dim=0) for points in point_sets], dim=0)


def as_numpy(values: Iterable[float] | torch.Tensor) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return np.zeros(1, dtype=np.float64)
    return array


def summary_features(prefix: str, values: Iterable[float] | torch.Tensor) -> dict[str, float]:
    array = as_numpy(values)
    result = {
        f"{prefix}_min": float(array.min()),
        f"{prefix}_mean": float(array.mean()),
        f"{prefix}_std": float(array.std()),
        f"{prefix}_max": float(array.max()),
    }
    for quantile in SUMMARY_QUANTILES:
        result[f"{prefix}_q{int(quantile * 100):02d}"] = float(
            np.quantile(array, quantile)
        )
    sorted_array = np.sort(array)
    for top_k in SUMMARY_TOP_K:
        count = min(top_k, sorted_array.size)
        result[f"{prefix}_lowest_{top_k}_mean"] = float(sorted_array[:count].mean())
    return result


def distance_fraction_features(prefix: str, values: Iterable[float] | torch.Tensor) -> dict[str, float]:
    array = as_numpy(values)
    return {
        f"{prefix}_frac_le_{str(threshold).replace('.', 'p')}": float(
            (array <= threshold).mean()
        )
        for threshold in DISTANCE_THRESHOLDS
    }


def closest_pair_indices(distance_matrix: torch.Tensor, max_pairs: int) -> list[tuple[int, int]]:
    if distance_matrix.numel() == 0:
        return []
    count = min(max_pairs, distance_matrix.numel())
    flat_indices = torch.topk(
        distance_matrix.flatten(),
        k=count,
        largest=False,
    ).indices
    width = distance_matrix.shape[1]
    return [
        (int(index.item() // width), int(index.item() % width))
        for index in flat_indices
    ]


def exact_face_interface(
    points_a: list[torch.Tensor],
    normals_a: list[torch.Tensor],
    points_b: list[torch.Tensor],
    normals_b: list[torch.Tensor],
    candidate_pairs: list[tuple[int, int]],
) -> tuple[list[float], list[float], list[float], list[float]]:
    distances: list[float] = []
    signed_alignment: list[float] = []
    absolute_alignment: list[float] = []
    opposing_alignment: list[float] = []

    for index_a, index_b in candidate_pairs:
        distance_matrix = torch.cdist(points_a[index_a], points_b[index_b])
        flat_index = int(distance_matrix.argmin().item())
        width = distance_matrix.shape[1]
        sample_a = flat_index // width
        sample_b = flat_index % width
        distance = float(distance_matrix[sample_a, sample_b].item())
        dot = float(
            torch.dot(normals_a[index_a][sample_a], normals_b[index_b][sample_b])
            .clamp(-1.0, 1.0)
            .item()
        )
        distances.append(distance)
        signed_alignment.append(dot)
        absolute_alignment.append(abs(dot))
        opposing_alignment.append((1.0 - dot) * 0.5)

    return distances, signed_alignment, absolute_alignment, opposing_alignment


def exact_edge_interface(
    points_a: list[torch.Tensor],
    tangents_a: list[torch.Tensor],
    points_b: list[torch.Tensor],
    tangents_b: list[torch.Tensor],
    candidate_pairs: list[tuple[int, int]],
) -> tuple[list[float], list[float]]:
    distances: list[float] = []
    tangent_alignment: list[float] = []

    for index_a, index_b in candidate_pairs:
        distance_matrix = torch.cdist(points_a[index_a], points_b[index_b])
        flat_index = int(distance_matrix.argmin().item())
        width = distance_matrix.shape[1]
        sample_a = flat_index // width
        sample_b = flat_index % width
        distance = float(distance_matrix[sample_a, sample_b].item())
        dot = float(
            torch.dot(tangents_a[index_a][sample_a], tangents_b[index_b][sample_b])
            .clamp(-1.0, 1.0)
            .item()
        )
        distances.append(distance)
        tangent_alignment.append(abs(dot))

    return distances, tangent_alignment


def bidirectional_nearest(distance_matrix: torch.Tensor) -> torch.Tensor:
    if distance_matrix.numel() == 0:
        return torch.zeros(1, dtype=torch.float32)
    nearest_a = distance_matrix.min(dim=1).values
    nearest_b = distance_matrix.min(dim=0).values
    return torch.cat([nearest_a, nearest_b], dim=0)


def extract_interface_features(
    graph_a: RawGraph,
    graph_b: RawGraph,
    max_face_pairs: int,
    max_edge_pairs: int,
) -> dict[str, float]:
    graph_a, graph_b = pair_bbox_normalize(graph_a, graph_b)
    features: dict[str, float] = {}

    face_points_a, face_normals_a = valid_face_samples(graph_a.face_uv_grid)
    face_points_b, face_normals_b = valid_face_samples(graph_b.face_uv_grid)
    face_centroids_a = centroids(face_points_a)
    face_centroids_b = centroids(face_points_b)
    face_centroid_distances = torch.cdist(face_centroids_a, face_centroids_b)
    face_nearest_distances = bidirectional_nearest(face_centroid_distances)
    face_candidates = closest_pair_indices(face_centroid_distances, max_face_pairs)
    (
        face_exact_distances,
        face_signed_alignment,
        face_absolute_alignment,
        face_opposing_alignment,
    ) = exact_face_interface(
        face_points_a,
        face_normals_a,
        face_points_b,
        face_normals_b,
        face_candidates,
    )

    features["face_count_a"] = float(len(face_points_a))
    features["face_count_b"] = float(len(face_points_b))
    features["face_count_abs_diff"] = float(abs(len(face_points_a) - len(face_points_b)))
    features["face_count_ratio"] = float(
        min(len(face_points_a), len(face_points_b))
        / max(1, max(len(face_points_a), len(face_points_b)))
    )
    features.update(summary_features("face_centroid_dist", face_centroid_distances))
    features.update(distance_fraction_features("face_centroid_dist", face_centroid_distances))
    features.update(summary_features("face_nearest_centroid_dist", face_nearest_distances))
    features.update(
        distance_fraction_features("face_nearest_centroid_dist", face_nearest_distances)
    )
    features.update(summary_features("face_exact_min_dist", face_exact_distances))
    features.update(distance_fraction_features("face_exact_min_dist", face_exact_distances))
    features.update(summary_features("face_normal_signed", face_signed_alignment))
    features.update(summary_features("face_normal_abs", face_absolute_alignment))
    features.update(summary_features("face_normal_opposing", face_opposing_alignment))

    edge_points_a, edge_tangents_a = edge_samples(graph_a.edge_u_grid)
    edge_points_b, edge_tangents_b = edge_samples(graph_b.edge_u_grid)
    features["edge_count_a"] = float(len(edge_points_a))
    features["edge_count_b"] = float(len(edge_points_b))
    features["edge_count_abs_diff"] = float(abs(len(edge_points_a) - len(edge_points_b)))
    features["edge_count_ratio"] = float(
        min(len(edge_points_a), len(edge_points_b))
        / max(1, max(len(edge_points_a), len(edge_points_b)))
    )

    if edge_points_a and edge_points_b:
        edge_centroids_a = centroids(edge_points_a)
        edge_centroids_b = centroids(edge_points_b)
        edge_centroid_distances = torch.cdist(edge_centroids_a, edge_centroids_b)
        edge_nearest_distances = bidirectional_nearest(edge_centroid_distances)
        edge_candidates = closest_pair_indices(edge_centroid_distances, max_edge_pairs)
        edge_exact_distances, edge_tangent_alignment = exact_edge_interface(
            edge_points_a,
            edge_tangents_a,
            edge_points_b,
            edge_tangents_b,
            edge_candidates,
        )
    else:
        edge_centroid_distances = torch.zeros(1, dtype=torch.float32)
        edge_nearest_distances = torch.zeros(1, dtype=torch.float32)
        edge_exact_distances = [0.0]
        edge_tangent_alignment = [0.0]

    features.update(summary_features("edge_centroid_dist", edge_centroid_distances))
    features.update(distance_fraction_features("edge_centroid_dist", edge_centroid_distances))
    features.update(summary_features("edge_nearest_centroid_dist", edge_nearest_distances))
    features.update(
        distance_fraction_features("edge_nearest_centroid_dist", edge_nearest_distances)
    )
    features.update(summary_features("edge_exact_min_dist", edge_exact_distances))
    features.update(distance_fraction_features("edge_exact_min_dist", edge_exact_distances))
    features.update(summary_features("edge_tangent_abs", edge_tangent_alignment))

    return features


RANK_FEATURE_DIRECTIONS = {
    "face_exact_min_dist_min": "lower",
    "face_exact_min_dist_lowest_4_mean": "lower",
    "face_nearest_centroid_dist_min": "lower",
    "face_nearest_centroid_dist_lowest_4_mean": "lower",
    "edge_exact_min_dist_min": "lower",
    "edge_exact_min_dist_lowest_4_mean": "lower",
    "edge_nearest_centroid_dist_min": "lower",
    "edge_nearest_centroid_dist_lowest_4_mean": "lower",
    "face_normal_opposing_mean": "higher",
    "face_normal_opposing_q90": "higher",
    "face_normal_abs_mean": "higher",
    "edge_tangent_abs_mean": "higher",
}


def add_assembly_rank_features(rows: list[dict[str, Any]]) -> list[str]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["assembly_key"])].append(index)

    rank_names: list[str] = ["assembly_candidate_count"]
    for feature_name in RANK_FEATURE_DIRECTIONS:
        rank_names.extend(
            [
                f"rank_{feature_name}_percentile",
                f"rank_{feature_name}_gap_to_best",
            ]
        )

    for indices in groups.values():
        candidate_count = len(indices)
        for index in indices:
            rows[index]["assembly_candidate_count"] = float(candidate_count)

        for feature_name, direction in RANK_FEATURE_DIRECTIONS.items():
            values = np.asarray(
                [float(rows[index][feature_name]) for index in indices],
                dtype=np.float64,
            )
            if direction == "lower":
                order = np.argsort(values, kind="mergesort")
                best = float(values.min())
                gaps = values - best
            else:
                order = np.argsort(-values, kind="mergesort")
                best = float(values.max())
                gaps = best - values

            ranks = np.empty(candidate_count, dtype=np.float64)
            ranks[order] = np.arange(candidate_count, dtype=np.float64)
            denominator = max(1, candidate_count - 1)
            percentiles = ranks / denominator

            for local_index, row_index in enumerate(indices):
                rows[row_index][f"rank_{feature_name}_percentile"] = float(
                    percentiles[local_index]
                )
                rows[row_index][f"rank_{feature_name}_gap_to_best"] = float(
                    gaps[local_index]
                )

    return rank_names


def read_existing_rows(csv_path: Path) -> dict[str, dict[str, Any]]:
    if not csv_path.exists():
        return {}
    existing: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            existing[str(row["stable_key"])] = row
    return existing


def write_rows(csv_path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_split(
    split_name: str,
    pair_json: Path,
    graph_store: GraphStore,
    output_dir: Path,
    max_faces: int,
    max_edges: int,
    max_face_pairs: int,
    max_edge_pairs: int,
    checkpoint_interval: int,
) -> None:
    records = load_pair_records(
        pair_json,
        graph_store.graph_index,
        max_faces=max_faces,
        max_edges=max_edges,
    )
    raw_csv_path = output_dir / f"{split_name}_interface_features_raw.csv"
    final_csv_path = output_dir / f"{split_name}_interface_features.csv"
    npz_path = output_dir / f"{split_name}_interface_features.npz"
    existing = read_existing_rows(raw_csv_path)

    rows: list[dict[str, Any]] = []
    feature_names: list[str] | None = None
    progress = tqdm(records, desc=f"Interface features {split_name}", dynamic_ncols=True)
    for record_index, record in enumerate(progress):
        existing_row = existing.get(record.stable_key)
        if existing_row is not None:
            row = dict(existing_row)
            for key, value in list(row.items()):
                if key not in {
                    "stable_key",
                    "assembly_key",
                    "pair_key",
                    "body_one",
                    "body_two",
                    "label",
                }:
                    row[key] = float(value)
            row["label"] = int(row["label"])
        else:
            graph_a = graph_store.get(record.body_one)
            graph_b = graph_store.get(record.body_two)
            features = extract_interface_features(
                graph_a,
                graph_b,
                max_face_pairs=max_face_pairs,
                max_edge_pairs=max_edge_pairs,
            )
            if feature_names is None:
                feature_names = sorted(features.keys())
            row = {
                "stable_key": record.stable_key,
                "assembly_key": record.assembly_key,
                "pair_key": record.pair_key,
                "body_one": record.body_one,
                "body_two": record.body_two,
                "label": record.label,
                **features,
            }
        rows.append(row)

        if checkpoint_interval > 0 and (record_index + 1) % checkpoint_interval == 0:
            metadata_names = [
                "stable_key",
                "assembly_key",
                "pair_key",
                "body_one",
                "body_two",
                "label",
            ]
            current_feature_names = sorted(
                key for key in rows[0].keys() if key not in metadata_names
            )
            write_rows(raw_csv_path, rows, metadata_names + current_feature_names)

    metadata_names = [
        "stable_key",
        "assembly_key",
        "pair_key",
        "body_one",
        "body_two",
        "label",
    ]
    base_feature_names = sorted(
        key for key in rows[0].keys() if key not in metadata_names
    )
    write_rows(raw_csv_path, rows, metadata_names + base_feature_names)

    rank_feature_names = add_assembly_rank_features(rows)
    final_feature_names = base_feature_names + rank_feature_names
    write_rows(final_csv_path, rows, metadata_names + final_feature_names)

    feature_matrix = np.asarray(
        [[float(row[name]) for name in final_feature_names] for row in rows],
        dtype=np.float32,
    )
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    stable_keys = np.asarray([str(row["stable_key"]) for row in rows])
    assembly_keys = np.asarray([str(row["assembly_key"]) for row in rows])
    np.savez_compressed(
        npz_path,
        features=feature_matrix,
        labels=labels,
        stable_keys=stable_keys,
        assembly_keys=assembly_keys,
        feature_names=np.asarray(final_feature_names),
    )

    summary = {
        "split": split_name,
        "pair_json": str(pair_json),
        "record_count": len(rows),
        "feature_dim": len(final_feature_names),
        "base_feature_dim": len(base_feature_names),
        "rank_feature_dim": len(rank_feature_names),
        "max_face_pairs": max_face_pairs,
        "max_edge_pairs": max_edge_pairs,
        "uses_labels_for_features": False,
        "feature_names": final_feature_names,
        "npz_path": str(npz_path.resolve()),
        "csv_path": str(final_csv_path.resolve()),
    }
    save_json(output_dir / f"{split_name}_interface_feature_summary.json", summary)

    print("-" * 100)
    print(f"Split                : {split_name}")
    print(f"Records              : {len(rows)}")
    print(f"Feature dimension    : {len(final_feature_names)}")
    print(f"Output NPZ           : {npz_path.resolve()}")
    print(f"Output CSV           : {final_csv_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build label-free face distance, edge distance, normal alignment, "
            "tangent alignment, and within-assembly rank features."
        )
    )
    parser.add_argument(
        "--project_config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config" / "project_paths.json",
    )
    parser.add_argument("--graph_cache_size", type=int, default=256)
    parser.add_argument("--max_face_pairs", type=int, default=12)
    parser.add_argument("--max_edge_pairs", type=int, default=24)
    parser.add_argument("--checkpoint_interval", type=int, default=250)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "validation", "test"],
        default=["train", "validation", "test"],
    )
    args = parser.parse_args()

    ensure_manifest_ready(args.project_config, verbose=True)
    project_config, project_root = load_project_config(args.project_config)
    graph_manifest = Path(project_config["graph_manifest_csv"])
    output_dir = Path(project_config["interface_feature_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("CAD INTERFACE FEATURE EXTRACTION")
    print("=" * 100)
    print(f"Project root         : {project_root}")
    print(f"Project config       : {args.project_config.resolve()}")
    print(f"Graph manifest       : {graph_manifest}")
    print(f"Output directory     : {output_dir}")
    print(f"Face candidate pairs : {args.max_face_pairs}")
    print(f"Edge candidate pairs : {args.max_edge_pairs}")
    print("Uses labels          : False")
    print("=" * 100)

    graph_index = build_graph_index(graph_manifest)
    graph_store = GraphStore(graph_index, cache_size=args.graph_cache_size)
    split_paths = {
        "train": Path(project_config["train_pairs"]),
        "validation": Path(project_config["val_pairs"]),
        "test": Path(project_config["test_pairs"]),
    }

    for split_name in args.splits:
        build_split(
            split_name=split_name,
            pair_json=split_paths[split_name],
            graph_store=graph_store,
            output_dir=output_dir,
            max_faces=int(project_config.get("max_faces", 512)),
            max_edges=int(project_config.get("max_edges", 10000)),
            max_face_pairs=args.max_face_pairs,
            max_edge_pairs=args.max_edge_pairs,
            checkpoint_interval=args.checkpoint_interval,
        )

    print("=" * 100)
    print("INTERFACE FEATURE EXTRACTION DONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
