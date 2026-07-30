from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


@dataclass(frozen=True)
class PairRecord:
    body_a: str
    body_b: str
    label: int
    stable_key: str | None
    assembly_key: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build intrinsic geometric and topological pair features."
    )
    parser.add_argument(
        "--manifest_csv",
        type=Path,
        default=Path("data/manifest/graph_manifest.csv"),
    )
    parser.add_argument(
        "--train_pairs",
        type=Path,
        default=Path("data/pairs/train_pairs.json"),
    )
    parser.add_argument(
        "--val_pairs",
        type=Path,
        default=Path("data/pairs/validation_pairs.json"),
    )
    parser.add_argument(
        "--test_pairs",
        type=Path,
        default=Path("data/pairs/test_pairs.json"),
    )
    parser.add_argument(
        "--reference_feature_dir",
        type=Path,
        default=Path("data/interface_features"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/intrinsic_aux_features_v1"),
    )
    return parser.parse_args()


def first_value(
    record: dict[str, Any],
    candidates: tuple[str, ...],
    required: bool = True,
) -> Any:
    for key in candidates:
        if key in record and record[key] is not None:
            return record[key]

    if required:
        raise KeyError(
            f"Missing required keys. Expected one of: {candidates}. "
            f"Available keys: {sorted(record.keys())}"
        )

    return None


def unwrap_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload

    if isinstance(payload, dict):
        for key in ("pairs", "records", "items", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return value

    raise TypeError(
        "Pair JSON must contain a list or a dictionary containing a list."
    )


def load_pair_records(path: Path) -> list[PairRecord]:
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    raw_records = unwrap_records(payload)
    records: list[PairRecord] = []

    for raw in raw_records:
        body_a = str(
            first_value(
                raw,
                (
                    "body_one",
                    "body_a",
                    "body_id_a",
                    "part_a",
                    "part_one",
                    "body1",
                ),
            )
        )
        body_b = str(
            first_value(
                raw,
                (
                    "body_two",
                    "body_b",
                    "body_id_b",
                    "part_b",
                    "part_two",
                    "body2",
                ),
            )
        )
        label = int(
            first_value(
                raw,
                (
                    "label",
                    "target",
                    "y",
                ),
            )
        )

        stable_key_raw = first_value(
            raw,
            (
                "stable_key",
                "pair_key",
                "key",
            ),
            required=False,
        )
        assembly_key_raw = first_value(
            raw,
            (
                "assembly_key",
                "assembly_id",
                "assembly",
            ),
            required=False,
        )

        records.append(
            PairRecord(
                body_a=body_a,
                body_b=body_b,
                label=label,
                stable_key=(
                    str(stable_key_raw)
                    if stable_key_raw is not None
                    else None
                ),
                assembly_key=(
                    str(assembly_key_raw)
                    if assembly_key_raw is not None
                    else None
                ),
            )
        )

    return records


def resolve_graph_path(
    manifest_path: Path,
    graph_path: str,
) -> Path:
    path = Path(graph_path)

    if path.is_absolute():
        return path

    return (manifest_path.parent / path).resolve()


def build_graph_index(
    manifest_path: Path,
) -> dict[str, Path]:
    manifest = pd.read_csv(manifest_path)
    manifest = manifest[manifest["status"].eq("OK")].copy()

    graph_index: dict[str, Path] = {}

    for row in manifest.itertuples(index=False):
        body_id = str(row.body_id)
        graph_path = resolve_graph_path(
            manifest_path,
            str(row.graph_path),
        )
        graph_index[body_id] = graph_path

    return graph_index


def load_graph(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)

    return torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )


def collect_type_vocabularies(
    body_ids: list[str],
    graph_index: dict[str, Path],
) -> tuple[list[int], list[int]]:
    surface_ids: set[int] = set()
    curve_ids: set[int] = set()

    for body_id in tqdm(
        body_ids,
        desc="Scanning graph type IDs",
    ):
        graph_path = graph_index.get(body_id)

        if graph_path is None:
            raise KeyError(f"Body ID missing from manifest: {body_id}")

        graph = load_graph(graph_path)

        if not hasattr(graph, "surface_type_ids"):
            raise AttributeError(
                f"surface_type_ids missing from graph: {graph_path}"
            )

        if not hasattr(graph, "curve_type_ids"):
            raise AttributeError(
                f"curve_type_ids missing from graph: {graph_path}"
            )

        surface_ids.update(
            int(value)
            for value in graph.surface_type_ids.reshape(-1).tolist()
        )
        curve_ids.update(
            int(value)
            for value in graph.curve_type_ids.reshape(-1).tolist()
        )

    return sorted(surface_ids), sorted(curve_ids)


def normalized_histogram(
    values: torch.Tensor,
    value_to_index: dict[int, int],
) -> np.ndarray:
    histogram = np.zeros(
        len(value_to_index),
        dtype=np.float32,
    )

    flat_values = values.reshape(-1).tolist()

    for value in flat_values:
        index = value_to_index[int(value)]
        histogram[index] += 1.0

    total = float(histogram.sum())

    if total > 0.0:
        histogram /= total

    return histogram


def build_body_descriptor(
    graph: Any,
    surface_to_index: dict[int, int],
    curve_to_index: dict[int, int],
) -> np.ndarray:
    surface_type_ids = graph.surface_type_ids.reshape(-1)
    curve_type_ids = graph.curve_type_ids.reshape(-1)

    face_count = float(surface_type_ids.numel())
    curve_count = float(curve_type_ids.numel())

    surface_histogram = normalized_histogram(
        surface_type_ids,
        surface_to_index,
    )
    curve_histogram = normalized_histogram(
        curve_type_ids,
        curve_to_index,
    )

    return np.concatenate(
        [
            np.asarray(
                [face_count, curve_count],
                dtype=np.float32,
            ),
            surface_histogram,
            curve_histogram,
        ],
        axis=0,
    ).astype(np.float32)


def build_body_descriptors(
    body_ids: list[str],
    graph_index: dict[str, Path],
    surface_ids: list[int],
    curve_ids: list[int],
) -> dict[str, np.ndarray]:
    surface_to_index = {
        value: index
        for index, value in enumerate(surface_ids)
    }
    curve_to_index = {
        value: index
        for index, value in enumerate(curve_ids)
    }

    descriptors: dict[str, np.ndarray] = {}

    for body_id in tqdm(
        body_ids,
        desc="Building intrinsic body descriptors",
    ):
        graph = load_graph(graph_index[body_id])
        descriptors[body_id] = build_body_descriptor(
            graph,
            surface_to_index,
            curve_to_index,
        )

    return descriptors


def symmetric_ratio(a: float, b: float) -> float:
    maximum = max(a, b)

    if maximum <= 0.0:
        return 1.0

    return min(a, b) / maximum


def build_pair_feature(
    descriptor_a: np.ndarray,
    descriptor_b: np.ndarray,
) -> np.ndarray:
    face_count_a = float(descriptor_a[0])
    face_count_b = float(descriptor_b[0])
    curve_count_a = float(descriptor_a[1])
    curve_count_b = float(descriptor_b[1])

    count_features = np.asarray(
        [
            face_count_a + face_count_b,
            abs(face_count_a - face_count_b),
            symmetric_ratio(face_count_a, face_count_b),
            curve_count_a + curve_count_b,
            abs(curve_count_a - curve_count_b),
            symmetric_ratio(curve_count_a, curve_count_b),
        ],
        dtype=np.float32,
    )

    distribution_a = descriptor_a[2:]
    distribution_b = descriptor_b[2:]

    distribution_features = np.concatenate(
        [
            distribution_a + distribution_b,
            np.abs(distribution_a - distribution_b),
            distribution_a * distribution_b,
        ],
        axis=0,
    ).astype(np.float32)

    return np.concatenate(
        [
            count_features,
            distribution_features,
        ],
        axis=0,
    ).astype(np.float32)


def build_feature_names(
    surface_ids: list[int],
    curve_ids: list[int],
) -> list[str]:
    names = [
        "face_count_sum",
        "face_count_abs_diff",
        "face_count_ratio_symmetric",
        "curve_count_sum",
        "curve_count_abs_diff",
        "curve_count_ratio_symmetric",
    ]

    base_names = [
        *(f"surface_type_{value}_fraction" for value in surface_ids),
        *(f"curve_type_{value}_fraction" for value in curve_ids),
    ]

    for suffix in ("sum", "abs_diff", "product"):
        names.extend(
            f"{base_name}_{suffix}"
            for base_name in base_names
        )

    return names

def align_records_to_reference(
    records: list[PairRecord],
    reference_stable_keys: np.ndarray,
    reference_labels: np.ndarray,
) -> list[PairRecord]:
    if len(reference_stable_keys) != len(reference_labels):
        raise ValueError(
            "Reference stable key and label counts do not match: "
            f"{len(reference_stable_keys)} != {len(reference_labels)}"
        )

    missing_record_keys = [
        index
        for index, record in enumerate(records)
        if record.stable_key is None
    ]

    if missing_record_keys:
        raise ValueError(
            "Some pair records do not contain stable_key or pair_key. "
            f"Missing key count: {len(missing_record_keys)}"
        )

    key_to_record: dict[str, PairRecord] = {}

    for record in records:
        stable_key = str(record.stable_key)

        if stable_key in key_to_record:
            raise ValueError(
                f"Duplicate stable key found in pair JSON: {stable_key}"
            )

        key_to_record[stable_key] = record

    reference_keys = [
        str(value)
        for value in reference_stable_keys.tolist()
    ]

    missing_reference_keys = [
        stable_key
        for stable_key in reference_keys
        if stable_key not in key_to_record
    ]

    if missing_reference_keys:
        raise ValueError(
            "Reference feature keys were not found in pair JSON. "
            f"Missing count: {len(missing_reference_keys)}, "
            f"examples: {missing_reference_keys[:10]}"
        )

    aligned_records = [
        key_to_record[stable_key]
        for stable_key in reference_keys
    ]

    aligned_labels = np.asarray(
        [record.label for record in aligned_records],
        dtype=np.int64,
    )

    reference_labels_int = reference_labels.astype(np.int64)

    if not np.array_equal(
        aligned_labels,
        reference_labels_int,
    ):
        mismatch_indices = np.flatnonzero(
            aligned_labels != reference_labels_int
        )

        raise ValueError(
            "Labels do not match after stable-key alignment. "
            f"Mismatch count: {len(mismatch_indices)}, "
            f"first indices: {mismatch_indices[:10].tolist()}"
        )

    skipped_count = len(records) - len(aligned_records)

    print(
        "Pair alignment: "
        f"source={len(records)} "
        f"reference={len(aligned_records)} "
        f"excluded={skipped_count}"
    )

    return aligned_records

def process_split(
    split_name: str,
    pair_path: Path,
    reference_path: Path,
    output_path: Path,
    body_descriptors: dict[str, np.ndarray],
    feature_names: list[str],
) -> None:
    records = load_pair_records(pair_path)

    reference = np.load(
        reference_path,
        allow_pickle=True,
    )

    reference_labels = reference["labels"]
    reference_stable_keys = reference["stable_keys"]
    reference_assembly_keys = reference["assembly_keys"]

    records = align_records_to_reference(
        records,
        reference_stable_keys,
        reference_labels,
    )

    pair_features = np.stack(
        [
            build_pair_feature(
                body_descriptors[record.body_a],
                body_descriptors[record.body_b],
            )
            for record in tqdm(
                records,
                desc=f"Building {split_name} pair features",
            )
        ],
        axis=0,
    ).astype(np.float32)

    if not np.isfinite(pair_features).all():
        raise ValueError(
            f"Non-finite features detected in split: {split_name}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,
        features=pair_features,
        labels=reference_labels.astype(np.int64),
        stable_keys=reference_stable_keys,
        assembly_keys=reference_assembly_keys,
        feature_names=np.asarray(
            feature_names,
            dtype=str,
        ),
    )

    print(
        f"{split_name}: "
        f"rows={pair_features.shape[0]} "
        f"dim={pair_features.shape[1]}"
    )
    print(f"Saved: {output_path}")


def main() -> None:
    args = parse_args()

    split_paths = {
        "train": args.train_pairs,
        "validation": args.val_pairs,
        "test": args.test_pairs,
    }

    reference_paths = {
        split_name: (
            args.reference_feature_dir
            / f"{split_name}_interface_features.npz"
        )
        for split_name in split_paths
    }

    output_paths = {
        split_name: (
            args.output_dir
            / f"{split_name}_interface_features.npz"
        )
        for split_name in split_paths
    }

    all_records: dict[str, list[PairRecord]] = {
        split_name: load_pair_records(path)
        for split_name, path in split_paths.items()
    }

    used_body_ids = sorted(
        {
            body_id
            for records in all_records.values()
            for record in records
            for body_id in (record.body_a, record.body_b)
        }
    )

    graph_index = build_graph_index(
        args.manifest_csv,
    )

    missing_body_ids = [
        body_id
        for body_id in used_body_ids
        if body_id not in graph_index
    ]

    if missing_body_ids:
        raise KeyError(
            f"Missing body IDs in manifest: {missing_body_ids[:20]}"
        )

    surface_ids, curve_ids = collect_type_vocabularies(
        used_body_ids,
        graph_index,
    )

    print("=" * 90)
    print("INTRINSIC AUXILIARY FEATURE SCHEMA")
    print("=" * 90)
    print(f"Used body count  : {len(used_body_ids)}")
    print(f"Surface type IDs : {surface_ids}")
    print(f"Curve type IDs   : {curve_ids}")

    body_descriptors = build_body_descriptors(
        used_body_ids,
        graph_index,
        surface_ids,
        curve_ids,
    )

    feature_names = build_feature_names(
        surface_ids,
        curve_ids,
    )

    for split_name in (
        "train",
        "validation",
        "test",
    ):
        process_split(
            split_name=split_name,
            pair_path=split_paths[split_name],
            reference_path=reference_paths[split_name],
            output_path=output_paths[split_name],
            body_descriptors=body_descriptors,
            feature_names=feature_names,
        )

    summary = {
        "description": (
            "Intrinsic geometric and topological auxiliary features "
            "without pair position, distance, direction, overlap, "
            "candidate ranking, or assembly placement information."
        ),
        "surface_type_ids": surface_ids,
        "curve_type_ids": curve_ids,
        "feature_dim": len(feature_names),
        "feature_names": feature_names,
        "used_body_count": len(used_body_ids),
    }

    summary_path = (
        args.output_dir
        / "intrinsic_aux_feature_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("=" * 90)
    print("INTRINSIC AUXILIARY FEATURE GENERATION DONE")
    print(f"Feature dimension : {len(feature_names)}")
    print(f"Output directory  : {args.output_dir}")
    print(f"Summary           : {summary_path}")


if __name__ == "__main__":
    main()