from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


REQUIRED_FEATURES = (
    "face_count_a",
    "face_count_b",
    "edge_count_a",
    "edge_count_b",
    "assembly_candidate_count",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build pose-invariant auxiliary feature files."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("data/interface_features"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/interface_features_pose_invariant_v1"),
    )
    parser.add_argument(
        "--exclude_candidate_count",
        action="store_true",
    )
    return parser.parse_args()


def symmetric_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    minimum = np.minimum(a, b)
    maximum = np.maximum(a, b)
    return minimum / np.maximum(maximum, 1.0)


def process_file(
    input_path: Path,
    output_path: Path,
    include_candidate_count: bool,
) -> None:
    source = np.load(input_path, allow_pickle=True)

    feature_names = source["feature_names"].astype(str).tolist()
    feature_index = {
        feature_name: index
        for index, feature_name in enumerate(feature_names)
    }

    missing = [
        feature_name
        for feature_name in REQUIRED_FEATURES
        if feature_name not in feature_index
    ]
    if missing:
        raise KeyError(
            f"Missing required features in {input_path}: {missing}"
        )

    features = source["features"].astype(np.float32)

    face_count_a = features[:, feature_index["face_count_a"]]
    face_count_b = features[:, feature_index["face_count_b"]]
    edge_count_a = features[:, feature_index["edge_count_a"]]
    edge_count_b = features[:, feature_index["edge_count_b"]]

    output_columns = [
        face_count_a + face_count_b,
        np.abs(face_count_a - face_count_b),
        symmetric_ratio(face_count_a, face_count_b),
        edge_count_a + edge_count_b,
        np.abs(edge_count_a - edge_count_b),
        symmetric_ratio(edge_count_a, edge_count_b),
    ]

    output_feature_names = [
        "face_count_sum",
        "face_count_abs_diff",
        "face_count_ratio_symmetric",
        "edge_count_sum",
        "edge_count_abs_diff",
        "edge_count_ratio_symmetric",
    ]

    if include_candidate_count:
        candidate_count = features[
            :, feature_index["assembly_candidate_count"]
        ]
        output_columns.append(candidate_count)
        output_feature_names.append("assembly_candidate_count")

    output_features = np.stack(output_columns, axis=1).astype(np.float32)

    if not np.isfinite(output_features).all():
        raise ValueError(
            f"Non-finite values detected in {input_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        features=output_features,
        labels=source["labels"],
        stable_keys=source["stable_keys"],
        assembly_keys=source["assembly_keys"],
        feature_names=np.asarray(output_feature_names),
    )

    print(
        f"{input_path.name}: "
        f"{features.shape} -> {output_features.shape}"
    )
    print(f"Saved: {output_path}")


def main() -> None:
    args = parse_args()

    include_candidate_count = not args.exclude_candidate_count

    filenames = (
        "train_interface_features.npz",
        "validation_interface_features.npz",
        "test_interface_features.npz",
    )

    for filename in filenames:
        input_path = args.input_dir / filename
        output_path = args.output_dir / filename

        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        process_file(
            input_path=input_path,
            output_path=output_path,
            include_candidate_count=include_candidate_count,
        )

    feature_dim = 7 if include_candidate_count else 6

    print("=" * 80)
    print("POSE-INVARIANT AUXILIARY FEATURES DONE")
    print(f"Output directory: {args.output_dir}")
    print(f"Feature dimension: {feature_dim}")
    print(
        f"Candidate count included: {include_candidate_count}"
    )


if __name__ == "__main__":
    main()