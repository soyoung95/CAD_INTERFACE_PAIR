from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from datasets.graph_store import GraphStore, build_graph_index
from datasets.pair_dataset import PairDataset, collate_pairs
from evaluation.metrics import (
    compute_candidate_ranking_metrics,
    compute_metrics,
    evaluate,
    save_predictions,
    select_threshold,
)
from models.cad_interface_pair import CADInterfacePairClassifier
from utils.io import save_json
from utils.manifest import ensure_manifest_ready
from utils.paths import load_project_config


def parse_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def read_checkpoint_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    raw_args = checkpoint.get("args", {})
    return raw_args if isinstance(raw_args, dict) else {}


def resolve_checkpoint_path(raw_path: Path, project_root: Path) -> Path:
    if raw_path.is_absolute():
        return raw_path
    return (project_root / raw_path).resolve()


def create_dataset(
    *,
    pair_path: Path,
    interface_feature_path: Path,
    graph_store: GraphStore,
    split_name: str,
    output_dir: Path,
    max_faces: int,
    max_edges: int,
) -> PairDataset:
    return PairDataset(
        pair_json=pair_path,
        graph_store=graph_store,
        max_faces=max_faces,
        max_edges=max_edges,
        split_name=split_name,
        summary_output=output_dir / f"{split_name}_resolution_summary.json",
        interface_feature_path=interface_feature_path,
        swap_probability=0.0,
    )


def main() -> None:
    project_root = Path(__file__).resolve().parent
    default_config = project_root / "args" / "project_paths.json"

    parser = argparse.ArgumentParser(
        description="Evaluate a trained CAD_INTERFACE_PAIR checkpoint."
    )
    parser.add_argument("--project_config", type=Path, default=default_config)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/cad_interface_pair_v1/best_model.pt"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/cad_interface_pair_v1/evaluation"),
    )
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--graph_cache_size", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--threshold_metric", choices=["acc", "f1"], default="acc")
    parser.add_argument("--disable_amp", action="store_true")
    args = parser.parse_args()

    project_config, project_root = load_project_config(args.project_config)
    ensure_manifest_ready(args.project_config, verbose=True)

    checkpoint_path = resolve_checkpoint_path(args.checkpoint, project_root)
    output_dir = resolve_checkpoint_path(args.output_dir, project_root)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_args = read_checkpoint_args(checkpoint)

    train_pairs = Path(project_config["train_pairs"])
    val_pairs = Path(project_config["val_pairs"])
    test_pairs = Path(project_config["test_pairs"])
    graph_manifest = Path(project_config["graph_manifest_csv"])
    feature_dir = Path(project_config["interface_feature_dir"])

    train_features = feature_dir / "train_interface_features.npz"
    val_features = feature_dir / "validation_interface_features.npz"
    test_features = feature_dir / "test_interface_features.npz"

    hidden_dim = int(checkpoint_args.get("hidden_dim", 128))
    num_layers = int(checkpoint_args.get("num_layers", 3))
    gat_heads = int(checkpoint_args.get("gat_heads", 4))
    cross_heads = int(checkpoint_args.get("cross_heads", 4))
    dropout = float(checkpoint_args.get("dropout", 0.1))
    auxiliary_hidden_dim = int(checkpoint_args.get("auxiliary_hidden_dim", 128))
    pooling_type = str(checkpoint_args.get("pooling_type", "mean"))
    max_faces = int(checkpoint_args.get("max_faces", 512))
    max_edges = int(checkpoint_args.get("max_edges", 10000))
    batch_size = args.batch_size or int(checkpoint_args.get("batch_size", 8))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = not args.disable_amp and device.type == "cuda"

    print("=" * 100)
    print("CAD_INTERFACE_PAIR CHECKPOINT EVALUATION")
    print("=" * 100)
    print(f"Checkpoint           : {checkpoint_path}")
    print(f"Output directory     : {output_dir}")
    print(f"Device               : {device}")
    print(f"Batch size           : {batch_size}")
    print(f"Graph pooling        : {pooling_type}")
    print("=" * 100)

    graph_index = build_graph_index(graph_manifest)
    graph_store = GraphStore(graph_index, cache_size=args.graph_cache_size)

    train_dataset = create_dataset(
        pair_path=train_pairs,
        interface_feature_path=train_features,
        graph_store=graph_store,
        split_name="train",
        output_dir=output_dir,
        max_faces=max_faces,
        max_edges=max_edges,
    )
    val_dataset = create_dataset(
        pair_path=val_pairs,
        interface_feature_path=val_features,
        graph_store=graph_store,
        split_name="validation",
        output_dir=output_dir,
        max_faces=max_faces,
        max_edges=max_edges,
    )
    test_dataset = create_dataset(
        pair_path=test_pairs,
        interface_feature_path=test_features,
        graph_store=graph_store,
        split_name="test",
        output_dir=output_dir,
        max_faces=max_faces,
        max_edges=max_edges,
    )

    auxiliary_dim = train_dataset.interface_features.feature_dim
    if val_dataset.interface_features.feature_dim != auxiliary_dim:
        raise ValueError("Validation auxiliary feature dimension mismatch.")
    if test_dataset.interface_features.feature_dim != auxiliary_dim:
        raise ValueError("Test auxiliary feature dimension mismatch.")

    auxiliary_matrix = train_dataset.interface_features.features
    auxiliary_mean = torch.from_numpy(auxiliary_matrix.mean(axis=0))
    auxiliary_std = torch.from_numpy(auxiliary_matrix.std(axis=0))

    model = CADInterfacePairClassifier(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        gat_heads=gat_heads,
        cross_heads=cross_heads,
        dropout=dropout,
        auxiliary_dim=auxiliary_dim,
        auxiliary_hidden_dim=auxiliary_hidden_dim,
        auxiliary_mean=auxiliary_mean,
        auxiliary_std=auxiliary_std,
        use_cross_attention=not parse_bool(
            checkpoint_args.get("ablate_no_cross_attention"), False
        ),
        use_edge_path=not parse_bool(checkpoint_args.get("ablate_no_edge_path"), False),
        use_grid_cnn=not parse_bool(checkpoint_args.get("ablate_no_grid_cnn"), False),
        use_stored_features=not parse_bool(
            checkpoint_args.get("ablate_no_stored_features"), False
        ),
        use_auxiliary_features=not parse_bool(
            checkpoint_args.get("ablate_no_auxiliary"), False
        ),
        pooling_type=pooling_type,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_pairs,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_pairs,
        pin_memory=torch.cuda.is_available(),
    )

    val_loss, val_labels, val_scores, val_indices = evaluate(
        model,
        val_loader,
        device,
        use_amp,
        description="Validation evaluation",
    )
    test_loss, test_labels, test_scores, test_indices = evaluate(
        model,
        test_loader,
        device,
        use_amp,
        description="Test evaluation",
    )

    if args.threshold is None:
        selected_threshold, val_selected = select_threshold(
            val_labels,
            val_scores,
            args.threshold_metric,
        )
    else:
        selected_threshold = float(args.threshold)
        val_selected = compute_metrics(val_labels, val_scores, selected_threshold)

    val_default = compute_metrics(val_labels, val_scores, 0.5)
    test_default = compute_metrics(test_labels, test_scores, 0.5)
    test_selected = compute_metrics(test_labels, test_scores, selected_threshold)
    val_ranking = compute_candidate_ranking_metrics(
        val_dataset, val_labels, val_scores, val_indices
    )
    test_ranking = compute_candidate_ranking_metrics(
        test_dataset, test_labels, test_scores, test_indices
    )

    save_predictions(
        output_dir / "validation_predictions.csv",
        val_dataset,
        val_labels,
        val_scores,
        val_indices,
        selected_threshold,
    )
    save_predictions(
        output_dir / "test_predictions.csv",
        test_dataset,
        test_labels,
        test_scores,
        test_indices,
        selected_threshold,
    )

    result = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "selected_threshold": selected_threshold,
        "threshold_selection_metric": args.threshold_metric,
        "validation_loss": val_loss,
        "validation_metrics_threshold_05": val_default,
        "validation_metrics_selected_threshold": val_selected,
        "validation_candidate_ranking_metrics": val_ranking,
        "test_loss": test_loss,
        "test_metrics_threshold_05": test_default,
        "test_metrics_selected_threshold": test_selected,
        "test_candidate_ranking_metrics": test_ranking,
    }
    save_json(output_dir / "evaluation_metrics.json", result)

    print("-" * 100)
    print(f"Selected threshold      : {selected_threshold:.4f}")
    print(f"Validation acc @0.5     : {float(val_default['acc']):.4f}")
    print(f"Validation acc selected : {float(val_selected['acc']):.4f}")
    print(f"Validation AUC          : {float(val_selected['auc']):.4f}")
    print(f"Test acc @0.5           : {float(test_default['acc']):.4f}")
    print(f"Test acc selected       : {float(test_selected['acc']):.4f}")
    print(f"Test F1 selected        : {float(test_selected['f1']):.4f}")
    print(f"Test AUC                : {float(test_selected['auc']):.4f}")
    print(f"Test assembly hit@1     : {float(test_ranking['assembly_hit_at_1']):.4f}")
    print(f"Test assembly hit@5     : {float(test_ranking['assembly_hit_at_5']):.4f}")
    print(f"Test positive recall@5  : {float(test_ranking['positive_pair_recall_at_5']):.4f}")
    print(f"Test MRR                : {float(test_ranking['mrr']):.4f}")
    print(f"Evaluation output       : {output_dir}")
    print("EVALUATION STATUS       : OK")
    print("=" * 100)


if __name__ == "__main__":
    main()
