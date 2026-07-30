from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.graph_store import GraphStore, build_graph_index
from datasets.pair_dataset import PairDataset, collate_pairs
from evaluation.metrics import (
    compute_candidate_ranking_metrics, compute_metrics, evaluate,
    save_predictions, select_threshold,
)
from models.cad_interface_pair import (
    CADInterfacePairClassifier, load_compatible_baseline_weights,
)
from training.loaders import append_history, make_train_loader
from utils.io import save_json
from utils.paths import load_project_config
from utils.seed import set_seed
from utils.manifest import ensure_manifest_ready

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "UV-Net raw-grid CNN + stored face/edge feature fusion + shared "
            "Siamese GATv2 + Cross-Attention + explicit graph pooling training."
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
    parser.add_argument("--ablate_no_stored_features", action="store_true")
    parser.add_argument("--ablate_no_auxiliary", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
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
    print("UV-NET GRID CNN + STORED FEATURE FUSION + SIAMESE GATV2 + CROSS-ATTENTION")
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
    print(f"Pair normalization  : shared bbox")
    print(f"Uses data.x         : {not args.ablate_no_stored_features} (49 dimensions)")
    print(f"Uses data.edge_attr : {not args.ablate_no_stored_features} (41 dimensions)")
    print(f"Face fusion         : FaceGridCNN output + data.x before GATv2")
    print(f"Edge fusion         : EdgeGridCNN output + data.edge_attr before GATv2")
    print(f"Balanced sampling   : {args.balanced_sampling}")
    print(f"AMP                 : {use_amp and device.type == 'cuda'}")
    print(f"Grid CNN enabled    : {not args.ablate_no_grid_cnn}")
    print(f"Edge path enabled   : {not args.ablate_no_edge_path}")
    print(f"Cross-attention     : {not args.ablate_no_cross_attention}")
    print(f"Graph pooling       : {args.pooling_type}")
    print(f"Auxiliary branch    : {not args.ablate_no_auxiliary}")
    print("=" * 100)

    if args.project_config is not None:
        ensure_manifest_ready(args.project_config, verbose=True)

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
        use_stored_features=not args.ablate_no_stored_features,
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

    if args.dry_run:
        model.eval()
        batch_a, batch_b, auxiliary_features, labels, _ = next(iter(train_loader))
        batch_a = batch_a.to(device)
        batch_b = batch_b.to(device)
        auxiliary_features = auxiliary_features.to(device)
        labels = labels.to(device)
        with torch.no_grad():
            logits = model(batch_a, batch_b, auxiliary_features)
        print("-" * 100)
        print("MODEL INPUT FUSION DRY RUN")
        print(f"Batch A face grid    : {tuple(batch_a.face_uv_grid.shape)}")
        print(f"Batch A stored face  : {tuple(batch_a.x.shape)}")
        print(f"Batch A edge grid    : {tuple(batch_a.edge_u_grid.shape)}")
        print(f"Batch A stored edge  : {tuple(batch_a.edge_attr.shape)}")
        print(f"Auxiliary features   : {tuple(auxiliary_features.shape)}")
        print(f"Logits               : {tuple(logits.shape)}")
        print(f"Finite logits        : {bool(torch.isfinite(logits).all().item())}")
        print(f"Label shape          : {tuple(labels.shape)}")
        print("DRY RUN STATUS       : OK")
        print("=" * 100)
        return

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

