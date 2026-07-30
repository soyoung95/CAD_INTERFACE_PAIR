from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.pair_dataset import PairDataset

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
