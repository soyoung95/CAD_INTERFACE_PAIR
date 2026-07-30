from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from datasets.pair_dataset import PairDataset, collate_pairs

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
