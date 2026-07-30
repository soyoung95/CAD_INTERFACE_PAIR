from __future__ import annotations

import shutil
from pathlib import Path


TARGET = Path(
    "gnn/train_uvnet_paper_pair_classifier_intrinsic_aux48.py"
)
BACKUP = Path(
    "gnn/train_uvnet_paper_pair_classifier_intrinsic_aux48_before_patch.py"
)


def replace_once(
    source: str,
    old: str,
    new: str,
    description: str,
) -> str:
    count = source.count(old)

    if count != 1:
        raise RuntimeError(
            f"{description}: expected one match, found {count}"
        )

    return source.replace(old, new, 1)


def main() -> None:
    if not TARGET.exists():
        raise FileNotFoundError(TARGET)

    source = TARGET.read_text(encoding="utf-8")

    if "class AuxiliaryFeatureStore" in source:
        raise RuntimeError(
            "The target file appears to be already patched."
        )

    shutil.copy2(TARGET, BACKUP)

    auxiliary_store_code = '''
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


'''

    source = replace_once(
        source,
        "class PairGraphDataset",
        auxiliary_store_code + "\nclass PairGraphDataset",
        "Insert auxiliary feature store",
    )

    old_dataset_start = '''        max_pairs: Optional[int] = None,
        cache_graphs: bool = False,
    ) -> None:
        records = load_json_records(pair_json)

        if max_pairs is not None:
            records = records[:max_pairs]

        self.records = records
'''

    new_dataset_start = '''        max_pairs: Optional[int] = None,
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

        if max_pairs is not None:
            records = records[:max_pairs]

        print(
            f"Auxiliary alignment {pair_json.name}: "
            f"source={len(source_records)} "
            f"resolved={len(records)} "
            f"excluded={excluded_missing_auxiliary}"
        )

        self.records = records
'''

    source = replace_once(
        source,
        old_dataset_start,
        new_dataset_start,
        "Modify dataset initialization",
    )

    source = replace_once(
        source,
        '''        self.labels = []
        self.metadata = []
''',
        '''        self.labels = []
        self.auxiliary_features = []
        self.metadata = []
''',
        "Add auxiliary feature list",
    )

    source = replace_once(
        source,
        '''            label = int(record["label"])

            graph_a = resolve_graph_path(body_one, graph_index)
''',
        '''            label = int(record["label"])
            stable_key = build_stable_pair_key(record)
            auxiliary_feature = self.auxiliary_store.get(
                stable_key=stable_key,
                expected_label=label,
            )

            graph_a = resolve_graph_path(body_one, graph_index)
''',
        "Load pair auxiliary feature",
    )

    source = replace_once(
        source,
        '''            self.labels.append(label)
            self.metadata.append({
''',
        '''            self.labels.append(label)
            self.auxiliary_features.append(auxiliary_feature)
            self.metadata.append({
                "stable_key": stable_key,
''',
        "Store pair auxiliary feature",
    )

    source = replace_once(
        source,
        '''        y = torch.tensor(float(self.labels[idx]), dtype=torch.float32)
        return graph_a, graph_b, y, self.metadata[idx]


def pair_collate(batch):
    graphs_a, graphs_b, labels, metadata = zip(*batch)
    batch_a = Batch.from_data_list(list(graphs_a))
    batch_b = Batch.from_data_list(list(graphs_b))
    y = torch.stack(list(labels), dim=0)
    return batch_a, batch_b, y, list(metadata)
''',
        '''        auxiliary = torch.from_numpy(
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
''',
        "Modify dataset item and collate",
    )

    source = replace_once(
        source,
        '''        dropout: float,
        max_cross_nodes: int,
    ) -> None:
''',
        '''        dropout: float,
        max_cross_nodes: int,
        auxiliary_feature_dim: int,
        auxiliary_hidden_dim: int,
        auxiliary_mean: torch.Tensor,
        auxiliary_std: torch.Tensor,
        use_auxiliary_features: bool = True,
    ) -> None:
''',
        "Add classifier auxiliary arguments",
    )

    source = replace_once(
        source,
        '''        self.max_cross_nodes = max_cross_nodes

        pair_dim = hidden_dim * 4
        self.classifier = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
''',
        '''        self.max_cross_nodes = max_cross_nodes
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

        pair_dim = hidden_dim * 4
        classifier_input_dim = pair_dim

        if self.use_auxiliary_features:
            classifier_input_dim += auxiliary_hidden_dim

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, hidden_dim),
''',
        "Add auxiliary MLP and fusion dimension",
    )

    source = replace_once(
        source,
        '''    def forward(self, data_a: Batch, data_b: Batch) -> torch.Tensor:
''',
        '''    def forward(
        self,
        data_a: Batch,
        data_b: Batch,
        auxiliary_features: torch.Tensor,
    ) -> torch.Tensor:
''',
        "Modify model forward signature",
    )

    source = replace_once(
        source,
        '''        pair = torch.cat([z_a, z_b, torch.abs(z_a - z_b), z_a * z_b], dim=-1)
        logits = self.classifier(pair).squeeze(-1)
        return logits
''',
        '''        pair = torch.cat(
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
''',
        "Add auxiliary feature fusion",
    )

    source = replace_once(
        source,
        '''def move_batch_to_device(batch_a: Batch, batch_b: Batch, y: torch.Tensor, device: torch.device):
    return batch_a.to(device), batch_b.to(device), y.to(device)
''',
        '''def move_batch_to_device(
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
''',
        "Modify device transfer",
    )

    source = replace_once(
        source,
        '''        for batch_a, batch_b, y, metadata in tqdm(loader, desc=desc, unit="batch", ncols=100):
            batch_a, batch_b, y = move_batch_to_device(batch_a, batch_b, y, device)
            logits = model(batch_a, batch_b)
''',
        '''        for batch_a, batch_b, auxiliary, y, metadata in tqdm(
            loader,
            desc=desc,
            unit="batch",
            ncols=100,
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
''',
        "Modify evaluation loop",
    )

    source = replace_once(
        source,
        '''    for batch_a, batch_b, y, _ in tqdm(loader, desc="Training", unit="batch", ncols=100):
        batch_a, batch_b, y = move_batch_to_device(batch_a, batch_b, y, device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_a, batch_b)
''',
        '''    for batch_a, batch_b, auxiliary, y, _ in tqdm(
        loader,
        desc="Training",
        unit="batch",
        ncols=100,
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
''',
        "Modify training loop",
    )

    source = replace_once(
        source,
        '''    parser.add_argument("--output_dir", required=True)

    parser.add_argument("--epochs", type=int, default=30)
''',
        '''    parser.add_argument("--output_dir", required=True)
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
''',
        "Add command-line auxiliary arguments",
    )

    source = replace_once(
        source,
        '''    print(f"Graph manifest      : {args.graph_manifest_csv}")
    print(f"Max cross nodes     : {args.max_cross_nodes}")
''',
        '''    print(f"Graph manifest      : {args.graph_manifest_csv}")
    print(f"Train auxiliary     : {args.train_aux_features}")
    print(f"Validation auxiliary: {args.val_aux_features}")
    print(f"Test auxiliary      : {args.test_aux_features}")
    print(f"Auxiliary enabled   : {not args.disable_auxiliary}")
    print(f"Max cross nodes     : {args.max_cross_nodes}")
''',
        "Print auxiliary configuration",
    )

    source = replace_once(
        source,
        '''    train_ds = PairGraphDataset(Path(args.train_pairs), graph_index, max_pairs=args.max_train_pairs, cache_graphs=args.cache_graphs)
    val_ds = PairGraphDataset(Path(args.val_pairs), graph_index, max_pairs=args.max_val_pairs, cache_graphs=args.cache_graphs)
    test_ds = PairGraphDataset(Path(args.test_pairs), graph_index, max_pairs=args.max_test_pairs, cache_graphs=args.cache_graphs)
''',
        '''    train_ds = PairGraphDataset(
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
''',
        "Load auxiliary datasets and statistics",
    )

    source = replace_once(
        source,
        '''        dropout=args.dropout,
        max_cross_nodes=args.max_cross_nodes,
    ).to(device)
''',
        '''        dropout=args.dropout,
        max_cross_nodes=args.max_cross_nodes,
        auxiliary_feature_dim=auxiliary_feature_dim,
        auxiliary_hidden_dim=args.auxiliary_hidden_dim,
        auxiliary_mean=auxiliary_mean,
        auxiliary_std=auxiliary_std,
        use_auxiliary_features=not args.disable_auxiliary,
    ).to(device)
''',
        "Pass auxiliary configuration to model",
    )

    source = replace_once(
        source,
        '''        "pos_weight": float(pos_weight.detach().cpu()),
    })
''',
        '''        "pos_weight": float(pos_weight.detach().cpu()),
        "auxiliary_feature_dim": auxiliary_feature_dim,
        "auxiliary_feature_names": (
            train_ds.auxiliary_store.feature_names
        ),
        "use_auxiliary_features": (
            not args.disable_auxiliary
        ),
    })
''',
        "Save auxiliary configuration",
    )

    TARGET.write_text(source, encoding="utf-8")

    print("=" * 80)
    print("PROFESSOR BASELINE AUXILIARY FUSION PATCH DONE")
    print(f"Target : {TARGET}")
    print(f"Backup : {BACKUP}")
    print("=" * 80)


if __name__ == "__main__":
    main()