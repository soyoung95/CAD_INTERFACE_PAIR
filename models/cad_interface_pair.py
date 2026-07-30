from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch_geometric.data import Batch

from models.encoder import PureUVNetGATv2Encoder
from models.pooling import GlobalMeanGraphPooling, GlobalMaxGraphPooling


class CADInterfacePairClassifier(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        gat_heads: int,
        cross_heads: int,
        dropout: float,
        auxiliary_dim: int = 0,
        auxiliary_hidden_dim: int = 128,
        auxiliary_mean: torch.Tensor | None = None,
        auxiliary_std: torch.Tensor | None = None,
        use_cross_attention: bool = True,
        use_edge_path: bool = True,
        use_grid_cnn: bool = True,
        use_stored_features: bool = True,
        use_auxiliary_features: bool = False,
        pooling_type: str = "mean",
    ) -> None:
        super().__init__()
        del auxiliary_dim, auxiliary_hidden_dim, auxiliary_mean, auxiliary_std
        del use_auxiliary_features

        if hidden_dim % cross_heads != 0:
            raise ValueError("hidden_dim must be divisible by cross_heads.")

        self.use_cross_attention = use_cross_attention
        self.encoder = PureUVNetGATv2Encoder(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            gat_heads=gat_heads,
            dropout=dropout,
            use_grid_cnn=use_grid_cnn,
            use_edge_path=use_edge_path,
            use_stored_features=use_stored_features,
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=cross_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm_a = nn.LayerNorm(hidden_dim)
        self.cross_norm_b = nn.LayerNorm(hidden_dim)

        if pooling_type == "mean":
            self.graph_pool = GlobalMeanGraphPooling()
        elif pooling_type == "max":
            self.graph_pool = GlobalMaxGraphPooling()
        else:
            raise ValueError(f"Unsupported pooling_type: {pooling_type}")

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        batch_a: Batch,
        batch_b: Batch,
        auxiliary_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del auxiliary_features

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

            if self.use_cross_attention:
                cross_a, _ = self.cross_attention(
                    seq_a, seq_b, seq_b, need_weights=False
                )
                cross_b, _ = self.cross_attention(
                    seq_b, seq_a, seq_a, need_weights=False
                )
                seq_a = self.cross_norm_a(seq_a + cross_a)
                seq_b = self.cross_norm_b(seq_b + cross_b)

            z_a = self.graph_pool(seq_a.squeeze(0))
            z_b = self.graph_pool(seq_b.squeeze(0))

            pair_h = torch.cat(
                [z_a, z_b, torch.abs(z_a - z_b), z_a * z_b],
                dim=-1,
            )
            logits.append(self.classifier(pair_h).squeeze(-1))

        return torch.stack(logits)


def load_compatible_baseline_weights(
    model: nn.Module,
    checkpoint_path: Path,
) -> dict[str, int]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    source_state = checkpoint.get("model_state_dict", checkpoint)
    target_state = model.state_dict()
    compatible = {
        key: value
        for key, value in source_state.items()
        if key in target_state and target_state[key].shape == value.shape
    }
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    return {
        "loaded_parameter_tensors": len(compatible),
        "missing_parameter_tensors": len(missing),
        "unexpected_parameter_tensors": len(unexpected),
    }
