from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import GATv2Conv

from models.grid_cnn import FaceGridCNN, EdgeGridCNN

class PureUVNetGATv2Encoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        gat_heads: int,
        dropout: float,
        face_feature_dim: int = 49,
        edge_feature_dim: int = 41,
        use_grid_cnn: bool = True,
        use_edge_path: bool = True,
        use_stored_features: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim % gat_heads != 0:
            raise ValueError("hidden_dim must be divisible by gat_heads.")
        if hidden_dim % 16 != 0:
            raise ValueError("hidden_dim must be divisible by 16 for GroupNorm.")

        self.use_grid_cnn = use_grid_cnn
        self.use_edge_path = use_edge_path
        self.use_stored_features = use_stored_features
        self.face_feature_dim = face_feature_dim
        self.edge_feature_dim = edge_feature_dim

        self.face_cnn = FaceGridCNN(hidden_dim, dropout)
        self.edge_cnn = EdgeGridCNN(hidden_dim, dropout)
        self.face_fallback = nn.Linear(7, hidden_dim)
        self.edge_fallback = nn.Linear(6, hidden_dim)

        self.face_feature_encoder = nn.Sequential(
            nn.LayerNorm(face_feature_dim),
            nn.Linear(face_feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.edge_feature_encoder = nn.Sequential(
            nn.LayerNorm(edge_feature_dim),
            nn.Linear(edge_feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.face_feature_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.edge_feature_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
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
        if data.x.ndim != 2 or data.x.shape[1] != self.face_feature_dim:
            raise ValueError(f"Invalid batched face features: {tuple(data.x.shape)}")
        if data.edge_attr.ndim != 2 or data.edge_attr.shape[1] != self.edge_feature_dim:
            raise ValueError(f"Invalid batched edge features: {tuple(data.edge_attr.shape)}")

        if self.use_grid_cnn:
            face_grid_h = self.face_cnn(data.face_uv_grid)
            edge_grid_h = self.edge_cnn(data.edge_u_grid)
        else:
            face_grid_h = self.face_fallback(data.face_uv_grid.mean(dim=(1, 2)))
            if data.edge_u_grid.shape[0] == 0:
                edge_grid_h = data.edge_u_grid.new_empty((0, face_grid_h.shape[-1]))
            else:
                edge_grid_h = self.edge_fallback(data.edge_u_grid.mean(dim=1))

        face_other_h = self.face_feature_encoder(data.x)
        if data.edge_attr.shape[0] == 0:
            edge_other_h = data.edge_attr.new_empty((0, face_grid_h.shape[-1]))
        else:
            edge_other_h = self.edge_feature_encoder(data.edge_attr)

        if not self.use_stored_features:
            face_other_h = torch.zeros_like(face_other_h)
            edge_other_h = torch.zeros_like(edge_other_h)

        node_h = self.face_feature_fusion(
            torch.cat([face_grid_h, face_other_h], dim=-1)
        )
        if edge_grid_h.shape[0] == 0:
            edge_h = edge_grid_h
        else:
            edge_h = self.edge_feature_fusion(
                torch.cat([edge_grid_h, edge_other_h], dim=-1)
            )

        if not self.use_edge_path:
            edge_h = torch.zeros_like(edge_h)

        for gat, norm in zip(self.gat_layers, self.norm_layers):
            updated = gat(node_h, data.edge_index, edge_attr=edge_h)
            node_h = norm(node_h + self.dropout(F.silu(updated)))

        return node_h
