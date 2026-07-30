from __future__ import annotations

import torch
import torch.nn as nn

class FaceGridCNN(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(7, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(16, hidden_dim),
            nn.SiLU(),
            nn.Dropout2d(dropout),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, face_uv_grid: torch.Tensor) -> torch.Tensor:
        x = face_uv_grid.permute(0, 3, 1, 2).contiguous()
        return self.network(x).flatten(1)

class EdgeGridCNN(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.network = nn.Sequential(
            nn.Conv1d(6, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv1d(64, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(16, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, edge_u_grid: torch.Tensor) -> torch.Tensor:
        if edge_u_grid.shape[0] == 0:
            return edge_u_grid.new_empty((0, self.hidden_dim))
        x = edge_u_grid.permute(0, 2, 1).contiguous()
        return self.network(x).flatten(1)
