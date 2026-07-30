from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool

class GlobalMeanGraphPooling(nn.Module):
    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        graph_batch = torch.zeros(
            node_features.shape[0],
            dtype=torch.long,
            device=node_features.device,
        )
        return global_mean_pool(node_features, graph_batch).squeeze(0)

class GlobalMaxGraphPooling(nn.Module):
    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        return node_features.max(dim=0).values
