"""Single-component ablation encoders for controlled MARL comparisons.

Each encoder genuinely isolates one representation module:
- MetaOnlyEncoder:        raw (20) -> MetaAdapter (20)
- GNNOnlyEncoder:         raw (20) + SwarmGNN(raw) (64) -> 84
- TransformerOnlyEncoder: raw (20) + MissionTransformer(raw) (64) -> 84
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ml.gnn.swarm_gnn import SwarmGNN
from ml.meta.meta_adapter import MetaAdapter
from ml.transformer.mission_transformer import MissionTransformer
from utils.config import (
    GNN_HIDDEN_DIM,
    GNN_NUM_LAYERS,
    GNN_OUT_DIM,
    GNN_TOP_K,
    META_ADAPTER_HIDDEN_DIM,
    NUM_DRONES,
    STATE_DIM,
    TRANSFORMER_DROPOUT,
    TRANSFORMER_FF_DIM,
    TRANSFORMER_MODEL_DIM,
    TRANSFORMER_NUM_HEADS,
    TRANSFORMER_NUM_LAYERS,
    TRANSFORMER_OUT_DIM,
)


def _resolve_mask(states: torch.Tensor, alive_mask: Optional[torch.Tensor]) -> torch.Tensor:
    if alive_mask is None:
        return states[..., 5] > 0.5
    return alive_mask.to(device=states.device, dtype=torch.bool)


class MetaOnlyEncoder(nn.Module):
    """Isolates MetaAdapter (FiLM) without SwarmGNN or MissionTransformer (out_dim=20)."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        hidden_dim: int = META_ADAPTER_HIDDEN_DIM,
        num_drones: int = NUM_DRONES,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.num_drones = int(num_drones)
        self.out_dim = self.state_dim
        self.meta_adapter = MetaAdapter(
            state_dim=self.state_dim,
            hidden_dim=hidden_dim,
            num_drones=self.num_drones,
        )

    def forward(
        self,
        states: torch.Tensor,
        alive_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.meta_adapter(states, alive_mask)


class GNNOnlyEncoder(nn.Module):
    """Isolates SwarmGNN on raw observations, concatenated with raw 20-D features (out_dim=84)."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        hidden_dim: int = GNN_HIDDEN_DIM,
        gnn_out_dim: int = GNN_OUT_DIM,
        k: int = GNN_TOP_K,
        num_layers: int = GNN_NUM_LAYERS,
        num_drones: int = NUM_DRONES,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.num_drones = int(num_drones)
        self.out_dim = self.state_dim + int(gnn_out_dim)
        self.swarm_gnn = SwarmGNN(
            in_dim=self.state_dim,
            hidden_dim=hidden_dim,
            out_dim=gnn_out_dim,
            k=k,
            num_layers=num_layers,
            num_drones=self.num_drones,
        )

    def forward(
        self,
        states: torch.Tensor,
        alive_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mask = _resolve_mask(states, alive_mask)
        mask_f = mask.to(dtype=states.dtype).unsqueeze(-1)
        raw_masked = states * mask_f
        gnn_feat = self.swarm_gnn(states, alive_mask=mask, positions=states[..., 0:2])
        return torch.cat([raw_masked, gnn_feat], dim=-1)


class TransformerOnlyEncoder(nn.Module):
    """Isolates MissionTransformer on raw observations, concatenated with raw 20-D features (out_dim=84)."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        model_dim: int = TRANSFORMER_MODEL_DIM,
        num_heads: int = TRANSFORMER_NUM_HEADS,
        num_layers: int = TRANSFORMER_NUM_LAYERS,
        ff_dim: int = TRANSFORMER_FF_DIM,
        dropout: float = TRANSFORMER_DROPOUT,
        out_dim: int = TRANSFORMER_OUT_DIM,
        num_drones: int = NUM_DRONES,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.num_drones = int(num_drones)
        self.out_dim = self.state_dim + int(out_dim)
        self.mission_transformer = MissionTransformer(
            in_dim=self.state_dim,
            model_dim=model_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ff_dim=ff_dim,
            dropout=dropout,
            out_dim=out_dim,
            num_drones=self.num_drones,
        )

    def forward(
        self,
        states: torch.Tensor,
        alive_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mask = _resolve_mask(states, alive_mask)
        mask_f = mask.to(dtype=states.dtype).unsqueeze(-1)
        raw_masked = states * mask_f
        trans_feat = self.mission_transformer(states, alive_mask=mask)
        return torch.cat([raw_masked, trans_feat], dim=-1)
