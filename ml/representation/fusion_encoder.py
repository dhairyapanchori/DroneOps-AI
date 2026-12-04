"""FusionEncoder: unified 148-D swarm representation interface.

Pipeline:
    raw_states (B, 6, 20) + alive_mask (B, 6)
        -> MetaAdapter (FiLM)          -> adapted     (B, 6, 20)
        -> [parallel] SwarmGNN         -> gnn         (B, 6, 64)
        -> [parallel] MissionTransformer -> transformer (B, 6, 64)
        -> concat [adapted, gnn, transformer] -> fused (B, 6, 148)
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import torch
import torch.nn as nn

from ml.gnn.swarm_gnn import SwarmGNN
from ml.meta.meta_adapter import MetaAdapter
from ml.transformer.mission_transformer import MissionTransformer
from utils.config import (
    FUSION_DIM,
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


class FusionEncoder(nn.Module):
    """Combines MetaAdapter, SwarmGNN, and MissionTransformer into 148-D features."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        num_drones: int = NUM_DRONES,
        meta_hidden_dim: int = META_ADAPTER_HIDDEN_DIM,
        gnn_hidden_dim: int = GNN_HIDDEN_DIM,
        gnn_out_dim: int = GNN_OUT_DIM,
        gnn_k: int = GNN_TOP_K,
        gnn_layers: int = GNN_NUM_LAYERS,
        transformer_dim: int = TRANSFORMER_MODEL_DIM,
        transformer_heads: int = TRANSFORMER_NUM_HEADS,
        transformer_layers: int = TRANSFORMER_NUM_LAYERS,
        transformer_ff_dim: int = TRANSFORMER_FF_DIM,
        transformer_dropout: float = TRANSFORMER_DROPOUT,
        transformer_out_dim: int = TRANSFORMER_OUT_DIM,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.num_drones = int(num_drones)
        self.out_dim = self.state_dim + int(gnn_out_dim) + int(transformer_out_dim)
        if self.state_dim == STATE_DIM and int(gnn_out_dim) == GNN_OUT_DIM and int(transformer_out_dim) == TRANSFORMER_OUT_DIM:
            assert self.out_dim == FUSION_DIM

        self.meta_adapter = MetaAdapter(
            state_dim=self.state_dim,
            hidden_dim=meta_hidden_dim,
            num_drones=self.num_drones,
        )
        self.swarm_gnn = SwarmGNN(
            in_dim=self.state_dim,
            hidden_dim=gnn_hidden_dim,
            out_dim=gnn_out_dim,
            k=gnn_k,
            num_layers=gnn_layers,
            num_drones=self.num_drones,
        )
        self.mission_transformer = MissionTransformer(
            in_dim=self.state_dim,
            model_dim=transformer_dim,
            num_heads=transformer_heads,
            num_layers=transformer_layers,
            ff_dim=transformer_ff_dim,
            dropout=transformer_dropout,
            out_dim=transformer_out_dim,
            num_drones=self.num_drones,
        )

    def _validate_inputs(
        self,
        states: torch.Tensor,
        alive_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        if not isinstance(states, torch.Tensor):
            raise TypeError(f"states must be a torch.Tensor, got {type(states).__name__}")
        if not states.is_floating_point():
            raise TypeError(f"states must be a floating-point tensor, got dtype={states.dtype}")
        if states.ndim not in (2, 3):
            raise ValueError(
                f"Expected states shape (N, D) or (B, N, D), got {tuple(states.shape)}"
            )
        squeeze_batch = states.ndim == 2
        states_3d = states.unsqueeze(0) if squeeze_batch else states

        if states_3d.shape[1] != self.num_drones or states_3d.shape[2] != self.state_dim:
            raise ValueError(
                f"Expected states shape (*, {self.num_drones}, {self.state_dim}), "
                f"got {tuple(states.shape)}"
            )
        if not torch.isfinite(states_3d).all():
            raise ValueError("FusionEncoder received non-finite values in states.")

        if alive_mask is None:
            mask_3d = states_3d[..., 5] > 0.5
        else:
            if not isinstance(alive_mask, torch.Tensor):
                raise TypeError(
                    f"alive_mask must be a torch.Tensor, got {type(alive_mask).__name__}"
                )
            if alive_mask.device != states.device:
                raise ValueError(
                    f"alive_mask device ({alive_mask.device}) must match states device ({states.device})"
                )
            mask_3d = alive_mask.unsqueeze(0) if squeeze_batch and alive_mask.ndim == 1 else alive_mask
            if mask_3d.shape != states_3d.shape[:2]:
                raise ValueError(
                    f"Expected alive_mask shape {tuple(states_3d.shape[:2])}, got {tuple(mask_3d.shape)}"
                )
            mask_3d = mask_3d.to(dtype=torch.bool)

        return states_3d, mask_3d, squeeze_batch

    def forward(
        self,
        states: torch.Tensor,
        alive_mask: Optional[torch.Tensor] = None,
        return_intermediates: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Encode raw swarm states into 148-D per-drone representations.

        Args:
            states: ``(B, 6, 20)`` or ``(6, 20)`` floating-point tensor.
            alive_mask: Optional ``(B, 6)`` or ``(6,)`` mask on the same device.
            return_intermediates: If ``True``, returns a dict with keys
                ``{"adapted", "gnn", "transformer", "fused"}``.

        Returns:
            Fused tensor of shape ``(B, 6, 148)`` or ``(6, 148)``, or dict of
            intermediate and fused tensors if ``return_intermediates=True``.
        """
        states_3d, mask_3d, squeeze_batch = self._validate_inputs(states, alive_mask)

        # 1. Swarm-context FiLM adaptation.
        adapted = self.meta_adapter(states_3d, mask_3d)  # (B, 6, 20)

        # 2. Parallel local graph + global self-attention branches from adapted features.
        #    Raw normalized positions states_3d[..., 0:2] preserve true geometry for k-NN.
        gnn_features = self.swarm_gnn(
            adapted, alive_mask=mask_3d, positions=states_3d[..., 0:2]
        )  # (B, 6, 64)
        transformer_features = self.mission_transformer(adapted, alive_mask=mask_3d)  # (B, 6, 64)

        # 3. Exact concatenation order: [adapted_20, gnn_64, transformer_64].
        fused = torch.cat([adapted, gnn_features, transformer_features], dim=-1)  # (B, 6, 148)

        if not torch.isfinite(fused).all():
            raise RuntimeError("FusionEncoder produced non-finite output values.")

        if squeeze_batch:
            adapted = adapted.squeeze(0)
            gnn_features = gnn_features.squeeze(0)
            transformer_features = transformer_features.squeeze(0)
            fused = fused.squeeze(0)

        if return_intermediates:
            return {
                "adapted": adapted,
                "gnn": gnn_features,
                "transformer": transformer_features,
                "fused": fused,
            }
        return fused

    def parameter_counts(self) -> Dict[str, int]:
        """Return trainable parameter counts per submodule and total."""
        meta_p = sum(p.numel() for p in self.meta_adapter.parameters())
        gnn_p = sum(p.numel() for p in self.swarm_gnn.parameters())
        trans_p = sum(p.numel() for p in self.mission_transformer.parameters())
        total_p = sum(p.numel() for p in self.parameters())
        return {
            "meta_adapter": meta_p,
            "swarm_gnn": gnn_p,
            "mission_transformer": trans_p,
            "total": total_p,
        }
