"""Permutation-equivariant Transformer encoder for global swarm context."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from utils.config import (
    NUM_DRONES,
    STATE_DIM,
    TRANSFORMER_DROPOUT,
    TRANSFORMER_FF_DIM,
    TRANSFORMER_MODEL_DIM,
    TRANSFORMER_NUM_HEADS,
    TRANSFORMER_NUM_LAYERS,
    TRANSFORMER_OUT_DIM,
)


class MissionTransformer(nn.Module):
    """Global self-attention encoder over swarm drone tokens.

    Each drone is treated as one token without index-tied positional encodings,
    preserving permutation equivariance across homogeneous drones. Dead drones
    are masked out via ``src_key_padding_mask`` and zeroed at the output.
    All-dead batches are guarded against softmax NaNs.
    """

    def __init__(
        self,
        in_dim: int = STATE_DIM,
        model_dim: int = TRANSFORMER_MODEL_DIM,
        num_heads: int = TRANSFORMER_NUM_HEADS,
        num_layers: int = TRANSFORMER_NUM_LAYERS,
        ff_dim: int = TRANSFORMER_FF_DIM,
        dropout: float = TRANSFORMER_DROPOUT,
        out_dim: int = TRANSFORMER_OUT_DIM,
        num_drones: int = NUM_DRONES,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.model_dim = int(model_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.ff_dim = int(ff_dim)
        self.dropout = float(dropout)
        self.out_dim = int(out_dim)
        self.num_drones = int(num_drones)

        self.input_proj = nn.Linear(self.in_dim, self.model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.model_dim,
            nhead=self.num_heads,
            dim_feedforward=self.ff_dim,
            dropout=self.dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers,
            enable_nested_tensor=False,
        )
        self.out_proj = nn.Linear(self.model_dim, self.out_dim)

    def _resolve_inputs(
        self,
        features: torch.Tensor,
        alive_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        if features.ndim not in (2, 3):
            raise ValueError(
                f"Expected features to have 2 or 3 dims (N, D) or (B, N, D), got {tuple(features.shape)}"
            )
        squeeze_batch = features.ndim == 2
        if squeeze_batch:
            features = features.unsqueeze(0)

        if features.shape[1] != self.num_drones or features.shape[2] != self.in_dim:
            raise ValueError(
                f"Expected features shape (*, {self.num_drones}, {self.in_dim}), "
                f"got {tuple(features.shape)}"
            )
        if not torch.isfinite(features).all():
            raise ValueError("MissionTransformer received non-finite values in features.")

        if alive_mask is None:
            mask = features[..., 5] > 0.5
        else:
            mask = alive_mask.unsqueeze(0) if squeeze_batch and alive_mask.ndim == 1 else alive_mask
            if mask.shape != features.shape[:2]:
                raise ValueError(
                    f"Expected alive_mask shape {tuple(features.shape[:2])}, got {tuple(mask.shape)}"
                )
            mask = mask.to(device=features.device, dtype=torch.bool)

        return features, mask, squeeze_batch

    def forward(
        self,
        features: torch.Tensor,
        alive_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode global swarm tokens into ``(B, 6, 64)`` or ``(6, 64)``."""
        feat_3d, mask_bool, squeeze_batch = self._resolve_inputs(features, alive_mask)
        mask_f = mask_bool.to(dtype=feat_3d.dtype).unsqueeze(-1)  # (B, N, 1)

        tokens = self.input_proj(feat_3d * mask_f) * mask_f

        # PyTorch TransformerEncoder uses True for ignored/padded positions.
        pad_mask = ~mask_bool  # (B, N)
        # Guard all-dead rows against all-(-inf) softmax NaNs by unmasking token 0
        # temporarily; the final multiply by mask_f forces all dead outputs to 0.
        all_dead = ~mask_bool.any(dim=1)  # (B,)
        if all_dead.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_dead, 0] = False

        encoded = self.encoder(tokens, src_key_padding_mask=pad_mask)
        out = self.out_proj(encoded) * mask_f

        return out.squeeze(0) if squeeze_batch else out
