"""Swarm-context-conditioned FiLM feature adapter (`MetaAdapter`).

Note: This module is a swarm-context-conditioned Feature-wise Linear
Modulation (FiLM) adapter, NOT MAML or few-shot meta-learning.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from utils.config import META_ADAPTER_HIDDEN_DIM, NUM_DRONES, STATE_DIM


class MetaAdapter(nn.Module):
    """Adapt per-drone observations using masked swarm-level context via FiLM.

    Given per-drone states of shape ``(B, N, D)`` (or ``(N, D)``) and an alive
    mask of shape ``(B, N)`` (or ``(N,)``), computes the masked mean over alive
    drones, maps that context through a ``D -> H -> H`` MLP, and predicts
    feature-wise scale ``sigmoid(.) + 0.5`` in ``(0.5, 1.5)`` and shift.
    Dead drones never contribute to the context and are forced to zero output.
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        hidden_dim: int = META_ADAPTER_HIDDEN_DIM,
        num_drones: int = NUM_DRONES,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_drones = int(num_drones)

        self.context_mlp = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )
        self.scale_head = nn.Linear(self.hidden_dim, self.state_dim)
        self.shift_head = nn.Linear(self.hidden_dim, self.state_dim)

    def _resolve_inputs(
        self,
        states: torch.Tensor,
        alive_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        if states.ndim not in (2, 3):
            raise ValueError(
                f"Expected states to have 2 or 3 dims (N, D) or (B, N, D), got {tuple(states.shape)}"
            )
        squeeze_batch = states.ndim == 2
        if squeeze_batch:
            states = states.unsqueeze(0)

        if states.shape[1] != self.num_drones or states.shape[2] != self.state_dim:
            raise ValueError(
                f"Expected states shape (*, {self.num_drones}, {self.state_dim}), "
                f"got {tuple(states.shape)}"
            )
        if not torch.isfinite(states).all():
            raise ValueError("MetaAdapter received non-finite values in states.")

        if alive_mask is None:
            mask = states[..., 5] > 0.5
        else:
            mask = alive_mask.unsqueeze(0) if squeeze_batch and alive_mask.ndim == 1 else alive_mask
            if mask.shape != states.shape[:2]:
                raise ValueError(
                    f"Expected alive_mask shape {tuple(states.shape[:2])}, got {tuple(mask.shape)}"
                )
            mask = mask.to(device=states.device, dtype=torch.bool)

        return states, mask, squeeze_batch

    def forward(
        self,
        states: torch.Tensor,
        alive_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply masked FiLM modulation to drone observations.

        Args:
            states: Tensor of shape ``(B, 6, 20)`` or ``(6, 20)``.
            alive_mask: Optional boolean/numeric mask of shape ``(B, 6)`` or ``(6,)``.

        Returns:
            Adapted tensor of the same shape as ``states``.
        """
        states_3d, mask_bool, squeeze_batch = self._resolve_inputs(states, alive_mask)
        mask_f = mask_bool.to(dtype=states_3d.dtype).unsqueeze(-1)  # (B, N, 1)

        # Dead drones are zeroed before aggregation so they cannot affect context.
        masked_states = states_3d * mask_f
        alive_count = mask_f.sum(dim=1).clamp(min=1.0)  # (B, 1)
        context = masked_states.sum(dim=1) / alive_count  # (B, D)

        hidden = self.context_mlp(context)  # (B, H)
        scale = torch.sigmoid(self.scale_head(hidden)) + 0.5  # (B, D) in (0.5, 1.5)
        shift = self.shift_head(hidden)  # (B, D)

        adapted = states_3d * scale.unsqueeze(1) + shift.unsqueeze(1)
        adapted = adapted * mask_f

        return adapted.squeeze(0) if squeeze_batch else adapted
