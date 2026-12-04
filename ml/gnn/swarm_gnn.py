"""Edge-aware dynamic k-NN Graph Neural Network (`SwarmGNN`).

Constructs a deterministic local k-nearest-neighbour graph over alive drones
using normalized drone positions, computes relative displacement and Euclidean
distance edge features, and performs alive-masked message passing with residual
LayerNorm updates.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from utils.config import (
    GNN_EDGE_DIM,
    GNN_HIDDEN_DIM,
    GNN_NUM_LAYERS,
    GNN_OUT_DIM,
    GNN_TOP_K,
    NUM_DRONES,
    STATE_DIM,
)


class EdgeMessageLayer(nn.Module):
    """Single edge-aware message-passing round with alive-masked mean aggregation."""

    def __init__(self, hidden_dim: int, edge_dim: int = GNN_EDGE_DIM) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.edge_dim = int(edge_dim)

        self.message_mlp = nn.Sequential(
            nn.Linear(2 * self.hidden_dim + self.edge_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.norm = nn.LayerNorm(self.hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_valid: torch.Tensor,
        edge_attr: torch.Tensor,
        alive_mask_f: torch.Tensor,
    ) -> torch.Tensor:
        """Update node embeddings ``h`` of shape ``(B, N, H)``."""
        batch_size, num_nodes, hidden_dim = h.shape
        k_eff = nbr_idx.shape[-1]

        if k_eff > 0:
            h_expanded = h.unsqueeze(1).expand(batch_size, num_nodes, num_nodes, hidden_dim)
            gather_idx = nbr_idx.unsqueeze(-1).expand(batch_size, num_nodes, k_eff, hidden_dim)
            h_nbr = torch.gather(h_expanded, dim=2, index=gather_idx)  # (B, N, k_eff, H)
            h_center = h.unsqueeze(2).expand(batch_size, num_nodes, k_eff, hidden_dim)

            msg_in = torch.cat([h_center, h_nbr, edge_attr], dim=-1)
            msgs = self.message_mlp(msg_in)

            valid_f = nbr_valid.to(dtype=h.dtype).unsqueeze(-1)
            msgs = msgs * valid_f
            msg_count = valid_f.sum(dim=2).clamp(min=1.0)
            agg = msgs.sum(dim=2) / msg_count  # (B, N, H)
        else:
            agg = torch.zeros_like(h)

        delta = self.update_mlp(torch.cat([h, agg], dim=-1))
        h_next = self.norm(h + delta)
        return h_next * alive_mask_f


class SwarmGNN(nn.Module):
    """Permutation-equivariant edge-aware k-NN GNN for a 6-drone swarm."""

    def __init__(
        self,
        in_dim: int = STATE_DIM,
        hidden_dim: int = GNN_HIDDEN_DIM,
        out_dim: int = GNN_OUT_DIM,
        k: int = GNN_TOP_K,
        num_layers: int = GNN_NUM_LAYERS,
        edge_dim: int = GNN_EDGE_DIM,
        num_drones: int = NUM_DRONES,
    ) -> None:
        super().__init__()
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.k = int(k)
        self.num_layers = int(num_layers)
        self.edge_dim = int(edge_dim)
        self.num_drones = int(num_drones)

        self.node_proj = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
        )
        self.layers = nn.ModuleList(
            [EdgeMessageLayer(self.hidden_dim, self.edge_dim) for _ in range(self.num_layers)]
        )
        self.out_proj: nn.Module = (
            nn.Linear(self.hidden_dim, self.out_dim)
            if self.out_dim != self.hidden_dim
            else nn.Identity()
        )

    def _resolve_inputs(
        self,
        features: torch.Tensor,
        alive_mask: Optional[torch.Tensor],
        positions: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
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
            raise ValueError("SwarmGNN received non-finite values in features.")

        if alive_mask is None:
            mask = features[..., 5] > 0.5
        else:
            mask = alive_mask.unsqueeze(0) if squeeze_batch and alive_mask.ndim == 1 else alive_mask
            if mask.shape != features.shape[:2]:
                raise ValueError(
                    f"Expected alive_mask shape {tuple(features.shape[:2])}, got {tuple(mask.shape)}"
                )
            mask = mask.to(device=features.device, dtype=torch.bool)

        if positions is None:
            pos = features[..., 0:2]
        else:
            pos = positions.unsqueeze(0) if squeeze_batch and positions.ndim == 2 else positions
            if pos.shape != (*features.shape[:2], 2):
                raise ValueError(
                    f"Expected positions shape {(*features.shape[:2], 2)}, got {tuple(pos.shape)}"
                )
            pos = pos.to(device=features.device, dtype=features.dtype)
            if not torch.isfinite(pos).all():
                raise ValueError("SwarmGNN received non-finite values in positions.")

        return features, mask, pos, squeeze_batch

    def build_knn_graph(
        self,
        positions: torch.Tensor,
        alive_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build deterministic k-NN directed edges ``(i <- j)`` among alive drones.

        Returns:
            nbr_idx: ``(B, N, k_eff)`` neighbor indices.
            nbr_valid: ``(B, N, k_eff)`` boolean validity mask.
            edge_attr: ``(B, N, k_eff, 3)`` normalized ``[rel_x, rel_y, rel_dist]``.
        """
        batch_size, num_nodes, _ = positions.shape
        k_eff = min(self.k, max(0, num_nodes - 1))

        if k_eff == 0:
            empty_idx = torch.zeros(
                (batch_size, num_nodes, 0), device=positions.device, dtype=torch.long
            )
            empty_valid = torch.zeros(
                (batch_size, num_nodes, 0), device=positions.device, dtype=torch.bool
            )
            empty_edge = torch.zeros(
                (batch_size, num_nodes, 0, self.edge_dim),
                device=positions.device,
                dtype=positions.dtype,
            )
            return empty_idx, empty_valid, empty_edge

        # diff[b, i, j] = pos[b, j] - pos[b, i]
        diff = positions.unsqueeze(1) - positions.unsqueeze(2)
        dist_sq = (diff ** 2).sum(dim=-1)  # (B, N, N)

        eye = torch.eye(num_nodes, device=positions.device, dtype=torch.bool).unsqueeze(0)
        valid_pair = alive_mask.unsqueeze(2) & alive_mask.unsqueeze(1) & (~eye)

        scores = dist_sq.masked_fill(~valid_pair, float("inf"))
        # stable=True guarantees deterministic tie-breaking by neighbor index order.
        sorted_scores, sorted_idx = torch.sort(scores, dim=-1, stable=True)

        nbr_idx = sorted_idx[..., :k_eff]
        nbr_valid = torch.isfinite(sorted_scores[..., :k_eff])

        pos_expanded = positions.unsqueeze(1).expand(batch_size, num_nodes, num_nodes, 2)
        nbr_pos = torch.gather(
            pos_expanded, dim=2, index=nbr_idx.unsqueeze(-1).expand(batch_size, num_nodes, k_eff, 2)
        )
        # positions are normalized by WORLD_BOUND; scale by 0.5 so displacements are in [-1, 1] (DIST_SCALE).
        rel_xy = (nbr_pos - positions.unsqueeze(2)) * 0.5
        rel_dist = torch.sqrt((rel_xy ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        edge_attr = torch.cat([rel_xy, rel_dist], dim=-1)
        edge_attr = edge_attr * nbr_valid.to(dtype=positions.dtype).unsqueeze(-1)

        return nbr_idx, nbr_valid, edge_attr

    def forward(
        self,
        features: torch.Tensor,
        alive_mask: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode local swarm interactions into ``(B, 6, 64)`` or ``(6, 64)``."""
        feat_3d, mask_bool, pos_3d, squeeze_batch = self._resolve_inputs(
            features, alive_mask, positions
        )
        mask_f = mask_bool.to(dtype=feat_3d.dtype).unsqueeze(-1)  # (B, N, 1)

        nbr_idx, nbr_valid, edge_attr = self.build_knn_graph(pos_3d, mask_bool)

        h = self.node_proj(feat_3d * mask_f) * mask_f
        for layer in self.layers:
            h = layer(h, nbr_idx, nbr_valid, edge_attr, mask_f)

        out = self.out_proj(h) * mask_f
        return out.squeeze(0) if squeeze_batch else out
