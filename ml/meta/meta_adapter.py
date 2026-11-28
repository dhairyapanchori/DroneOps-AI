import torch
import torch.nn as nn


class MetaAdapter(nn.Module):
    """
    FiLM-style state modulation conditioned on swarm context.

    The mean state across drones is encoded into per-feature scale and
    shift parameters applied to every drone's observation. The sigmoid
    keeps scale in [0.5, 1.5], so the adapter can re-weight features
    based on the swarm's situation but never zero them out or blow
    them up — a bounded, stability-friendly transform.

    Supports both (N, state_dim) and (B, N, state_dim) input.
    Context is computed as the masked mean across alive drones.
    Trained end-to-end via the Critic loss (see training/trainer.py).
    """

    def __init__(self, state_dim, hidden=64):
        super().__init__()
        self.context_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.scale_head = nn.Linear(hidden, state_dim)
        self.shift_head = nn.Linear(hidden, state_dim)

    def forward(self, states, mask=None):
        """
        states : (N, state_dim)  or  (B, N, state_dim)
        mask   : optional bool/float tensor (N,) or (B, N), True/1 for alive drones.
        returns: same shape as states (dead drones zeroed when mask is provided)
        """
        if mask is None:
            context = states.mean(dim=-2, keepdim=True)
            ctx     = self.context_encoder(context)
            scale   = torch.sigmoid(self.scale_head(ctx)) + 0.5
            shift   = self.shift_head(ctx)
            return states * scale + shift

        mask_f  = mask.to(dtype=states.dtype).unsqueeze(-1)     # (..., N, 1)
        denom   = mask_f.sum(dim=-2, keepdim=True).clamp(min=1.0)
        context = (states * mask_f).sum(dim=-2, keepdim=True) / denom
        ctx     = self.context_encoder(context)
        scale   = torch.sigmoid(self.scale_head(ctx)) + 0.5
        shift   = self.shift_head(ctx)
        return (states * scale + shift) * mask_f