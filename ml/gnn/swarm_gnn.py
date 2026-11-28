import torch
import torch.nn as nn


class SwarmGNN(nn.Module):
    """
    Graph Neural Network for swarm communication.

    One round of message passing with mean aggregation over a
    fully-connected drone graph: each drone's output mixes its own
    embedding with the swarm average, giving every drone a view of
    the collective state that its local observation lacks.

    Supports both single-episode (N, state_dim) and batched
    (B, N, state_dim) input so the trainer can process a full
    replay-buffer batch in one vectorised forward pass.

    Respects alive-drone masks so dead drones do not dilute neighbour
    aggregation, and is trained end-to-end via the Critic loss.
    """

    def __init__(self, state_dim):
        super().__init__()
        self.embed = nn.Linear(state_dim, 64)
        self.msg   = nn.Linear(64, 64)
        # Use Linear instead of GRUCell so it handles arbitrary batch shapes
        self.update = nn.Sequential(
            nn.Linear(128, 64),   # concat(msg, h) → 128
            nn.ReLU(),
            nn.Linear(64, 64),
        )

    def forward(self, states, adj=None, mask=None):
        """
        states : (N, state_dim)  or  (B, N, state_dim)
        adj    : ignored — always uses fully-connected masked mean aggregation
        mask   : optional bool/float tensor (N,) or (B, N), True/1 for alive drones.
        returns: same leading dims as states, last dim = 64
        """
        h = self.embed(states)                   # (..., N, 64)
        m = self.msg(h)                          # (..., N, 64)
        if mask is None:
            agg = m.mean(dim=-2, keepdim=True).expand_as(m)
            return self.update(torch.cat([m, agg], dim=-1))

        mask_f = mask.to(dtype=states.dtype).unsqueeze(-1)       # (..., N, 1)
        m_masked = m * mask_f
        denom = mask_f.sum(dim=-2, keepdim=True).clamp(min=1.0)
        agg = (m_masked.sum(dim=-2, keepdim=True) / denom).expand_as(m)
        out = self.update(torch.cat([m_masked, agg], dim=-1))
        return out * mask_f