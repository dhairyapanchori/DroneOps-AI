import torch
import torch.nn as nn


class MissionTransformer(nn.Module):
    """
    Transformer encoder over the swarm — each drone is a token.

    Self-attention lets every drone attend to every other alive drone's
    (adapted) state, complementing the GNN's uniform mean-pooling with
    content-dependent mixing. No positional encoding on purpose: a
    swarm is a set, not a sequence, so the encoding must stay
    permutation-equivariant.

    Supports both (N, state_dim) and (B, N, state_dim) input, with
    optional alive-drone padding masks. Trained end-to-end via the Critic
    loss (see training/trainer.py).
    """

    def __init__(self, state_dim=20, d_model=64):
        super().__init__()
        self.proj = nn.Linear(state_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=128,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, states, mask=None):
        """
        states : (N, state_dim)  or  (B, N, state_dim)
        mask   : optional bool/float tensor (N,) or (B, N), True/1 for alive drones.
        returns: same leading dims, last dim = 64 (dead drones zeroed when mask given)
        """
        squeeze = states.dim() == 2
        if squeeze:
            states = states.unsqueeze(0)     # (1, N, state_dim)
            if mask is not None:
                mask = mask.unsqueeze(0)     # (1, N)

        x = self.proj(states)                # (B, N, d_model)

        if mask is not None:
            alive_bool = mask.bool()         # (B, N)
            # Guard against all-dead rows producing NaNs in softmax attention
            any_alive = alive_bool.any(dim=-1, keepdim=True)
            safe_alive = torch.where(any_alive, alive_bool, torch.ones_like(alive_bool))
            pad_mask = ~safe_alive           # True = ignore
            e = self.encoder(x, src_key_padding_mask=pad_mask)
            o = self.out(e) * alive_bool.to(dtype=x.dtype).unsqueeze(-1)
        else:
            e = self.encoder(x)
            o = self.out(e)

        if squeeze:
            o = o.squeeze(0)                 # (N, d_model)
        return o