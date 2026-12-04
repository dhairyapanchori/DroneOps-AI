"""Comprehensive tests for MetaAdapter, SwarmGNN, MissionTransformer, and FusionEncoder."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from env.swarm_env import SwarmEnv
from ml.gnn.swarm_gnn import SwarmGNN
from ml.meta.meta_adapter import MetaAdapter
from ml.representation.fusion_encoder import FusionEncoder
from ml.transformer.mission_transformer import MissionTransformer


def _make_batch(
    batch_size: int = 4,
    alive_pattern: list[bool] | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    states = torch.randn((batch_size, 6, 20), generator=gen, dtype=dtype) * 0.4
    # Keep normalized positions in [-0.9, 0.9] and energy in [0.2, 1.0].
    states[..., 0:2] = torch.clamp(states[..., 0:2], -0.9, 0.9)
    states[..., 4] = torch.rand((batch_size, 6), generator=gen, dtype=dtype) * 0.8 + 0.2
    if alive_pattern is None:
        mask = torch.ones((batch_size, 6), dtype=torch.bool)
    else:
        mask = torch.tensor(alive_pattern, dtype=torch.bool).unsqueeze(0).expand(batch_size, 6).clone()
    states[..., 5] = mask.to(dtype=dtype)
    return states, mask


# ── MetaAdapter tests ────────────────────────────────────────────────


@pytest.mark.parametrize("shape_mode", ["single", "batch1", "batch8"])
@pytest.mark.parametrize(
    "alive_pattern",
    [
        [True, True, True, True, True, True],
        [True, False, False, False, False, False],
        [True, False, True, False, True, False],
        [False, False, False, False, False, False],
    ],
)
def test_meta_adapter_shapes_masks_and_gradients(shape_mode, alive_pattern):
    adapter = MetaAdapter()
    if shape_mode == "single":
        states, mask = _make_batch(1, alive_pattern, seed=11)
        states, mask = states.squeeze(0), mask.squeeze(0)
        expected_shape = (6, 20)
    elif shape_mode == "batch1":
        states, mask = _make_batch(1, alive_pattern, seed=12)
        expected_shape = (1, 6, 20)
    else:
        states, mask = _make_batch(8, alive_pattern, seed=13)
        expected_shape = (8, 6, 20)

    states = states.requires_grad_(True)
    out = adapter(states, mask)
    assert out.shape == expected_shape
    assert torch.isfinite(out).all()

    # Dead drones must produce exact zeros.
    dead = ~mask
    if dead.any():
        assert torch.all(out[dead] == 0.0)

    loss = out.pow(2).sum()
    loss.backward()
    for p in adapter.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
    if mask.any():
        assert any(p.grad.abs().sum().item() > 0.0 for p in adapter.parameters())


def test_meta_adapter_scale_bounds_and_dead_isolation():
    adapter = MetaAdapter()
    states, mask = _make_batch(4, [True, True, False, True, False, False], seed=21)

    with torch.no_grad():
        # Verify scale stays strictly in [0.5, 1.5] even under extreme context inputs.
        extreme = states * 100.0
        hidden = adapter.context_mlp(extreme.mean(dim=1))
        scale = torch.sigmoid(adapter.scale_head(hidden)) + 0.5
        assert torch.all(scale >= 0.5)
        assert torch.all(scale <= 1.5)

        out_a = adapter(states, mask)
        # Perturb dead drones with large values; alive outputs must be identical.
        states_perturbed = states.clone()
        states_perturbed[:, [2, 4, 5], :] = 999.0
        out_b = adapter(states_perturbed, mask)
        assert torch.allclose(out_a, out_b, atol=1e-6)


def test_meta_adapter_permutation_equivariance_and_dtype():
    adapter = MetaAdapter().double()
    states, mask = _make_batch(3, [True, False, True, True, False, True], seed=22, dtype=torch.float64)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    out = adapter(states, mask)
    out_perm = adapter(states[:, perm, :], mask[:, perm])
    assert out.dtype == torch.float64
    assert torch.allclose(out[:, perm, :], out_perm, atol=1e-12)


# ── SwarmGNN tests ───────────────────────────────────────────────────


def test_swarm_gnn_knn_adjacency_and_no_self_or_dead_edges():
    gnn = SwarmGNN(k=3)
    # 6 drones on a line; drone 2 is dead.
    pos = torch.tensor(
        [[[0.0, 0.0], [0.1, 0.0], [0.15, 0.0], [0.3, 0.0], [0.6, 0.0], [0.9, 0.0]]],
        dtype=torch.float32,
    )
    mask = torch.tensor([[True, True, False, True, True, True]])

    nbr_idx, nbr_valid, edge_attr = gnn.build_knn_graph(pos, mask)
    assert nbr_idx.shape == (1, 6, 3)
    assert nbr_valid.shape == (1, 6, 3)
    assert edge_attr.shape == (1, 6, 3, 3)

    # Drone 0's 3 nearest alive neighbors: 1 (0.1), 3 (0.3), 4 (0.6). Drone 2 is dead!
    assert nbr_valid[0, 0].tolist() == [True, True, True]
    assert nbr_idx[0, 0].tolist() == [1, 3, 4]
    # No self-edges for any alive drone.
    for i in [0, 1, 3, 4, 5]:
        valid_nbrs = nbr_idx[0, i][nbr_valid[0, i]].tolist()
        assert i not in valid_nbrs
        assert 2 not in valid_nbrs
    # Dead drone 2 has no valid neighbors.
    assert nbr_valid[0, 2].tolist() == [False, False, False]
    assert torch.all(edge_attr[0, 2] == 0.0)


def test_swarm_gnn_fewer_than_k_neighbors_and_tie_breaking():
    gnn = SwarmGNN(k=3)
    # Only 2 alive drones (0 and 4) -> each has at most 1 valid neighbor.
    pos = torch.tensor(
        [[[0.0, 0.0], [0.2, 0.0], [0.2, 0.0], [0.2, 0.0], [0.5, 0.0], [0.8, 0.0]]],
        dtype=torch.float32,
    )
    mask_two = torch.tensor([[True, False, False, False, True, False]])
    nbr_idx, nbr_valid, _ = gnn.build_knn_graph(pos, mask_two)
    assert nbr_valid[0, 0].tolist() == [True, False, False]
    assert nbr_idx[0, 0, 0].item() == 4
    assert nbr_valid[0, 4].tolist() == [True, False, False]
    assert nbr_idx[0, 4, 0].item() == 0

    # Equal distance tie-breaking: drones 1, 2, 3, 4 all at distance 0.5 from drone 0.
    pos_tie = torch.tensor(
        [[[0.0, 0.0], [0.5, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.0, -0.5], [0.9, 0.9]]],
        dtype=torch.float32,
    )
    mask_all = torch.ones((1, 6), dtype=torch.bool)
    idx_1, _, _ = gnn.build_knn_graph(pos_tie, mask_all)
    idx_2, _, _ = gnn.build_knn_graph(pos_tie, mask_all)
    assert torch.equal(idx_1, idx_2)
    assert idx_1[0, 0].tolist() == [1, 2, 3]


@pytest.mark.parametrize(
    "alive_pattern",
    [
        [True, True, True, True, True, True],
        [True, False, False, False, False, False],
        [True, False, True, False, False, False],
        [False, False, False, False, False, False],
    ],
)
def test_swarm_gnn_forward_backward_and_dead_isolation(alive_pattern):
    gnn = SwarmGNN(k=3, num_layers=2)
    states, mask = _make_batch(4, alive_pattern, seed=31)
    states = states.requires_grad_(True)
    out = gnn(states, mask)
    assert out.shape == (4, 6, 64)
    assert torch.isfinite(out).all()

    dead = ~mask
    if dead.any():
        assert torch.all(out[dead] == 0.0)

    # Dead drone perturbation must not affect alive outputs.
    if dead.any() and mask.any():
        with torch.no_grad():
            perturbed = states.detach().clone()
            perturbed[dead] = 42.0
            out_clean = gnn(states.detach(), mask)
            out_pert = gnn(perturbed, mask)
            assert torch.allclose(out_clean, out_pert, atol=1e-6)

    out.pow(2).sum().backward()
    for p in gnn.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
    if mask.any():
        assert any(p.grad.abs().sum().item() > 0.0 for p in gnn.parameters())


def test_swarm_gnn_permutation_equivariance():
    gnn = SwarmGNN(k=3, num_layers=2)
    gnn.eval()
    states, mask = _make_batch(3, [True, True, False, True, True, True], seed=33)
    # Ensure distinct positions so k-NN sets are unambiguous.
    states[:, :, 0] = torch.linspace(-0.8, 0.8, 6).unsqueeze(0).expand(3, 6)
    states[:, :, 1] = torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5, -0.1]).unsqueeze(0).expand(3, 6)
    perm = torch.tensor([4, 1, 5, 0, 2, 3])
    with torch.no_grad():
        out = gnn(states, mask)
        out_perm = gnn(states[:, perm, :], mask[:, perm])
    assert torch.allclose(out[:, perm, :], out_perm, atol=1e-5)


# ── MissionTransformer tests ─────────────────────────────────────────


@pytest.mark.parametrize(
    "alive_pattern",
    [
        [True, True, True, True, True, True],
        [True, False, False, False, False, False],
        [True, False, True, False, True, False],
        [False, False, False, False, False, False],
    ],
)
def test_mission_transformer_shapes_masks_and_stability(alive_pattern):
    transformer = MissionTransformer()
    states, mask = _make_batch(4, alive_pattern, seed=41)
    states = states.requires_grad_(True)
    out = transformer(states, mask)
    assert out.shape == (4, 6, 64)
    assert torch.isfinite(out).all()

    dead = ~mask
    if dead.any():
        assert torch.all(out[dead] == 0.0)

    if dead.any() and mask.any():
        with torch.no_grad():
            perturbed = states.detach().clone()
            perturbed[dead] = -77.0
            assert torch.allclose(
                transformer(states.detach(), mask),
                transformer(perturbed, mask),
                atol=1e-6,
            )

    out.pow(2).sum().backward()
    for p in transformer.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
    if mask.any():
        assert any(p.grad.abs().sum().item() > 0.0 for p in transformer.parameters())


def test_mission_transformer_permutation_equivariance():
    transformer = MissionTransformer()
    transformer.eval()
    states, mask = _make_batch(3, [True, True, False, True, False, True], seed=42)
    perm = torch.tensor([5, 2, 0, 4, 1, 3])
    with torch.no_grad():
        out = transformer(states, mask)
        out_perm = transformer(states[:, perm, :], mask[:, perm])
    assert torch.allclose(out[:, perm, :], out_perm, atol=1e-5)


# ── FusionEncoder tests ──────────────────────────────────────────────


def test_fusion_encoder_concatenation_order_and_parallel_branches():
    encoder = FusionEncoder()
    encoder.eval()
    states, mask = _make_batch(4, [True, True, True, False, True, True], seed=51)

    with torch.no_grad():
        details = encoder(states, mask, return_intermediates=True)
        fused_direct = encoder(states, mask)

    adapted = details["adapted"]
    gnn = details["gnn"]
    trans = details["transformer"]
    fused = details["fused"]

    assert adapted.shape == (4, 6, 20)
    assert gnn.shape == (4, 6, 64)
    assert trans.shape == (4, 6, 64)
    assert fused.shape == (4, 6, 148)
    assert torch.equal(fused, fused_direct)

    # Exact concatenation order: [adapted_20, gnn_64, transformer_64].
    assert torch.equal(fused[..., :20], adapted)
    assert torch.equal(fused[..., 20:84], gnn)
    assert torch.equal(fused[..., 84:148], trans)

    # Verify GNN and Transformer are independent parallel branches after MetaAdapter:
    # mutating GNN weights must leave Transformer output unchanged.
    with torch.no_grad():
        for p in encoder.swarm_gnn.parameters():
            p.add_(1.0)
        details_after = encoder(states, mask, return_intermediates=True)
        assert torch.allclose(details_after["adapted"], adapted, atol=1e-7)
        assert torch.allclose(details_after["transformer"], trans, atol=1e-7)
        assert not torch.allclose(details_after["gnn"], gnn)


def test_fusion_encoder_single_batch1_permutation_and_gradients():
    encoder = FusionEncoder()
    states_single, mask_single = _make_batch(1, [True, True, False, True, True, False], seed=52)
    out_single = encoder(states_single.squeeze(0), mask_single.squeeze(0))
    assert out_single.shape == (6, 148)
    assert torch.all(out_single[~mask_single.squeeze(0)] == 0.0)

    out_b1 = encoder(states_single, mask_single)
    assert out_b1.shape == (1, 6, 148)
    assert torch.allclose(out_single, out_b1.squeeze(0), atol=1e-6)

    # Permutation equivariance on batch.
    states, mask = _make_batch(3, [True, False, True, True, True, False], seed=53)
    states[:, :, 0] = torch.linspace(-0.85, 0.85, 6).unsqueeze(0).expand(3, 6)
    perm = torch.tensor([2, 5, 0, 4, 1, 3])
    encoder.eval()
    with torch.no_grad():
        fused = encoder(states, mask)
        fused_perm = encoder(states[:, perm, :], mask[:, perm])
    assert torch.allclose(fused[:, perm, :], fused_perm, atol=1e-5)

    # End-to-end backward pass reaches all 3 submodules.
    encoder.train()
    loss = encoder(states, mask).pow(2).sum()
    loss.backward()
    for name, module in [
        ("meta_adapter", encoder.meta_adapter),
        ("swarm_gnn", encoder.swarm_gnn),
        ("mission_transformer", encoder.mission_transformer),
    ]:
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert len(grads) > 0, f"No gradients for {name}"
        assert all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum().item() > 0.0 for g in grads), f"Zero gradients for {name}"


def test_fusion_encoder_validation_errors():
    encoder = FusionEncoder()
    with pytest.raises(ValueError):
        encoder(torch.zeros((4, 6, 19)))
    with pytest.raises(ValueError):
        bad = torch.zeros((2, 6, 20))
        bad[0, 0, 0] = float("nan")
        encoder(bad)
    with pytest.raises(ValueError):
        encoder(torch.zeros((2, 6, 20)), torch.ones((2, 5), dtype=torch.bool))


def test_fusion_encoder_env_integration_smoke():
    env = SwarmEnv(seed=500)
    env.curriculum_ep = 225
    obs = env.reset()
    assert obs.shape == (6, 20)

    encoder = FusionEncoder()
    encoder.eval()
    for _ in range(5):
        obs_t = torch.from_numpy(obs).float()
        mask_t = obs_t[:, 5] > 0.5
        with torch.no_grad():
            fused = encoder(obs_t, mask_t)
        assert fused.shape == (6, 148)
        assert torch.isfinite(fused).all()
        obs, _, done = env.step(np.zeros((6, 2), dtype=np.float32))
        if done:
            break
