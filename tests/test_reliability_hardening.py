"""Reliability, adversarial masking, numerical stability, and checkpoint hardening tests."""

from __future__ import annotations

import copy
import json
import os

import numpy as np
import pytest
import torch

from env.swarm_env import SwarmEnv
from evaluation.benchmark import run_benchmark
from evaluation.policies import HeuristicPolicy, RandomPolicy, SACPolicy
from ml.marl.actor import SACActorNet
from ml.marl.critic import SACCriticNet
from ml.representation.fusion_encoder import FusionEncoder
from training import trainer as trainer_mod
from training.trainer import Trainer
from utils.checkpoints import (
    CHECKPOINT_FILES,
    METADATA_FILENAME,
    current_metadata,
    load_checkpoints,
    load_training_state,
    save_checkpoints,
)
from utils.config import FUSION_MODEL_ARCH, MODEL_ARCH, TAU
from utils.replay_buffer import ReplayBuffer


def _populate_mixed_failures(buf: ReplayBuffer, count: int = 32, seed: int = 123) -> None:
    rng = np.random.default_rng(seed)
    patterns = [
        [True, True, True, True, True, True],
        [True, True, True, True, True, False],
        [True, False, True, True, False, False],
        [True, False, False, True, False, False],
        [True, False, False, False, False, False],
        [False, False, False, False, False, False],
    ]
    for i in range(count):
        s_alive = np.array(patterns[i % len(patterns)], dtype=bool)
        ns_alive = np.array(patterns[(i + 1) % len(patterns)], dtype=bool)
        s = rng.uniform(-0.8, 0.8, (6, 20)).astype(np.float32)
        ns = rng.uniform(-0.8, 0.8, (6, 20)).astype(np.float32)
        s[:, 4] = 0.8
        ns[:, 4] = 0.75
        s[:, 5] = s_alive.astype(np.float32)
        ns[:, 5] = ns_alive.astype(np.float32)
        s[~s_alive] = 0.0
        ns[~ns_alive] = 0.0
        a = rng.uniform(-1.0, 1.0, (6, 2)).astype(np.float32)
        r = rng.normal(0.0, 0.5, 6).astype(np.float32)
        d = (~ns_alive).astype(np.float32)
        buf.add(s, a, r, ns, d)


@pytest.mark.parametrize("alive_count", [6, 5, 3, 2, 1, 0])
def test_adversarial_alive_counts_and_batch_mixed_patterns(alive_count):
    encoder = FusionEncoder()
    encoder.eval()
    rng = np.random.default_rng(10 + alive_count)
    states = rng.uniform(-0.8, 0.8, (6, 20)).astype(np.float32)
    mask = np.zeros(6, dtype=bool)
    if alive_count > 0:
        mask[:alive_count] = True
    states[:, 5] = mask.astype(np.float32)
    states[~mask] = 0.0

    s_t = torch.from_numpy(states)
    m_t = torch.from_numpy(mask)
    with torch.no_grad():
        details = encoder(s_t, m_t, return_intermediates=True)

    for key in ("adapted", "gnn", "transformer", "fused"):
        t = details[key]
        assert torch.isfinite(t).all()
        if (~m_t).any():
            assert torch.all(t[~m_t] == 0.0)


def test_repeated_fusion_sac_updates_polyak_and_tanh_stability(monkeypatch):
    monkeypatch.setattr(trainer_mod, "WARMUP_STEPS", 6)
    monkeypatch.setattr(trainer_mod, "BATCH", 12)

    tr = Trainer(seed=77, max_episodes=1, model_arch=FUSION_MODEL_ARCH)
    _populate_mixed_failures(tr.buf, count=36, seed=77)

    # Verify optimizer parameter ownership.
    actor_param_ids = {id(p) for p in tr.actor.parameters()}
    opt_actor_ids = {id(p) for g in tr.actor_opt.param_groups for p in g["params"]}
    assert actor_param_ids == opt_actor_ids

    critic_enc_ids = {id(p) for p in tr.critic.parameters()} | {id(p) for p in tr.encoder.parameters()}
    opt_critic_ids = {id(p) for g in tr.critic_opt.param_groups for p in g["params"]}
    assert critic_enc_ids == opt_critic_ids

    # Verify Polyak averaging direction on a single update.
    enc_tgt_before = {k: v.clone() for k, v in tr.encoder_target.state_dict().items()}
    c_loss, a_loss, alpha, alpha_loss = tr._update()
    assert all(np.isfinite([c_loss, a_loss, alpha, alpha_loss]))
    for k, v_online in tr.encoder.state_dict().items():
        expected_tgt = TAU * v_online + (1.0 - TAU) * enc_tgt_before[k]
        assert torch.allclose(tr.encoder_target.state_dict()[k], expected_tgt, atol=1e-6)

    # Run 9 more repeated updates over mixed/all-dead batches.
    for _ in range(9):
        c_loss, a_loss, alpha, alpha_loss = tr._update()
        assert all(np.isfinite([c_loss, a_loss, alpha, alpha_loss]))
        assert alpha >= tr.alpha_min

    # Verify tanh saturation log-prob stability.
    actor = SACActorNet(148, 2)
    extreme = torch.full((4, 148), 25.0)
    action, logp = actor.sample(extreme)
    assert torch.all(action >= -1.0) and torch.all(action <= 1.0)
    assert torch.isfinite(logp).all()


def test_checkpoint_corrupt_missing_and_schema_rejection(tmp_path):
    enc = FusionEncoder()
    actor = SACActorNet(148, 2)
    critic = SACCriticNet(148, 2)
    ckpt_dir = tmp_path / "fusion_ckpt"
    save_checkpoints(
        str(ckpt_dir),
        actor,
        critic,
        training_seed=42,
        training_episodes=2,
        encoder=enc,
        model_arch=FUSION_MODEL_ARCH,
    )

    # Atomic save leaves no leftover .tmp files.
    assert not any(".tmp." in f for f in os.listdir(ckpt_dir))

    # Corrupt JSON metadata.
    bad_json_dir = tmp_path / "bad_json"
    bad_json_dir.mkdir()
    (bad_json_dir / METADATA_FILENAME).write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or unreadable metadata"):
        load_checkpoints(str(bad_json_dir), actor=actor, encoder=enc, expected_model_arch=FUSION_MODEL_ARCH)

    # Corrupt .pth weights.
    corrupt_pth_dir = tmp_path / "corrupt_pth"
    corrupt_pth_dir.mkdir()
    (corrupt_pth_dir / METADATA_FILENAME).write_text(
        json.dumps(current_metadata(model_arch=FUSION_MODEL_ARCH)), encoding="utf-8"
    )
    (corrupt_pth_dir / CHECKPOINT_FILES["actor"]).write_bytes(b"corrupted bytes")
    (corrupt_pth_dir / CHECKPOINT_FILES["encoder"]).write_bytes(b"corrupted bytes")
    with pytest.raises(ValueError, match="Corrupt or unreadable checkpoint"):
        load_checkpoints(str(corrupt_pth_dir), actor=actor, encoder=enc, expected_model_arch=FUSION_MODEL_ARCH)

    # Wrong fused_dim / gnn_config / num_drones.
    for field, bad_val in [
        ("fused_dim", 128),
        ("num_drones", 4),
        ("state_dim", 19),
        ("action_dim", 3),
        ("gnn_config", {"k": 5}),
    ]:
        bad_meta_dir = tmp_path / f"bad_{field}"
        bad_meta_dir.mkdir()
        meta = current_metadata(model_arch=FUSION_MODEL_ARCH)
        meta[field] = bad_val
        (bad_meta_dir / METADATA_FILENAME).write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError, match="Incompatible checkpoint"):
            load_checkpoints(str(bad_meta_dir), actor=actor, encoder=enc, expected_model_arch=FUSION_MODEL_ARCH)

    # Corrupt resumable training_state.pt.
    bad_latest = tmp_path / "bad_latest"
    bad_latest.mkdir()
    (bad_latest / METADATA_FILENAME).write_text(
        json.dumps(current_metadata(model_arch=FUSION_MODEL_ARCH)), encoding="utf-8"
    )
    (bad_latest / "training_state.pt").write_bytes(b"bad")
    (bad_latest / "replay_buffer.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt resumable checkpoint"):
        load_training_state(str(bad_latest), expected_model_arch=FUSION_MODEL_ARCH)


def test_seeded_env_reproducibility_and_mid_episode_failure():
    env1 = SwarmEnv(seed=500)
    env2 = SwarmEnv(seed=500)
    env1.curriculum_ep = 225
    env2.curriculum_ep = 225

    obs1 = env1.reset(seed=500)
    obs2 = env2.reset(seed=500)
    assert np.allclose(obs1, obs2)

    actions = np.ones((6, 2), dtype=np.float32) * 0.25
    for step in range(10):
        if step == 4:
            # Simulate mid-episode drone failure identically on both envs.
            env1.drones[2].alive = False
            env1.drones[2].energy = 0.0
            env2.drones[2].alive = False
            env2.drones[2].energy = 0.0
        o1, r1, d1 = env1.step(actions)
        o2, r2, d2 = env2.step(actions)
        assert np.allclose(o1, o2)
        assert np.allclose(r1, r2)
        assert d1 == d2
        if step >= 4:
            assert np.all(o1[2] == 0.0)


def test_both_architectures_independent_smoke_and_eval_no_mutation(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer_mod, "WARMUP_STEPS", 6)
    monkeypatch.setattr(trainer_mod, "BATCH", 6)
    monkeypatch.setattr(trainer_mod, "EVAL_EVERY", 2)
    monkeypatch.setattr(trainer_mod, "SAVE_EVERY", 2)

    # 1. Baseline MLP-SAC smoke.
    mlp_dir = tmp_path / "mlp"
    mlp_tr = Trainer(seed=42, max_episodes=2, checkpoint_dir=str(mlp_dir), model_arch=MODEL_ARCH)
    mlp_tr.train()
    mlp_pol = SACPolicy(str(mlp_dir))
    assert mlp_pol.model_arch == MODEL_ARCH

    # 2. Fusion-SAC smoke.
    fus_dir = tmp_path / "fusion"
    fus_tr = Trainer(seed=42, max_episodes=2, checkpoint_dir=str(fus_dir), model_arch=FUSION_MODEL_ARCH)
    fus_tr.train()
    fus_pol = SACPolicy(str(fus_dir))
    assert fus_pol.model_arch == FUSION_MODEL_ARCH

    # Verify SACPolicy does not mutate actor or encoder weights during inference.
    actor_before = copy.deepcopy(fus_pol.actor.state_dict())
    enc_before = copy.deepcopy(fus_pol.encoder.state_dict())
    env = SwarmEnv(seed=2000)
    obs = env.reset(seed=2000)
    act = fus_pol.act(obs)
    assert act.shape == (6, 2)
    for k, v in fus_pol.actor.state_dict().items():
        assert torch.equal(actor_before[k], v)
    for k, v in fus_pol.encoder.state_dict().items():
        assert torch.equal(enc_before[k], v)

    # Verify benchmark handles unavailable SAC explicitly without silent fallback.
    out_dir = tmp_path / "bench"
    res = run_benchmark(
        policies=[RandomPolicy(seed=2000), HeuristicPolicy()],
        episodes=2,
        seed_start=2000,
        output_dir=str(out_dir),
        sac_status="Skipped — checkpoint unavailable",
    )
    assert "SAC" not in res["summary"]
    assert "Skipped" in open(res["md_path"], encoding="utf-8").read()
