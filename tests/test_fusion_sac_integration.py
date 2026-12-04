"""Integration, gradient-flow, checkpoint, and stability tests for Fusion-SAC."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from evaluation.policies import SACPolicy
from training import trainer as trainer_mod
from training.trainer import Trainer
from utils.checkpoints import load_checkpoints, read_checkpoint_metadata, save_checkpoints
from utils.config import FUSION_MODEL_ARCH, MODEL_ARCH
from utils.replay_buffer import ReplayBuffer


def _populate_replay_buffer(buf: ReplayBuffer, count: int = 32, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    for idx in range(count):
        s = rng.uniform(-0.8, 0.8, (6, 20)).astype(np.float32)
        ns = rng.uniform(-0.8, 0.8, (6, 20)).astype(np.float32)
        s[:, 4] = rng.uniform(0.2, 1.0, 6).astype(np.float32)
        ns[:, 4] = rng.uniform(0.2, 1.0, 6).astype(np.float32)
        if idx % 4 == 0:
            # All dead next_state edge case.
            alive_s = np.array([True, True, False, True, False, False])
            alive_ns = np.zeros(6, dtype=bool)
        elif idx % 3 == 0:
            alive_s = np.array([True, False, True, True, True, False])
            alive_ns = np.array([True, False, True, False, True, False])
        else:
            alive_s = np.ones(6, dtype=bool)
            alive_ns = np.ones(6, dtype=bool)
        s[:, 5] = alive_s.astype(np.float32)
        ns[:, 5] = alive_ns.astype(np.float32)
        s[~alive_s] = 0.0
        ns[~alive_ns] = 0.0

        a = rng.uniform(-1.0, 1.0, (6, 2)).astype(np.float32)
        r = rng.normal(0.0, 0.5, 6).astype(np.float32)
        d = (~alive_ns).astype(np.float32)
        buf.add(s, a, r, ns, d)


def test_fusion_and_baseline_trainer_dimensions():
    mlp_trainer = Trainer(seed=42, max_episodes=1, model_arch=MODEL_ARCH)
    assert mlp_trainer.encoder is None
    assert mlp_trainer.actor.in_dim == 20
    assert mlp_trainer.critic.in_dim == 20

    fusion_trainer = Trainer(seed=42, max_episodes=1, model_arch=FUSION_MODEL_ARCH)
    assert fusion_trainer.encoder is not None
    assert fusion_trainer.encoder_target is not None
    assert fusion_trainer.encoder is not fusion_trainer.encoder_target
    assert fusion_trainer.critic is not fusion_trainer.critic_target
    assert fusion_trainer.actor.in_dim == 148
    assert fusion_trainer.critic.in_dim == 148
    assert all(not p.requires_grad for p in fusion_trainer.encoder_target.parameters())
    assert all(not p.requires_grad for p in fusion_trainer.critic_target.parameters())


def test_replay_buffer_sample_swarm_preserves_correspondence():
    buf = ReplayBuffer(50)
    for i in range(10):
        s = np.full((6, 20), float(i), dtype=np.float32)
        a = np.full((6, 2), float(i) * 0.1, dtype=np.float32)
        r = np.full((6,), float(i) * -0.1, dtype=np.float32)
        ns = np.full((6, 20), float(i) + 0.5, dtype=np.float32)
        d = np.zeros((6,), dtype=np.float32)
        buf.add(s, a, r, ns, d)

    s_b, a_b, r_b, ns_b, d_b = buf.sample_swarm(4)
    assert s_b.shape == (4, 6, 20)
    assert a_b.shape == (4, 6, 2)
    assert r_b.shape == (4, 6)
    assert ns_b.shape == (4, 6, 20)
    assert d_b.shape == (4, 6)
    for b in range(4):
        assert torch.all(s_b[b] == s_b[b, 0, 0])
        assert torch.allclose(ns_b[b], s_b[b] + 0.5)


def test_fusion_sac_gradient_isolation_and_target_updates(monkeypatch):
    monkeypatch.setattr(trainer_mod, "WARMUP_STEPS", 4)
    monkeypatch.setattr(trainer_mod, "BATCH", 8)

    tr = Trainer(seed=101, max_episodes=1, model_arch=FUSION_MODEL_ARCH)
    _populate_replay_buffer(tr.buf, count=24, seed=101)

    enc_before = {k: v.clone() for k, v in tr.encoder.state_dict().items()}
    enc_tgt_before = {k: v.clone() for k, v in tr.encoder_target.state_dict().items()}
    crit_before = {k: v.clone() for k, v in tr.critic.state_dict().items()}
    crit_tgt_before = {k: v.clone() for k, v in tr.critic_target.state_dict().items()}
    act_before = {k: v.clone() for k, v in tr.actor.state_dict().items()}

    c_loss, a_loss, alpha, alpha_loss = tr._update()
    assert all(np.isfinite([c_loss, a_loss, alpha, alpha_loss]))
    assert alpha >= tr.alpha_min

    # Online encoder, online critic, actor, and Polyak targets must all update.
    for submodule_prefix in ("meta_adapter.", "swarm_gnn.", "mission_transformer."):
        changed = any(
            not torch.equal(enc_before[k], v)
            for k, v in tr.encoder.state_dict().items()
            if k.startswith(submodule_prefix)
        )
        assert changed, f"Online {submodule_prefix} did not update from Critic loss"

    assert any(not torch.equal(crit_before[k], v) for k, v in tr.critic.state_dict().items())
    assert any(not torch.equal(act_before[k], v) for k, v in tr.actor.state_dict().items())
    assert any(not torch.equal(enc_tgt_before[k], v) for k, v in tr.encoder_target.state_dict().items())
    assert any(not torch.equal(crit_tgt_before[k], v) for k, v in tr.critic_target.state_dict().items())

    # Target networks must never accumulate gradients.
    assert all(p.grad is None for p in tr.encoder_target.parameters())
    assert all(p.grad is None for p in tr.critic_target.parameters())

    # Explicitly verify Actor-only update leaves online encoder & critic weights untouched.
    s, _, _, _, _ = tr.buf.sample_swarm(8)
    s_mask = s[..., 5] > 0.5
    enc_snap = {k: v.clone() for k, v in tr.encoder.state_dict().items()}
    crit_snap = {k: v.clone() for k, v in tr.critic.state_dict().items()}
    act_snap = {k: v.clone() for k, v in tr.actor.state_dict().items()}

    with torch.no_grad():
        s_fused_det = tr.encoder(s, s_mask).reshape(-1, 148)
    for p in tr.critic.parameters():
        p.requires_grad_(False)
    a_new, logp_new = tr.actor.sample(s_fused_det)
    q1_new = tr.critic.q1_only(s_fused_det, a_new)
    actor_only_loss = (tr.alpha.detach() * logp_new - q1_new).mean()
    tr.actor_opt.zero_grad()
    actor_only_loss.backward()
    tr.actor_opt.step()
    for p in tr.critic.parameters():
        p.requires_grad_(True)

    assert any(not torch.equal(act_snap[k], v) for k, v in tr.actor.state_dict().items())
    assert all(torch.equal(enc_snap[k], v) for k, v in tr.encoder.state_dict().items())
    assert all(torch.equal(crit_snap[k], v) for k, v in tr.critic.state_dict().items())


def test_fusion_sac_smoke_training_checkpoint_resume_and_compat(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer_mod, "WARMUP_STEPS", 8)
    monkeypatch.setattr(trainer_mod, "BATCH", 8)
    monkeypatch.setattr(trainer_mod, "EVAL_EVERY", 2)
    monkeypatch.setattr(trainer_mod, "SAVE_EVERY", 2)

    ckpt_dir = tmp_path / "fusion_sac_v1"
    tr = Trainer(seed=42, max_episodes=2, checkpoint_dir=str(ckpt_dir), model_arch=FUSION_MODEL_ARCH)
    tr.train()

    assert len(tr.training_records) == 2
    assert np.isfinite(tr.last_c_loss)
    assert np.isfinite(tr.last_a_loss)
    assert np.isfinite(tr.last_alpha) and tr.last_alpha >= tr.alpha_min

    meta = read_checkpoint_metadata(str(ckpt_dir))
    assert meta["version"] == 5
    assert meta["model_arch"] == FUSION_MODEL_ARCH
    assert meta["fused_dim"] == 148
    assert meta["actor_input_dim"] == 148
    assert meta["critic_input_dim"] == 150

    # Inference via SACPolicy auto-detects fusion_sac_v1 and matches trainer deterministic output.
    policy = SACPolicy(str(ckpt_dir))
    assert policy.model_arch == FUSION_MODEL_ARCH
    obs = tr.env.reset(seed=500)
    act_policy = policy.act(obs)
    assert act_policy.shape == (6, 2)
    assert np.all(act_policy >= -1.0) and np.all(act_policy <= 1.0)
    with torch.no_grad():
        tr.encoder.eval()
        tr.actor.eval()
        act_trainer = tr.actor.deterministic(tr._encode_obs(obs)).numpy()
    assert np.allclose(act_policy, act_trainer, atol=1e-6)

    # Resume from latest/ into a fresh Fusion-SAC trainer and run 1 more episode.
    resumed = Trainer(
        seed=999,
        max_episodes=3,
        checkpoint_dir=str(ckpt_dir),
        model_arch=FUSION_MODEL_ARCH,
    )
    next_ep = resumed.resume_from(str(ckpt_dir / "latest"))
    assert next_ep == 2
    assert len(resumed.buf) == len(tr.buf)
    for k, v in tr.encoder_target.state_dict().items():
        assert torch.equal(resumed.encoder_target.state_dict()[k], v)
    resumed.train()
    assert len(resumed.training_records) == 3

    # Cross-architecture checkpoint rejection: MLP checkpoint vs Fusion-SAC & vice versa.
    mlp_dir = tmp_path / "mlp_sac_v1"
    mlp_tr = Trainer(seed=42, max_episodes=1, checkpoint_dir=str(mlp_dir), model_arch=MODEL_ARCH)
    save_checkpoints(str(mlp_dir), mlp_tr.actor, mlp_tr.critic, training_seed=42, training_episodes=1)

    with pytest.raises(ValueError):
        load_checkpoints(
            str(mlp_dir),
            actor=tr.actor,
            encoder=tr.encoder,
            expected_model_arch=FUSION_MODEL_ARCH,
        )
    with pytest.raises(ValueError):
        load_checkpoints(
            str(ckpt_dir),
            actor=mlp_tr.actor,
            expected_model_arch=MODEL_ARCH,
        )
    with pytest.raises(ValueError):
        mlp_tr.resume_from(str(ckpt_dir / "latest"))
