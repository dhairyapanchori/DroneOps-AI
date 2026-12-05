"""Comprehensive tests for 22-D observations, CPA collision risk, and v2 checkpoints."""

from __future__ import annotations

import numpy as np
import pytest

from core.drone import Drone, VEL_SCALE
from env.swarm_env import SwarmEnv, compute_cpa
from evaluation.policies import SACPolicy
from ml.marl.actor import SACActorNet
from training import trainer as trainer_mod
from training.trainer import Trainer
from utils.checkpoints import load_checkpoints, read_checkpoint_metadata, save_checkpoints
from utils.config import (
    ALLOCATOR_MODE_OPTIMAL,
    COLLISION_AWARE_MODEL_ARCH,
    COLLISION_AWARE_STATE_DIM,
    MODEL_ARCH,
    OBS_SCHEMA_COLLISION_V2,
    REWARD_MODE_PROGRESS,
)


def test_22d_relative_velocity_nearest_neighbor_and_dead_zeroing():
    d0 = Drone(0)
    d1 = Drone(1)
    d2 = Drone(2)
    d0.pos, d0.vel = np.array([0.0, 0.0]), np.array([1.0, 0.0])
    d1.pos, d1.vel = np.array([2.0, 0.0]), np.array([-2.0, 1.5])
    d2.pos, d2.vel = np.array([5.0, 0.0]), np.array([0.0, 0.0])

    obs20 = d0.state([d1, d2], include_rel_vel=False)
    obs22 = d0.state([d1, d2], include_rel_vel=True)
    assert obs20.shape == (20,)
    assert obs22.shape == (22,)
    assert np.allclose(obs22[:20], obs20)
    expected_rv = (d1.vel - d0.vel) / VEL_SCALE
    assert np.allclose(obs22[20:22], expected_rv, atol=1e-6)

    # No alive neighbors -> relative velocity and nearest_n_dir are zeros.
    d1.alive = False
    d2.alive = False
    obs_alone = d0.state([d1, d2], include_rel_vel=True)
    assert obs_alone.shape == (22,)
    assert np.all(obs_alone[11:13] == 0.0)
    assert np.all(obs_alone[20:22] == 0.0)

    # Dead drone -> all 22 zeros.
    d0.alive = False
    obs_dead = d0.state([d1, d2], include_rel_vel=True)
    assert obs_dead.shape == (22,)
    assert np.all(obs_dead == 0.0)


def test_cpa_kinematics_and_predictive_risk_symmetry():
    # 1. Zero relative velocity
    t, d = compute_cpa([0, 0], [1, 0], [2, 0], [1, 0], horizon=2.0)
    assert t == 0.0 and np.isclose(d, 2.0)

    # 2. Parallel motion (same separation)
    t_par, d_par = compute_cpa([0, 0], [1, 0], [0, 1.5], [1, 0], horizon=2.0)
    assert np.isclose(d_par, 1.5)

    # 3. Head-on motion: separation 2.0, closing speed 2.0 -> t_cpa = 1.0, d_cpa = 0.0
    t_ho, d_ho = compute_cpa([-1, 0], [1, 0], [1, 0], [-1, 0], horizon=2.0)
    assert np.isclose(t_ho, 1.0) and np.isclose(d_ho, 0.0)

    # 4. Moving away -> t_cpa clamped to 0.0, d_cpa == current distance
    t_aw, d_aw = compute_cpa([-1, 0], [-1, 0], [1, 0], [1, 0], horizon=2.0)
    assert t_aw == 0.0 and np.isclose(d_aw, 2.0)

    # 5. Safe crossing with large separation
    _, d_cross = compute_cpa([0, 0], [1, 0], [0, 5], [0, -1], horizon=2.0)
    assert d_cross > 3.0

    # Symmetric & bounded predictive risk in SwarmEnv
    env = SwarmEnv(
        seed=5,
        reward_mode=REWARD_MODE_PROGRESS,
        include_rel_vel=True,
        cpa_risk_weight=0.35,
        obs_cpa_risk_weight=0.25,
    )
    env.curriculum_ep = 0
    env.reset(seed=5)
    env.obstacles = np.zeros((0, 2))
    for d_obj in env.drones:
        d_obj.alive = False
    env.drones[0].alive, env.drones[1].alive = True, True
    env.drones[0].pos, env.drones[0].vel = np.array([-0.6, 0.0]), np.array([1.0, 0.0])
    env.drones[1].pos, env.drones[1].vel = np.array([0.6, 0.0]), np.array([-1.0, 0.0])
    env._compute_predictive_risks()
    assert env._step_drone_cpa_risks[0] > 0.0
    assert np.isclose(env._step_drone_cpa_risks[0], env._step_drone_cpa_risks[1])
    assert env._step_drone_cpa_risks[0] <= env.cpa_risk_max

    # Moving safely away (> 0.9m apart, diverging) -> zero risk
    env.drones[0].pos, env.drones[0].vel = np.array([-0.6, 0.0]), np.array([-1.0, 0.0])
    env.drones[1].pos, env.drones[1].vel = np.array([0.6, 0.0]), np.array([1.0, 0.0])
    env._compute_predictive_risks()
    assert env._step_drone_cpa_risks[0] == 0.0


def test_22d_checkpoint_compatibility_and_smoke_training(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer_mod, "WARMUP_STEPS", 8)
    monkeypatch.setattr(trainer_mod, "BATCH", 8)
    monkeypatch.setattr(trainer_mod, "EVAL_EVERY", 2)
    monkeypatch.setattr(trainer_mod, "SAVE_EVERY", 2)

    ckpt_22 = tmp_path / "safe_v2"
    tr = Trainer(
        seed=42,
        max_episodes=2,
        checkpoint_dir=str(ckpt_22),
        reward_mode=REWARD_MODE_PROGRESS,
        allocator_mode=ALLOCATOR_MODE_OPTIMAL,
        stagnation_reassign=True,
        unassigned_standby=True,
        model_arch=COLLISION_AWARE_MODEL_ARCH,
    )
    assert tr.actor.in_dim == COLLISION_AWARE_STATE_DIM == 22
    assert tr.critic.q1[0].in_features == 24
    tr.train()

    meta = read_checkpoint_metadata(str(ckpt_22))
    assert meta["version"] == 5
    assert meta["model_arch"] == COLLISION_AWARE_MODEL_ARCH
    assert meta["state_dim"] == 22
    assert meta["obs_schema_version"] == OBS_SCHEMA_COLLISION_V2
    assert "collision_risk_config" in meta

    # SACPolicy auto-detects 22-D checkpoint.
    pol22 = SACPolicy(str(ckpt_22))
    assert pol22.state_dim == 22

    # Resume works for 22-D trainer.
    tr_res = Trainer(
        seed=99,
        max_episodes=3,
        checkpoint_dir=str(ckpt_22),
        reward_mode=REWARD_MODE_PROGRESS,
        allocator_mode=ALLOCATOR_MODE_OPTIMAL,
        stagnation_reassign=True,
        unassigned_standby=True,
        model_arch=COLLISION_AWARE_MODEL_ARCH,
    )
    assert tr_res.resume_from(str(ckpt_22 / "latest")) == 2
    tr_res.train()

    # Cross-schema rejection: 20-D checkpoint rejected by 22-D loader & vice versa.
    ckpt_20 = tmp_path / "mlp_20"
    save_checkpoints(str(ckpt_20), SACActorNet(20, 2))
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        load_checkpoints(
            str(ckpt_20),
            actor=SACActorNet(22, 2),
            expected_model_arch=COLLISION_AWARE_MODEL_ARCH,
        )
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        load_checkpoints(
            str(ckpt_22),
            actor=SACActorNet(20, 2),
            expected_model_arch=MODEL_ARCH,
        )
