"""Phase 1 hardening tests: substep tunnelling, fair target attribution, RETURN goal, Wilson CI, resume."""

import os
import numpy as np
import torch

import utils.config as cfg
from env.swarm_env import SwarmEnv, TARGET_REWARD
from evaluation.benchmark import _stats
from evaluation.policies import ObsIdx
from ml.planner.mission_state import MissionPhase
from ml.planner.task import TaskStatus
from training.trainer import Trainer


def test_high_speed_obstacle_and_drone_tunnelling_prevented():
    # 1. Drone crossing a solid obstacle at max speed (3.0) in 1 env.step()
    env = SwarmEnv(seed=1)
    env.curriculum_ep = 0
    env.reset(seed=1)
    for i, d in enumerate(env.drones):
        d.pos = np.array([-10.0 + i * 2.0, -10.0])
        d.vel = np.zeros(2)
    env.obstacles = np.array([[0.0, 0.0]])
    env.drones[0].pos = np.array([-1.6, 0.0])
    env.drones[0].vel = np.array([3.0, 0.0])  # would jump to +1.4 without substeps!

    env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    assert env.obstacle_collisions >= 1
    assert env.drones[0].pos[0] < 0.0  # bounced back instead of tunnelling through!

    # 2. Two drones crossing paths head-on at max speed (3.0 vs -3.0)
    env.reset(seed=2)
    for i, d in enumerate(env.drones):
        d.pos = np.array([-10.0 + i * 2.0, -10.0])
        d.vel = np.zeros(2)
    env.obstacles = np.zeros((0, 2))
    env.drones[0].pos = np.array([-1.0, 0.0])
    env.drones[0].vel = np.array([3.0, 0.0])
    env.drones[1].pos = np.array([1.0, 0.0])
    env.drones[1].vel = np.array([-3.0, 0.0])

    env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    assert env.drone_collisions >= 1
    assert env.drones[0].pos[0] < env.drones[1].pos[0]  # did not pass through each other!


def test_fair_simultaneous_target_attribution():
    env = SwarmEnv(seed=3)
    env.curriculum_ep = 0
    env.reset(seed=3)
    env.obstacles = np.zeros((0, 2))
    env.targets = np.array([[0.0, 0.0]])
    for i, d in enumerate(env.drones):
        d.pos = np.array([-10.0 + i * 2.0, -10.0])
        d.vel = np.zeros(2)

    # Drone 2 is closer to target 0 than Drone 0 (lower ID)
    env.drones[0].pos = np.array([1.0, 0.0])
    env.drones[2].pos = np.array([0.2, 0.0])

    _, rewards, _ = env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    assert 0 in env.global_targets_reached
    assert (2, 0) in env.targets_reached
    assert rewards[2] > rewards[0] + TARGET_REWARD * 0.5
    assert env.duplicate_visits == 1


def test_return_phase_home_goal_and_no_task_reallocation():
    env = SwarmEnv(seed=4)
    env.curriculum_ep = 0
    env.reset(seed=4)
    env.obstacles = np.zeros((0, 2))
    for i, d in enumerate(env.drones):
        d.pos = np.array([-10.0 + i * 2.0, -10.0])
        d.vel = np.zeros(2)

    # Complete all targets -> mission enters RETURN
    for ti, tgt in enumerate(env.targets):
        env.drones[ti].pos = tgt.copy()
    s, rewards, _ = env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    assert env.planner.state.phase is MissionPhase.RETURN

    # Every alive drone must now receive HOME [0, 0] as its goal
    for i, d in enumerate(env.drones):
        if d.alive:
            assert s[i, ObsIdx.GOAL_VALID] == 1.0
            expected = -d.pos / (np.linalg.norm(d.pos) + 1e-8)
            assert np.allclose(s[i, ObsIdx.GOAL_DIRECTION], expected, atol=1e-5)

    # Verify no tasks are allocated during RETURN
    for t in env.planner._engine._tasks.values():
        t.status = TaskStatus.PENDING
    env.planner._engine._run_allocation(step=10, phase=MissionPhase.RETURN)
    assert all(t.status is TaskStatus.PENDING for t in env.planner._engine._tasks.values())


def test_wilson_confidence_intervals_and_edge_cases():
    s_empty = _stats([], is_binary=True)
    assert s_empty["n"] == 0 and s_empty["ci95_low"] == 0.0 and s_empty["ci95_high"] == 0.0

    s_one = _stats([1.0], is_binary=True)
    assert 0.0 <= s_one["ci95_low"] <= s_one["ci95_high"] <= 1.0

    s_zero = _stats([0.0] * 30, is_binary=True)
    assert s_zero["mean"] == 0.0 and s_zero["ci95_low"] == 0.0 and 0.0 < s_zero["ci95_high"] < 0.2

    s_all = _stats([1.0] * 30, is_binary=True)
    assert s_all["mean"] == 1.0 and 0.8 < s_all["ci95_low"] < 1.0 and s_all["ci95_high"] == 1.0

    s_mid = _stats([1.0] * 15 + [0.0] * 15, is_binary=True)
    assert s_mid["interval_type"] == "wilson_95"
    assert 0.3 < s_mid["ci95_low"] < 0.5 < s_mid["ci95_high"] < 0.7


def test_resumable_training_and_consistent_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr("training.trainer.WARMUP_STEPS", 40)
    monkeypatch.setattr("training.trainer.BATCH", 16)
    monkeypatch.setattr("training.trainer.SAVE_EVERY", 2)
    monkeypatch.setattr("training.trainer.EVAL_EVERY", 2)

    ckpt_dir = str(tmp_path / "run1")
    t1 = Trainer(seed=77, max_episodes=2, checkpoint_dir=ckpt_dir)
    t1.train()

    latest_dir = os.path.join(ckpt_dir, "latest")
    assert os.path.exists(os.path.join(latest_dir, "training_state.pt"))
    assert os.path.exists(os.path.join(latest_dir, "replay_buffer.pt"))
    assert os.path.exists(os.path.join(ckpt_dir, "training_log.csv"))
    assert os.path.exists(os.path.join(ckpt_dir, "training_curves.png"))

    # Resume to episode 4
    t2 = Trainer(seed=77, max_episodes=4, checkpoint_dir=ckpt_dir)
    resumed_ep = t2.resume_from(latest_dir)
    assert resumed_ep == 2
    assert len(t2.buf) == len(t1.buf)
    assert t2.total_steps == t1.total_steps
    t2.train()
    assert len(t2.training_records) == 4
