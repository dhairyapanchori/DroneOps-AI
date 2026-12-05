"""Targeted tests for initial spawn safety and clearance-based obstacle CPA."""

from __future__ import annotations

import numpy as np
import pytest

from env.swarm_env import SwarmEnv, compute_cpa, validate_spawn_geometry
from utils.config import (
    DRONE_RADIUS,
    NUM_DRONES,
    OBS_CPA_RISK_MAX,
    OBS_CPA_RISK_WEIGHT,
    OBSTACLE_BODY_RADIUS,
    SPAWN_SAFETY_MARGIN,
    WORLD_BOUND,
)


# ── Priority 1: Initial Spawn Safety Tests ───────────────────────────────────


def test_no_initial_overlaps_and_within_world_bounds():
    env = SwarmEnv(seed=100)
    env.curriculum_ep = 225  # Phase 3: 5 obstacles, 6 drones
    min_dd = 2.0 * DRONE_RADIUS + SPAWN_SAFETY_MARGIN
    min_do = DRONE_RADIUS + OBSTACLE_BODY_RADIUS + SPAWN_SAFETY_MARGIN
    drone_limit = WORLD_BOUND - DRONE_RADIUS
    obs_limit = WORLD_BOUND - OBSTACLE_BODY_RADIUS

    for seed in range(5000, 5050):
        env.reset(seed=seed)
        dpos = np.array([d.pos for d in env.drones])
        obs = env.obstacles
        assert dpos.shape == (NUM_DRONES, 2)
        assert len(obs) == 5
        assert np.all(np.abs(dpos) <= drone_limit)
        assert np.all(np.abs(obs) <= obs_limit)

        for i in range(NUM_DRONES):
            for j in range(i + 1, NUM_DRONES):
                assert np.linalg.norm(dpos[i] - dpos[j]) >= min_dd
            for o in obs:
                assert np.linalg.norm(dpos[i] - o) >= min_do

        ok, reason = validate_spawn_geometry(dpos, obs)
        assert ok and reason == "ok"


def test_spawn_seed_reproducibility_and_variation():
    env_a = SwarmEnv(seed=1)
    env_b = SwarmEnv(seed=1)
    env_a.curriculum_ep = 225
    env_b.curriculum_ep = 225

    obs_a1 = env_a.reset(seed=6001)
    dpos_a1 = np.array([d.pos for d in env_a.drones])
    obstacles_a1 = env_a.obstacles.copy()
    targets_a1 = env_a.targets.copy()

    obs_b1 = env_b.reset(seed=6001)
    dpos_b1 = np.array([d.pos for d in env_b.drones])
    obstacles_b1 = env_b.obstacles.copy()
    targets_b1 = env_b.targets.copy()

    assert np.allclose(obs_a1, obs_b1)
    assert np.allclose(dpos_a1, dpos_b1)
    assert np.allclose(obstacles_a1, obstacles_b1)
    assert np.allclose(targets_a1, targets_b1)

    # Different seed produces varied scenario
    env_a.reset(seed=6002)
    dpos_a2 = np.array([d.pos for d in env_a.drones])
    assert not np.allclose(dpos_a1, dpos_a2)


def test_spawn_placement_failure_raises_explicitly():
    # Impossible safety margin cannot fit 6 drones + 5 obstacles in [-8, 8]^2
    env = SwarmEnv(seed=7, spawn_safety_margin=10.0, spawn_max_attempts=5)
    env.curriculum_ep = 225
    with pytest.raises(RuntimeError, match="Failed to generate a valid initial scenario"):
        env.reset(seed=7)


# ── Priority 2: Obstacle CPA & Avoidance Tests ───────────────────────────────


def _make_single_drone_obs_env():
    env = SwarmEnv(
        seed=11,
        include_rel_vel=True,
        obs_cpa_risk_weight=OBS_CPA_RISK_WEIGHT,
        obs_cpa_risk_max=OBS_CPA_RISK_MAX,
    )
    env.curriculum_ep = 0
    env.reset(seed=11)
    for d in env.drones:
        d.alive = False
    env.drones[0].alive = True
    env.obstacles = np.array([[4.0, 0.0]], dtype=np.float64)
    return env


def test_obstacle_cpa_direction_and_calculations():
    obs = np.array([4.0, 0.0])
    zero = np.zeros(2)
    # Approaching directly at 2.0 m/s from x=0 -> reaches x=4 at t=2.0, d_cpa=0.0
    t_hit, d_hit = compute_cpa([0.0, 0.0], [2.0, 0.0], obs, zero, horizon=2.0)
    assert np.isclose(t_hit, 2.0)
    assert np.isclose(d_hit, 0.0)

    # Moving away -> t_cpa clamped to 0.0, d_cpa equals current distance (4.0)
    t_away, d_away = compute_cpa([0.0, 0.0], [-2.0, 0.0], obs, zero, horizon=2.0)
    assert t_away == 0.0
    assert np.isclose(d_away, 4.0)


def test_obstacle_risk_approaching_away_parallel_and_safe_clearance():
    env = _make_single_drone_obs_env()
    d = env.drones[0]

    # 1. Approaching obstacle toward collision -> positive bounded risk
    d.pos = np.array([1.5, 0.0])
    d.vel = np.array([1.5, 0.0])
    env._compute_predictive_risks()
    risk_approach = float(env._step_obs_cpa_risks[0])
    assert 0.0 < risk_approach <= OBS_CPA_RISK_MAX

    # 2. Moving away from obstacle (even inside OBSTACLE_RADIUS=2.0) -> zero CPA & zero prox penalty
    d.pos = np.array([2.2, 0.0])  # dist = 1.8 < OBSTACLE_RADIUS=2.0
    d.vel = np.array([-1.5, 0.0])
    env._compute_predictive_risks()
    assert env._step_obs_cpa_risks[0] == 0.0

    # 3. Moving parallel to obstacle -> approach_speed == 0 -> zero risk
    d.pos = np.array([4.0, -2.5])
    d.vel = np.array([2.0, 0.0])
    env._compute_predictive_risks()
    assert env._step_obs_cpa_risks[0] == 0.0

    # 4. Safe clearance (approaching, but passes well outside obs_min_dist + safe_clearance)
    d.pos = np.array([1.0, 3.0])
    d.vel = np.array([1.5, 0.0])  # closest pass is y=3.0 -> clearance = 3.0 - 1.35 = 1.65 > 0.90
    env._compute_predictive_risks()
    assert env._step_obs_cpa_risks[0] == 0.0


def test_obstacle_high_speed_and_imminent_collision_prediction():
    env = _make_single_drone_obs_env()
    d = env.drones[0]

    # Low-speed imminent collision vs high-speed imminent collision
    d.pos = np.array([2.0, 0.0])
    d.vel = np.array([0.8, 0.0])
    env._compute_predictive_risks()
    risk_slow = float(env._step_obs_cpa_risks[0])

    d.pos = np.array([2.0, 0.0])
    d.vel = np.array([3.0, 0.0])
    env._compute_predictive_risks()
    risk_fast = float(env._step_obs_cpa_risks[0])

    assert risk_fast > risk_slow > 0.0
    assert risk_fast <= OBS_CPA_RISK_MAX
