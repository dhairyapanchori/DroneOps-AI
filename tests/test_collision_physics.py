"""Tests for 2D collision-aware physics, boundaries, rewards, and checkpoint physics versioning."""

import json
import os
import numpy as np
import pytest

import utils.config as cfg
from core.drone import Drone
from env.swarm_env import SwarmEnv
from ml.gnn.swarm_gnn import SwarmGNN
from ml.marl.actor import SACActorNet
from ml.marl.critic import SACCriticNet
from ml.meta.meta_adapter import MetaAdapter
from ml.transformer.mission_transformer import MissionTransformer
from utils.checkpoints import load_checkpoints, save_checkpoints


def _zero_all(env):
    for d in env.drones:
        d.vel = np.zeros(2)


def test_drone_obstacle_collision_and_penetration_resolution():
    env = SwarmEnv(seed=42)
    env.curriculum_ep = 0
    env.reset()
    _zero_all(env)
    # Place drones far apart so no drone-drone collision occurs
    for i, d in enumerate(env.drones):
        d.pos = np.array([-10.0 + i * 2.0, -10.0])
    env.obstacles = np.array([[0.0, 0.0]])
    env.targets = np.array([[8.0, 8.0]])

    # Place drone 0 just outside obstacle body moving into it
    env.drones[0].pos = np.array([1.5, 0.0])
    env.drones[0].vel = np.array([-0.5, 0.5])

    _, rewards, _ = env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    d0 = env.drones[0]
    min_dist = cfg.DRONE_RADIUS + cfg.OBSTACLE_BODY_RADIUS

    n_out = (d0.pos - env.obstacles[0]) / np.linalg.norm(d0.pos - env.obstacles[0])
    assert np.linalg.norm(d0.pos - env.obstacles[0]) >= min_dist - 1e-6
    assert np.dot(d0.vel, n_out) > 0.0  # normal velocity reflected outward
    assert d0.vel[1] > 0.0  # tangential upward motion preserved
    assert env.obstacle_collisions == 1
    assert env.drone_collisions == 0
    assert np.isfinite(rewards).all()


def test_exact_obstacle_center_overlap_no_nan():
    env = SwarmEnv(seed=7)
    env.curriculum_ep = 0
    env.reset()
    _zero_all(env)
    for i, d in enumerate(env.drones):
        d.pos = np.array([-10.0 + i * 2.0, -10.0])
    env.obstacles = np.array([[2.0, 2.0]])
    env.drones[0].pos = np.array([2.0, 2.0])  # exact centre

    s, rewards, _ = env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    assert np.isfinite(env.drones[0].pos).all()
    assert np.isfinite(env.drones[0].vel).all()
    assert np.isfinite(s).all()
    assert np.isfinite(rewards).all()
    assert np.linalg.norm(env.drones[0].pos - env.obstacles[0]) >= cfg.DRONE_RADIUS + cfg.OBSTACLE_BODY_RADIUS - 1e-6


def test_symmetric_drone_drone_collision_and_exact_overlap():
    env = SwarmEnv(seed=11)
    env.curriculum_ep = 0
    env.reset()
    _zero_all(env)
    for i, d in enumerate(env.drones):
        d.pos = np.array([-10.0 + i * 2.5, -10.0])
    env.obstacles = np.zeros((0, 2))

    # Head-on collision between drone 0 and drone 1
    env.drones[0].pos = np.array([-0.5, 0.0])
    env.drones[0].vel = np.array([0.4, 0.0])
    env.drones[1].pos = np.array([0.5, 0.0])
    env.drones[1].vel = np.array([-0.4, 0.0])

    env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    dist = np.linalg.norm(env.drones[1].pos - env.drones[0].pos)
    assert dist >= 2.0 * cfg.DRONE_RADIUS - 1e-6
    # Symmetric opposite velocities after head-on bounce
    assert np.isclose(env.drones[0].vel[0], -env.drones[1].vel[0], atol=1e-5)
    assert env.drones[0].vel[0] < 0.0 and env.drones[1].vel[0] > 0.0
    assert env.drone_collisions == 1

    # Exact overlap between drone 2 and drone 3
    env.drones[2].pos = np.array([5.0, 5.0])
    env.drones[3].pos = np.array([5.0, 5.0])
    env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    dist_23 = np.linalg.norm(env.drones[3].pos - env.drones[2].pos)
    assert dist_23 >= 2.0 * cfg.DRONE_RADIUS - 1e-6
    assert np.isfinite(env.drones[2].pos).all() and np.isfinite(env.drones[3].pos).all()


def test_boundary_and_corner_collision_respects_drone_radius():
    d = Drone(0)
    d.pos = np.array([cfg.WORLD_BOUND + 1.0, cfg.WORLD_BOUND + 1.0])
    d.vel = np.array([2.0, 2.0])
    d.step(np.zeros(cfg.ACTION_DIM, dtype=np.float32))

    limit = cfg.WORLD_BOUND - cfg.DRONE_RADIUS
    assert np.isclose(d.pos[0], limit)
    assert np.isclose(d.pos[1], limit)
    assert d.vel[0] < 0.0 and d.vel[1] < 0.0


def test_clear_path_and_sustained_contact_deduplication():
    env = SwarmEnv(seed=99)
    env.curriculum_ep = 0
    env.reset()
    _zero_all(env)
    for i, d in enumerate(env.drones):
        d.pos = np.array([-9.0 + i * 3.0, -9.0])
    env.obstacles = np.array([[0.0, 5.0]])

    # Clear path -> 0 collisions, 0 near-obstacle encounters
    for _ in range(5):
        env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    m_clear = env.episode_metrics()
    assert m_clear["total_collisions"] == 0
    assert m_clear["obstacle_encounters"] == 0
    assert m_clear["collision_free"] is True

    # Near obstacle (inside OBSTACLE_RADIUS=2.0, outside OBSTACLE_BODY_RADIUS+DRONE_RADIUS=1.35)
    env.drones[0].pos = np.array([0.0, 5.0 - 1.6])
    env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    assert env.obstacle_encounters >= 1
    assert env.obstacle_collisions == 0  # near obstacle != physical collision

    # Sustained contact across 2 steps should count as 1 collision event, not 2
    env.drones[0].pos = np.array([0.0, 5.0 - 1.2])
    env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    assert env.obstacle_collisions == 1
    env.drones[0].pos = np.array([0.0, 5.0 - 1.2])
    env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    assert env.obstacle_collisions == 1

    # Reset clears all collision counters
    env.reset(seed=99)
    m_reset = env.episode_metrics()
    assert m_reset["total_collisions"] == 0
    assert m_reset["collision_penalties"] == 0.0


def test_legacy_physics_checkpoint_rejected_by_default(tmp_path):
    actor = SACActorNet(cfg.FUSED_DIM, cfg.ACTION_DIM)
    critic = SACCriticNet(cfg.FUSED_DIM, cfg.ACTION_DIM)
    gnn = SwarmGNN(cfg.STATE_DIM)
    trans = MissionTransformer(cfg.STATE_DIM)
    meta = MetaAdapter(cfg.STATE_DIM)

    ckpt_dir = str(tmp_path / "legacy_phys")
    save_checkpoints(ckpt_dir, actor, critic, gnn, trans, meta)

    # Overwrite physics_version to simulate pre-collision checkpoint
    meta_path = os.path.join(ckpt_dir, "metadata.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["physics_version"] = "soft_only_v0"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(data, f)

    with pytest.raises(ValueError, match="soft_only_v0"):
        load_checkpoints(ckpt_dir, actor, gnn, trans, meta)

    loaded = load_checkpoints(ckpt_dir, actor, gnn, trans, meta, allow_legacy_physics=True)
    assert loaded["is_legacy_physics"] is True
