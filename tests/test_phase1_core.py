"""Phase 1 unit tests: action space, observations, SAC updates, rewards, curriculum."""

import copy
import numpy as np
import torch

import utils.config as cfg
from core.drone import Drone, VEL_SCALE
from env.swarm_env import SwarmEnv, TARGET_REWARD
from training.trainer import Trainer


def test_action_space_and_movement():
    assert cfg.ACTION_DIM == 2
    assert cfg.TARGET_ENTROPY == -2.0

    d_x = Drone(0)
    d_x.pos = np.zeros(2)
    d_x.vel = np.zeros(2)
    d_x.step(np.array([1.0, 0.0], dtype=np.float32))
    assert d_x.vel[0] > 0.0 and d_x.vel[1] == 0.0
    assert d_x.pos[0] > 0.0 and d_x.pos[1] == 0.0

    d_y = Drone(1)
    d_y.pos = np.zeros(2)
    d_y.vel = np.zeros(2)
    d_y.step(np.array([0.0, -1.0], dtype=np.float32))
    assert d_y.vel[1] < 0.0 and d_y.vel[0] == 0.0
    assert d_y.pos[1] < 0.0 and d_y.pos[0] == 0.0

    expected_energy = 1.0 - np.linalg.norm([1.0, 0.0]) * 0.001
    assert np.isclose(d_x.energy, expected_energy, atol=1e-6)


def test_energy_depletion_kills_drone():
    d = Drone(0)
    d.energy = 0.0005
    d.step(np.array([1.0, 0.0], dtype=np.float32))
    assert d.energy == 0.0
    assert d.alive is False


def test_observation_shape_normalization_and_masks():
    env = SwarmEnv()
    env.curriculum_ep = 0
    s = env.reset()
    assert s.shape == (cfg.NUM_DRONES, cfg.STATE_DIM)
    assert cfg.STATE_DIM == 20
    assert np.all(np.isfinite(s))
    assert np.all(s >= -1.0001) and np.all(s <= 1.0001)

    d = env.drones[0]
    d.vel = np.array([3.0, -3.0])
    obs = d.state(env.neighbors(d), env.obstacles, env.targets)
    assert np.isclose(obs[2], 3.0 / VEL_SCALE)
    assert np.isclose(obs[3], -3.0 / VEL_SCALE)
    assert obs[5] == 1.0

    env.drones[1].alive = False
    s2 = env.states()
    assert np.all(s2[1] == 0.0)
    assert s2[1, 5] == 0.0
    assert np.isclose(s2[0, 10], 1.0)
    assert list(env.alive_mask()) == [True, False, True, True, True, True]


def test_sac_gradient_flow_and_time_limit_truncation():
    trainer = Trainer()
    assert all(p.requires_grad for p in trainer.actor.parameters())
    assert all(p.requires_grad for p in trainer.critic.parameters())
    assert all(not p.requires_grad for p in trainer.critic_target.parameters())

    env = trainer.env
    env.curriculum_ep = 0
    env.reset()
    for _ in range(cfg.MAX_STEPS):
        _, _, done = env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    assert done is True
    assert env.truncated is True
    assert not np.any(env.terminated)

    s = env.reset()
    for _ in range(cfg.WARMUP_STEPS + 10):
        a = np.random.uniform(-1, 1, (cfg.NUM_DRONES, cfg.ACTION_DIM)).astype(np.float32)
        ns, r, d = env.step(a)
        trainer.buf.add(s, a, r / cfg.REWARD_SCALE, ns, env.terminated.astype(np.float32))
        s = env.reset() if d else ns

    actor_before = copy.deepcopy(trainer.actor.state_dict())
    critic_tgt_before = copy.deepcopy(trainer.critic_target.state_dict())

    c_loss, a_loss, alpha, alpha_loss = trainer._update()
    assert np.isfinite(c_loss) and np.isfinite(a_loss)
    assert np.isfinite(alpha) and np.isfinite(alpha_loss)

    assert any(not torch.equal(actor_before[k], v) for k, v in trainer.actor.state_dict().items())
    assert any(not torch.equal(critic_tgt_before[k], v) for k, v in trainer.critic_target.state_dict().items())


def test_reward_global_first_touch_and_obstacles():
    env = SwarmEnv()
    env.curriculum_ep = 0
    env.reset()
    env.targets = np.array([[0.0, 0.0]])
    env.obstacles = np.array([[5.0, 5.0]])

    for d in env.drones:
        d.pos = np.array([10.0, 10.0])
    env.drones[0].pos = np.array([0.0, 0.0])
    env.drones[1].pos = np.array([0.1, 0.0])

    env._process_target_completions()
    r0 = env._reward(env.drones[0])
    r1 = env._reward(env.drones[1])
    assert 0 in env.global_targets_reached
    assert r0 > r1 + TARGET_REWARD * 0.5
    assert env.duplicate_visits == 1

    env.drones[2].pos = np.array([5.0, 5.0])
    env._reward(env.drones[2])
    assert env.near_obstacle_steps == 1


def test_curriculum_default_schedule():
    assert cfg.DEMO_FAST_CURRICULUM is False
    env = SwarmEnv()
    env.curriculum_ep = 0
    assert env._curriculum_phase() == 0
    env.curriculum_ep = 75
    assert env._curriculum_phase() == 1
    env.curriculum_ep = 150
    assert env._curriculum_phase() == 2
    env.curriculum_ep = 225
    assert env._curriculum_phase() == 3
