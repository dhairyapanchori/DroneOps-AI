"""Phase 1 unit tests: action space, observations, representation learning, SAC, rewards, curriculum, evolution."""

import copy
import numpy as np
import torch

import utils.config as cfg
from core.drone import Drone, VEL_SCALE, WORLD_BOUND
from env.swarm_env import SwarmEnv, OBSTACLE_RADIUS, TARGET_RADIUS, TARGET_REWARD
from ml.meta.meta_adapter import MetaAdapter
from ml.gnn.swarm_gnn import SwarmGNN
from ml.transformer.mission_transformer import MissionTransformer
from ml.marl.actor import SACActorNet
from ml.evolution.evolution_engine import EvolutionEngine
from training.trainer import Trainer


def test_action_space_and_movement():
    assert cfg.ACTION_DIM == 2
    assert cfg.TARGET_ENTROPY == -2.0

    # Both X and Y action dimensions must drive movement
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

    # Energy drain matches 2D control norm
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
    assert cfg.FUSED_DIM == 148
    assert np.all(np.isfinite(s))
    assert np.all(s >= -1.0001) and np.all(s <= 1.0001)

    # Check velocity normalization with max clipped velocity
    d = env.drones[0]
    d.vel = np.array([3.0, -3.0])
    obs = d.state(env.neighbors(d), env.obstacles, env.targets)
    assert np.isclose(obs[2], 3.0 / VEL_SCALE)
    assert np.isclose(obs[3], -3.0 / VEL_SCALE)
    assert obs[5] == 1.0  # alive bit

    # Kill drone 1 and verify dead-drone observation vs missing-neighbour padding
    env.drones[1].alive = False
    s2 = env.states()
    assert np.all(s2[1] == 0.0)
    assert s2[1, 5] == 0.0  # dead bit
    # Drone 0 has 4 alive neighbours + 1 dead neighbour padded with 1.0
    assert np.isclose(s2[0, 10], 1.0)
    # Alive mask matches drone states
    assert list(env.alive_mask()) == [True, False, True, True, True, True]


def test_representation_networks_and_masks():
    B, N, D = 4, cfg.NUM_DRONES, cfg.STATE_DIM
    meta = MetaAdapter(D)
    gnn = SwarmGNN(D)
    trans = MissionTransformer(D)

    x = torch.randn(B, N, D)
    mask = torch.tensor([[True, False, True, True, True, True]] * B)

    # Single-episode shape
    m_single = meta(x[0], mask=mask[0])
    g_single = gnn(m_single, mask=mask[0])
    t_single = trans(m_single, mask=mask[0])
    assert m_single.shape == (N, D)
    assert g_single.shape == (N, 64)
    assert t_single.shape == (N, 64)

    # Dead drone outputs are zeroed
    assert torch.all(m_single[1] == 0)
    assert torch.all(g_single[1] == 0)
    assert torch.all(t_single[1] == 0)

    # Batched & all-dead edge case (no NaNs)
    all_dead = torch.zeros(B, N, dtype=torch.bool)
    t_dead = trans(x, mask=all_dead)
    assert torch.isfinite(t_dead).all()
    assert torch.all(t_dead == 0)


def test_sac_gradient_flow_and_time_limit_truncation():
    trainer = Trainer()
    # Verify representation networks are trainable
    assert all(p.requires_grad for p in trainer.meta.parameters())
    assert all(p.requires_grad for p in trainer.gnn.parameters())
    assert all(p.requires_grad for p in trainer.trans.parameters())

    # Verify time-limit truncation vs genuine termination
    env = trainer.env
    env.curriculum_ep = 0
    env.reset()
    for _ in range(cfg.MAX_STEPS):
        _, _, done = env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    assert done is True
    assert env.truncated is True
    assert not np.any(env.terminated)  # all drones alive -> not terminated

    # Seed buffer and run one SAC update
    s = env.reset()
    for _ in range(cfg.WARMUP_STEPS + 10):
        a = np.random.uniform(-1, 1, (cfg.NUM_DRONES, cfg.ACTION_DIM)).astype(np.float32)
        ns, r, d = env.step(a)
        trainer.buf.add(s, a, r / cfg.REWARD_SCALE, ns, env.terminated.astype(np.float32))
        s = env.reset() if d else ns

    meta_before = copy.deepcopy(trainer.meta.state_dict())
    meta_tgt_before = copy.deepcopy(trainer.meta_target.state_dict())

    c_loss, a_loss, alpha, alpha_loss = trainer._update()
    assert np.isfinite(c_loss) and np.isfinite(a_loss)
    assert np.isfinite(alpha) and np.isfinite(alpha_loss)

    # Online meta updated, target meta soft-updated
    meta_changed = any(
        not torch.equal(meta_before[k], v) for k, v in trainer.meta.state_dict().items()
    )
    tgt_changed = any(
        not torch.equal(meta_tgt_before[k], v) for k, v in trainer.meta_target.state_dict().items()
    )
    assert meta_changed
    assert tgt_changed


def test_reward_global_first_touch_and_obstacles():
    env = SwarmEnv()
    env.curriculum_ep = 0
    env.reset()
    env.targets = np.array([[0.0, 0.0]])
    env.obstacles = np.array([[5.0, 5.0]])

    # Put drone 0 and drone 1 both on target 0
    for d in env.drones:
        d.pos = np.array([10.0, 10.0])
    env.drones[0].pos = np.array([0.0, 0.0])
    env.drones[1].pos = np.array([0.1, 0.0])

    env._process_target_completions()
    r0 = env._reward(env.drones[0])
    r1 = env._reward(env.drones[1])
    assert 0 in env.global_targets_reached
    assert r0 > r1 + TARGET_REWARD * 0.5  # only drone 0 gets global first-touch bonus
    assert env.duplicate_visits == 1

    # Put drone 2 inside obstacle radius
    env.drones[2].pos = np.array([5.0, 5.0])
    env._reward(env.drones[2])
    assert env.near_obstacle_steps == 1


def test_curriculum_default_and_evolution_optimizer_identity():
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

    # Evolution must update actor weights in-place so actor_opt stays bound
    actor = SACActorNet(cfg.FUSED_DIM, cfg.ACTION_DIM)
    opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    opt_param_ids = {id(p) for g in opt.param_groups for p in g["params"]}

    evo = EvolutionEngine(actor, pop_size=3, sigma=0.05)
    calls = {"n": 0}

    def fake_fitness(cand):
        calls["n"] += 1
        # Force first mutant to win
        return 10.0 if calls["n"] == 2 else 1.0

    best_actor, best_score, improved = evo.evolve(fake_fitness)
    assert improved is True
    assert best_actor is actor
    assert best_score == 10.0
    after_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert opt_param_ids == after_ids
