"""Phase 3 comprehensive tests: ReplayBuffer, Actor/Critic, Planner phases, History replay."""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")

import utils.config as cfg
from env.swarm_env import SwarmEnv
from ml.marl.actor import SACActorNet
from ml.marl.critic import SACCriticNet
from ml.planner.mission_planner import MissionPlanner
from ml.planner.mission_state import MissionPhase
from ml.planner.allocation_engine import MultiCriteriaAllocator
from ml.planner.task import DroneCapacity, DroneStatus, MissionTask
from training.trainer import Trainer
from utils.replay_buffer import ReplayBuffer


def test_replay_buffer_add_capacity_and_sample():
    buf = ReplayBuffer(size=5)
    for i in range(8):
        s = np.full((cfg.NUM_DRONES, cfg.STATE_DIM), float(i), dtype=np.float32)
        a = np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32)
        r = np.ones(cfg.NUM_DRONES, dtype=np.float32)
        ns = s + 1.0
        d = np.zeros(cfg.NUM_DRONES, dtype=np.float32)
        buf.add(s, a, r, ns, d)

    assert len(buf) == 5
    s_b, a_b, r_b, ns_b, d_b = buf.sample(3)
    assert s_b.shape == (3 * cfg.NUM_DRONES, cfg.STATE_DIM)
    assert a_b.shape == (3 * cfg.NUM_DRONES, cfg.ACTION_DIM)
    assert r_b.shape == (3 * cfg.NUM_DRONES, 1)
    assert ns_b.shape == (3 * cfg.NUM_DRONES, cfg.STATE_DIM)
    assert d_b.shape == (3 * cfg.NUM_DRONES, 1)


def test_actor_and_critic_outputs():
    actor = SACActorNet(cfg.FUSED_DIM, cfg.ACTION_DIM)
    critic = SACCriticNet(cfg.FUSED_DIM, cfg.ACTION_DIM)

    x = torch.randn(cfg.NUM_DRONES, cfg.FUSED_DIM)
    action, logp = actor.sample(x)
    det = actor.deterministic(x)
    assert action.shape == (cfg.NUM_DRONES, cfg.ACTION_DIM)
    assert det.shape == (cfg.NUM_DRONES, cfg.ACTION_DIM)
    assert logp.shape == (cfg.NUM_DRONES, 1)
    assert torch.all(action >= -1.0) and torch.all(action <= 1.0)
    assert torch.all(det >= -1.0) and torch.all(det <= 1.0)
    assert torch.isfinite(logp).all()

    q1, q2 = critic(x, action)
    q1_only = critic.q1_only(x, action)
    assert q1.shape == (cfg.NUM_DRONES, 1)
    assert q2.shape == (cfg.NUM_DRONES, 1)
    assert torch.allclose(q1, q1_only)


def test_planner_phases_and_low_battery_allocator():
    env = SwarmEnv()
    env.curriculum_ep = 0
    env.reset()
    planner = MissionPlanner()
    planner.begin_mission(env)

    # Low energy triggers RETURN phase
    for d in env.drones:
        d.energy = 0.10
    state = planner.update(env)
    assert state.phase == MissionPhase.RETURN

    # All dead triggers IDLE phase
    for d in env.drones:
        d.alive = False
    state = planner.update(env)
    assert state.phase == MissionPhase.IDLE

    # MultiCriteriaAllocator prefers healthy drone over low-battery drone at same distance
    alloc = MultiCriteriaAllocator(w_dist=1.0, w_batt=0.5, w_load=0.3)
    task = MissionTask(task_id=0, objective_id=0, position=np.array([0.0, 0.0]))
    caps = {
        0: DroneCapacity(0, DroneStatus.LOW_BATTERY, np.array([1.0, 0.0]), battery=0.1),
        1: DroneCapacity(1, DroneStatus.AVAILABLE, np.array([1.0, 0.0]), battery=0.9),
        2: DroneCapacity(2, DroneStatus.OFFLINE, np.array([0.0, 0.0]), battery=0.0),
    }
    res = alloc.allocate([task], caps)
    assert res[0] == 1


def test_training_dashboard_historical_episode_replay_isolation():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from visualization.training_dashboard import TrainingDashboard

    trainer = Trainer()
    dash = TrainingDashboard(trainer)
    try:
        for ep in range(1, 4):
            trainer.current_ep = ep
            trainer.env.curriculum_ep = ep - 1
            trainer.env.reset()
            for _ in range(3):
                trainer.env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
            trainer.metrics.log(reward=float(ep))
        # Trigger finalization of episode 3
        trainer.current_ep = 4
        trainer.env.reset()

        assert len(dash._replay_history) == 3
        ep_nums = [hist[0]["ep"] for hist in dash._replay_history]
        assert ep_nums == [0, 1, 2]

        # Selecting history index 0 shows Episode 0 without altering newer episodes
        dash._replay_mode = "History"
        dash._selected_history_idx = 0
        dash._current_buf = None
        dash._render_map_frame()
        assert dash._current_buf is dash._replay_history[0]
        assert len(dash._replay_history) == 3
    finally:
        dash._anim_timer.stop()
        dash._poll_timer.stop()
        dash.win.close()
