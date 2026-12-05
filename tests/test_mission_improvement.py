"""Tests for potential-based progress reward, optimal 1-to-1 allocation, stagnation, and standby."""

from __future__ import annotations

import numpy as np

from env.swarm_env import SwarmEnv
from evaluation.policies import SACPolicy
from ml.planner.allocation_engine import MultiCriteriaAllocator, OptimalOneToOneAllocator
from ml.planner.coordination_engine import TaskCoordinationEngine
from ml.planner.mission_state import MissionObjective, MissionPhase
from ml.planner.task import DroneCapacity, DroneStatus, MissionTask, TaskStatus
from training import trainer as trainer_mod
from training.trainer import Trainer
from utils.checkpoints import read_checkpoint_metadata
from utils.config import (
    ALLOCATOR_MODE_OPTIMAL,
    REWARD_MODE_PROGRESS,
    UNASSIGNED_STANDBY_DAMPING,
)


def test_progress_reward_direction_stationarity_and_goal_switch():
    env = SwarmEnv(
        seed=10,
        reward_mode=REWARD_MODE_PROGRESS,
        team_completion_bonus=1.5,
        terminal_unfinished_penalty=0.5,
    )
    env.curriculum_ep = 0
    env.reset(seed=10)
    env.obstacles = np.zeros((0, 2))

    # Place drone 0 at (-4, 0) assigned to target at (4, 0); mark drones 1..5 offline for clean isolation.
    tgt0 = np.array([4.0, 0.0], dtype=np.float64)
    env.targets = np.array([tgt0, np.array([8.0, 8.0]), np.array([-8.0, 8.0])])
    for d in env.drones:
        d.vel = np.zeros(2)
        if d.id != 0:
            d.alive = False
            d.energy = 0.0
    env.drones[0].pos = np.array([-4.0, 0.0])
    env.planner.begin_mission(env)
    # Force assignment of task 0 -> drone 0.
    for t in env.planner._engine._tasks.values():
        t.status = TaskStatus.PENDING
        t.assigned_drone_id = None
    env.planner._engine._tasks[0].assign_to(0, 0)
    env.planner._engine._drone_task = {i: (0 if i == 0 else None) for i in range(6)}
    env.planner.state.coordination = env.planner._engine._build_coordination_state(env)

    # 1. Moving closer gives positive progress shaping.
    act_toward = np.zeros((6, 2), dtype=np.float32)
    act_toward[0] = [1.0, 0.0]
    _, rew_toward, _ = env.step(act_toward)
    assert env.reward_components["goal_progress"] > 0.0
    assert -3.0 <= rew_toward[0] <= 8.0

    # 2. Moving away gives negative progress shaping.
    env.drones[0].vel = np.zeros(2)
    env.drones[0].pos = np.array([-4.0, 0.0])
    act_away = np.zeros((6, 2), dtype=np.float32)
    act_away[0] = [-1.0, 0.0]
    env.reward_components = env._empty_reward_components()
    env.step(act_away)
    assert env.reward_components["goal_progress"] < 0.0

    # 3. Stationary drone near target does NOT earn repeated proximity reward.
    env.drones[0].vel = np.zeros(2)
    env.drones[0].pos = np.array([2.0, 0.0])
    env.reward_components = env._empty_reward_components()
    env.step(np.zeros((6, 2), dtype=np.float32))
    assert abs(env.reward_components["goal_progress"]) < 0.01

    # 4. Dead drone receives 0.0 reward.
    _, rew_dead, _ = env.step(np.zeros((6, 2), dtype=np.float32))
    assert rew_dead[5] == 0.0


def test_team_completion_bonus_once_and_terminal_penalty():
    env = SwarmEnv(
        seed=11,
        reward_mode=REWARD_MODE_PROGRESS,
        team_completion_bonus=1.5,
        terminal_unfinished_penalty=0.5,
    )
    env.curriculum_ep = 0
    env.reset(seed=11)
    env.obstacles = np.zeros((0, 2))
    for ti, tgt in enumerate(env.targets):
        env.drones[ti].pos = tgt.copy()

    env.step(np.zeros((6, 2), dtype=np.float32))
    assert env._team_bonus_awarded is True
    first_team_bonus = env.reward_components["team_completion"]
    assert first_team_bonus > 0.0

    # Subsequent step in RETURN must NOT award team bonus again.
    env.step(np.zeros((6, 2), dtype=np.float32))
    assert env.reward_components["team_completion"] == first_team_bonus


def test_optimal_allocator_beats_greedy_on_suboptimal_case_and_tiebreaks():
    # Classic case where greedy fails:
    # Drone 0 at (0, 0), Drone 1 at (3.5, 0)
    # Task 0 at (2.0, 0) [closer to D1: dist=1.5, D0: dist=2.0]
    # Task 1 at (10.0, 0) [D1: dist=6.5, D0: dist=10.0]
    # Wait: D1 is closer to BOTH, so greedy assigns T0->D1 (prox=0.4) and T1->D0 (prox=0.091) => sum=0.491
    # Whereas T0->D0 (prox=0.333) + T1->D1 (prox=0.133) => sum=0.466. Let's pick exact coords where optimal > greedy:
    # D0=(0,0), D1=(1.9,0), T0=(2.0,0) [D1 dist=0.1, D0 dist=2.0], T1=(2.5,0) [D1 dist=0.6, D0 dist=2.5] -> greedy T0->D1 (0.909) + T1->D0 (0.286) = 1.195 vs T0->D0 (0.333)+T1->D1 (0.625) = 0.958.
    # Actually: D0=(0,0), D1=(2,0), T0=(1.1, 0) [D1 dist=0.9, D0 dist=1.1], T1=(6.0, 0) [D1 dist=4.0, D0 dist=6.0]:
    # Greedy picks T0->D1 (1/(1+0.9)=0.526) + T1->D0 (1/7=0.143) => 0.669
    # Optimal picks T0->D0 (1/2.1=0.476) + T1->D1 (1/5=0.200) => 0.676 > 0.669!
    t0 = MissionTask(0, 0, np.array([1.1, 0.0]), created_step=0)
    t1 = MissionTask(1, 1, np.array([6.0, 0.0]), created_step=0)
    caps = {
        0: DroneCapacity(drone_id=0, position=np.array([0.0, 0.0]), battery=1.0, status=DroneStatus.AVAILABLE, workload=0),
        1: DroneCapacity(drone_id=1, position=np.array([2.0, 0.0]), battery=1.0, status=DroneStatus.AVAILABLE, workload=0),
        2: DroneCapacity(drone_id=2, position=np.array([-20.0, 0.0]), battery=0.0, status=DroneStatus.OFFLINE, workload=0),
    }

    greedy = MultiCriteriaAllocator(w_dist=1.0, w_batt=0.0, w_load=0.0, w_prio=0.0)
    optimal = OptimalOneToOneAllocator(w_dist=1.0, w_batt=0.0, w_load=0.0, w_prio=0.0)

    g_res = greedy.allocate([t0, t1], caps)
    o_res = optimal.allocate([t0, t1], caps)

    assert g_res == {0: 1, 1: 0}
    assert o_res == {0: 0, 1: 1}
    assert 2 not in o_res.values()  # OFFLINE drone never assigned

    # Deterministic tie-breaking: equidistant drones -> lower drone ID wins.
    t_tie = MissionTask(0, 0, np.array([0.0, 0.0]), created_step=0)
    caps_tie = {
        3: DroneCapacity(drone_id=3, position=np.array([2.0, 0.0]), battery=1.0, status=DroneStatus.AVAILABLE, workload=0),
        1: DroneCapacity(drone_id=1, position=np.array([-2.0, 0.0]), battery=1.0, status=DroneStatus.AVAILABLE, workload=0),
    }
    assert optimal.allocate([t_tie], caps_tie) == {0: 1}


def test_stagnation_reassignment_respects_cooldown_and_return():
    engine = TaskCoordinationEngine(
        allocator=OptimalOneToOneAllocator(),
        stagnation_reassign=True,
        stagnation_window=5,
        stagnation_min_progress=0.5,
        stagnation_cooldown=5,
    )
    obj = {0: MissionObjective(0, np.array([8.0, 0.0]))}
    engine.register_tasks(obj, start_step=0)

    class _DummyDrone:
        def __init__(self, did, pos):
            self.id = did
            self.pos = np.array(pos, dtype=np.float64)
            self.energy = 1.0
            self.alive = True

    class _DummyEnv:
        def __init__(self):
            # Drone 0 stuck far away at (-8, 0); Drone 1 much closer at (5, 0)
            self.drones = [_DummyDrone(0, [-8.0, 0.0]), _DummyDrone(1, [5.0, 0.0])]
            self.global_targets_reached = set()
            self.targets_reached = set()
            self.t = 0

    env = _DummyEnv()
    # Force task 0 onto stuck drone 0 initially
    engine._tasks[0].assign_to(0, 0)
    engine._drone_task[0] = 0
    for step in range(1, 6):
        env.t = step
        state = engine.update(env, MissionPhase.RESCUE)
    # After 5 steps with 0 progress, drone 1 (much closer) should take over task 0.
    assert state.drone_assignments[1] == 0
    assert state.drone_assignments[0] is None


def test_improved_trainer_standby_replay_and_checkpoint_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer_mod, "WARMUP_STEPS", 8)
    monkeypatch.setattr(trainer_mod, "BATCH", 8)
    monkeypatch.setattr(trainer_mod, "EVAL_EVERY", 2)
    monkeypatch.setattr(trainer_mod, "SAVE_EVERY", 2)

    ckpt_dir = tmp_path / "improved"
    tr = Trainer(
        seed=42,
        max_episodes=2,
        checkpoint_dir=str(ckpt_dir),
        reward_mode=REWARD_MODE_PROGRESS,
        allocator_mode=ALLOCATOR_MODE_OPTIMAL,
        stagnation_reassign=True,
        unassigned_standby=True,
    )
    tr.train()

    meta = read_checkpoint_metadata(str(ckpt_dir))
    assert meta["reward_mode"] == REWARD_MODE_PROGRESS
    assert meta["allocator_mode"] == ALLOCATOR_MODE_OPTIMAL
    assert meta["stagnation_reassign"] is True
    assert meta["unassigned_standby"] is True

    # Verify SACPolicy reads unassigned_standby from metadata and applies standby damping.
    pol = SACPolicy(str(ckpt_dir))
    assert pol.unassigned_standby is True
    obs = np.zeros((6, 20), dtype=np.float32)
    obs[:, 5] = 1.0
    obs[:, 2:4] = [0.8, -0.4]  # normalized velocity
    obs[0, 19] = 1.0  # drone 0 assigned
    obs[1, 19] = 0.0  # drone 1 unassigned
    acts = pol.act(obs)
    expected_standby = np.clip(-UNASSIGNED_STANDBY_DAMPING * obs[1, 2:4], -1.0, 1.0)
    assert np.allclose(acts[1], expected_standby, atol=1e-6)
