"""Tests for Phase 1: Goal-conditioned MissionPlanner integration with observations & SAC."""

import numpy as np
import torch

import utils.config as cfg
from env.swarm_env import SwarmEnv
from evaluation.policies import ObsIdx
from ml.planner.task import TaskStatus
from training.trainer import Trainer


def test_assigned_target_enters_observation_and_direction():
    env = SwarmEnv(seed=42)
    env.curriculum_ep = 0
    s = env.reset(seed=42)
    assert s.shape == (cfg.NUM_DRONES, cfg.STATE_DIM)

    # At least one drone must have a valid assigned target immediately after reset
    assigned = [d.id for d in env.drones if env.assigned_target_id(d.id) is not None]
    assert len(assigned) == len(env.targets)

    did = assigned[0]
    tid = env.assigned_target_id(did)
    assert s[did, ObsIdx.ASSIGNMENT_VALID] == 1.0

    # Observation direction must point toward the assigned target
    expected_dir = env.targets[tid] - env.drones[did].pos
    expected_dir = expected_dir / (np.linalg.norm(expected_dir) + 1e-8)
    assert np.allclose(s[did, ObsIdx.ASSIGNED_TGT_DIR], expected_dir, atol=1e-5)

    # Unassigned alive drones must have assignment_valid=0 and zero target dir
    unassigned = [d.id for d in env.drones if env.assigned_target_id(d.id) is None and d.alive]
    assert len(unassigned) > 0
    uid = unassigned[0]
    assert s[uid, ObsIdx.ASSIGNMENT_VALID] == 0.0
    assert s[uid, ObsIdx.ASSIGNED_TGT_DIST] == 1.0
    assert np.allclose(s[uid, ObsIdx.ASSIGNED_TGT_DIR], [0.0, 0.0])


def test_changing_target_changes_goal_features_and_actor_output():
    trainer = Trainer(seed=42)
    s1 = trainer.env.reset(seed=42)
    assigned = [d.id for d in trainer.env.drones if trainer.env.assigned_target_id(d.id) is not None]
    did = assigned[0]
    tid = trainer.env.assigned_target_id(did)

    # Move assigned target to opposite side and recompute observation
    trainer.env.targets[tid] = -trainer.env.targets[tid]
    # Sync task position in planner so observation reflects the moved objective
    trainer.env.planner._engine._tasks[tid].position = trainer.env.targets[tid].copy()
    s2 = trainer.env.states()
    assert not np.allclose(s1[did, ObsIdx.ASSIGNED_TGT_DIR], s2[did, ObsIdx.ASSIGNED_TGT_DIR])

    with torch.no_grad():
        a1 = trainer.actor.deterministic(
            trainer._fuse(torch.FloatTensor(s1), trainer.meta, trainer.gnn, trainer.trans)
        ).numpy()
        a2 = trainer.actor.deterministic(
            trainer._fuse(torch.FloatTensor(s2), trainer.meta, trainer.gnn, trainer.trans)
        ).numpy()
    assert not np.allclose(a1[did], a2[did])


def test_completed_targets_not_reassigned_and_stability():
    env = SwarmEnv(seed=10)
    env.curriculum_ep = 0
    env.reset(seed=10)

    # Capture initial assignments
    init_assign = dict(env.planner.state.coordination.drone_assignments)
    # Step with zero actions -> assignments remain stable when no drone dies or finishes
    env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    next_assign = dict(env.planner.state.coordination.drone_assignments)
    assert init_assign == next_assign

    # Complete target 0 by placing its assigned drone on it
    owner = [did for did, tid in init_assign.items() if tid == 0][0]
    env.drones[owner].pos = env.targets[0].copy()
    env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    assert env.planner._engine._tasks[0].status == TaskStatus.COMPLETED
    assert 0 not in env.planner.state.coordination.drone_assignments.values()


def test_failed_drone_reassignment_and_fewer_drones_than_targets():
    env = SwarmEnv(seed=20)
    env.curriculum_ep = 225  # 3 targets
    env.reset(seed=20)

    # Leave only 2 alive drones for 3 targets
    for d in env.drones[2:]:
        d.alive = False
    env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    cs = env.planner.state.coordination
    assigned_tids = {tid for tid in cs.drone_assignments.values() if tid is not None}
    assert len(assigned_tids) == 2

    # Kill one of the 2 remaining drones -> its task is requeued and still assignable if another survives
    alive_ids = [d.id for d in env.drones if d.alive]
    lost_id = alive_ids[0]
    survivor_id = alive_ids[1]
    env.drones[lost_id].alive = False
    env.step(np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32))
    assert env.assigned_target_id(lost_id) is None
    assert env.assigned_target_id(survivor_id) is not None
