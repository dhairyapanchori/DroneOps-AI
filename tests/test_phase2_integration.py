"""Phase 2 integration tests: checkpoints, planner/task reassignment, dashboards, smoke training."""

import os
import json
import numpy as np
import pytest
import torch
import matplotlib
matplotlib.use("Agg")

import utils.config as cfg
from env.swarm_env import SwarmEnv
from ml.marl.actor import SACActorNet
from ml.marl.critic import SACCriticNet
from ml.gnn.swarm_gnn import SwarmGNN
from ml.transformer.mission_transformer import MissionTransformer
from ml.meta.meta_adapter import MetaAdapter
from ml.planner.mission_planner import MissionPlanner
from ml.planner.mission_state import MissionPhase
from ml.planner.task import TaskStatus
from training.trainer import Trainer
from utils.checkpoints import save_checkpoints, load_checkpoints


def test_checkpoint_save_load_and_validation(tmp_path):
    actor = SACActorNet(cfg.FUSED_DIM, cfg.ACTION_DIM)
    critic = SACCriticNet(cfg.FUSED_DIM, cfg.ACTION_DIM)
    gnn = SwarmGNN(cfg.STATE_DIM)
    trans = MissionTransformer(cfg.STATE_DIM)
    meta = MetaAdapter(cfg.STATE_DIM)

    ckpt_dir = str(tmp_path / "checkpoints")
    save_checkpoints(ckpt_dir, actor, critic, gnn, trans, meta)

    assert os.path.exists(os.path.join(ckpt_dir, "metadata.json"))
    actor2 = SACActorNet(cfg.FUSED_DIM, cfg.ACTION_DIM)
    gnn2 = SwarmGNN(cfg.STATE_DIM)
    trans2 = MissionTransformer(cfg.STATE_DIM)
    meta2 = MetaAdapter(cfg.STATE_DIM)
    loaded = load_checkpoints(ckpt_dir, actor2, gnn2, trans2, meta2)
    assert {"actor", "gnn", "trans", "meta"}.issubset(set(loaded.keys()))
    assert loaded["is_legacy_physics"] is False

    # Missing dir raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_checkpoints(str(tmp_path / "nonexistent"), actor2, gnn2, trans2, meta2)

    # Incompatible metadata raises ValueError
    with open(os.path.join(ckpt_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"num_drones": 6, "state_dim": 16, "action_dim": 4, "fused_dim": 144}, f)
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        load_checkpoints(ckpt_dir, actor2, gnn2, trans2, meta2)


def test_planner_and_task_reassignment_on_failure():
    env = SwarmEnv()
    env.curriculum_ep = 0
    env.reset()
    planner = MissionPlanner()
    state = planner.begin_mission(env)
    assert state.phase == MissionPhase.SEARCH

    # Place drones far from targets, then run update to assign tasks
    for d in env.drones:
        d.pos = np.array([-10.0, -10.0])
    env.targets = np.array([[8.0, 8.0], [9.0, 9.0]])
    state = planner.begin_mission(env)
    state = planner.update(env)
    cs = state.coordination
    assert cs is not None

    # Find a drone assigned to a task and kill it
    assigned = [(did, tid) for did, tid in cs.drone_assignments.items() if tid is not None]
    assert len(assigned) > 0
    dead_did, lost_tid = assigned[0]
    env.drones[dead_did].alive = False

    # Next update should requeue and reassign the task to another alive drone
    state2 = planner.update(env)
    cs2 = state2.coordination
    assert cs2.drone_assignments[dead_did] is None
    reassigned_to = [did for did, tid in cs2.drone_assignments.items() if tid == lost_tid]
    assert len(reassigned_to) == 1
    assert reassigned_to[0] != dead_did


def test_swarm_dashboard_loads_validated_checkpoints(tmp_path):
    from visualization.swarm_dashboard import SwarmDashboard

    # Missing checkpoints must fail loudly, never silently fall back
    with pytest.raises(FileNotFoundError):
        SwarmDashboard(checkpoint_dir=str(tmp_path / "missing"))

    # Valid checkpoints load cleanly
    actor = SACActorNet(cfg.FUSED_DIM, cfg.ACTION_DIM)
    critic = SACCriticNet(cfg.FUSED_DIM, cfg.ACTION_DIM)
    gnn = SwarmGNN(cfg.STATE_DIM)
    trans = MissionTransformer(cfg.STATE_DIM)
    meta = MetaAdapter(cfg.STATE_DIM)
    ckpt_dir = str(tmp_path / "ckpts")
    save_checkpoints(ckpt_dir, actor, critic, gnn, trans, meta)

    dash = SwarmDashboard(checkpoint_dir=ckpt_dir)
    s = dash.env.reset()
    actions = dash._get_actions(s)
    assert actions.shape == (cfg.NUM_DRONES, cfg.ACTION_DIM)
    assert np.all(actions >= -1.0) and np.all(actions <= 1.0)


def test_training_dashboard_telemetry_and_metric_sync():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from visualization.training_dashboard import TrainingDashboard

    trainer = Trainer()
    dash = TrainingDashboard(trainer)
    try:
        # Simulate 2 episodes through hooked env
        for ep in range(1, 3):
            trainer.current_ep = ep
            trainer.env.curriculum_ep = ep - 1
            s = trainer.env.reset()
            for _ in range(5):
                a = np.zeros((cfg.NUM_DRONES, cfg.ACTION_DIM), dtype=np.float32)
                s, r, _ = trainer.env.step(a)
            stats = trainer.env.episode_metrics()
            trainer.metrics.log(
                reward=10.0 * ep,
                targets_hit=0,
                drones_failed=stats["drones_failed"],
                coordination=stats["coordination"],
                mission_success=stats["mission_success"],
            )
            dash.update_step()

        # Finalize ep 2 into replay history via next reset
        trainer.current_ep = 3
        trainer.env.reset()
        dash.update_step()

        assert len(dash._replay_history) == 2
        assert len(dash.h_episodes) == len(dash.h_rewards) == len(dash.h_success_rate) == len(dash.h_buffer)
    finally:
        dash._anim_timer.stop()
        dash._poll_timer.stop()
        dash.win.close()


def test_controlled_smoke_training_run(tmp_path, monkeypatch):
    """Run a tiny 3-episode smoke training loop and verify finite metrics + checkpoints."""
    monkeypatch.setattr("training.trainer.MAX_EPISODES", 3)
    monkeypatch.setattr("utils.config.MAX_EPISODES", 3)
    monkeypatch.setattr("training.trainer.WARMUP_STEPS", 50)
    monkeypatch.setattr("training.trainer.BATCH", 16)
    monkeypatch.setattr("training.trainer.DEFAULT_CHECKPOINT_DIR", str(tmp_path / "smoke_ckpts"))

    trainer = Trainer()
    trainer.train()

    assert len(trainer.metrics.rewards) == 3
    assert os.path.exists(os.path.join(str(tmp_path / "smoke_ckpts"), "actor_trained.pth"))
    assert os.path.exists(os.path.join(str(tmp_path / "smoke_ckpts"), "metadata.json"))
