"""Tests for Random, Heuristic, and SAC benchmarking policies and runner."""

import copy
import csv
import json
import os
import numpy as np
import pytest
import torch

import utils.config as cfg
from env.swarm_env import SwarmEnv
from evaluation.benchmark import evaluate_policy, run_benchmark
from evaluation.policies import HeuristicPolicy, ObsIdx, RandomPolicy, SACPolicy
from ml.gnn.swarm_gnn import SwarmGNN
from ml.marl.actor import SACActorNet
from ml.marl.critic import SACCriticNet
from ml.meta.meta_adapter import MetaAdapter
from ml.transformer.mission_transformer import MissionTransformer
from utils.checkpoints import save_checkpoints


def test_random_policy_shape_bounds_and_dead_mask():
    pol = RandomPolicy(seed=123)
    states = np.ones((cfg.NUM_DRONES, cfg.STATE_DIM), dtype=np.float32)
    states[2, ObsIdx.ALIVE] = 0.0
    actions = pol.act(states)

    assert actions.shape == (cfg.NUM_DRONES, cfg.ACTION_DIM)
    assert np.all(actions >= -1.0) and np.all(actions <= 1.0)
    assert np.all(actions[2] == 0.0)


def test_heuristic_policy_directions_and_dead_mask():
    pol = HeuristicPolicy()
    base = np.zeros((cfg.NUM_DRONES, cfg.STATE_DIM), dtype=np.float32)
    base[:, ObsIdx.ALIVE] = 1.0
    base[:, ObsIdx.NEIGHBOR_DISTS] = 1.0
    base[:, ObsIdx.NEAREST_OBS_DIST] = 1.0
    base[:, ObsIdx.ASSIGNED_TGT_DIST] = 0.5
    base[5, ObsIdx.ALIVE] = 0.0

    # 1. Target attraction: assigned target at +X -> action X > 0
    s_tgt = base.copy()
    s_tgt[0, ObsIdx.ASSIGNED_TGT_DIR] = [1.0, 0.0]
    s_tgt[0, ObsIdx.ASSIGNMENT_VALID] = 1.0
    a_tgt = pol.act(s_tgt)
    assert a_tgt.shape == (cfg.NUM_DRONES, cfg.ACTION_DIM)
    assert np.all(a_tgt >= -1.0) and np.all(a_tgt <= 1.0)
    assert a_tgt[0, 0] > 0.0
    assert np.all(a_tgt[5] == 0.0)

    # 2. Obstacle repulsion: very close obstacle at +X, zero target dir -> action X < 0
    s_obs = base.copy()
    s_obs[0, ObsIdx.NEAREST_OBS_DIST] = 1.0 / 24.0  # 1m < trigger 4m
    s_obs[0, ObsIdx.OBS_DIR] = [1.0, 0.0]
    a_obs = pol.act(s_obs)
    assert a_obs[0, 0] < 0.0

    # 3. Neighbour separation: very close neighbour at +Y -> action Y < 0
    s_nbr = base.copy()
    s_nbr[0, ObsIdx.NEIGHBOR_DISTS] = [0.5 / 24.0, 1.0, 1.0, 1.0, 1.0]
    s_nbr[0, ObsIdx.NEAREST_N_DIR] = [0.0, 1.0]
    a_nbr = pol.act(s_nbr)
    assert a_nbr[0, 1] < 0.0


def test_sac_policy_loading_determinism_and_no_mutation(tmp_path):
    with pytest.raises(FileNotFoundError):
        SACPolicy(checkpoint_dir=str(tmp_path / "missing"))

    actor = SACActorNet(cfg.FUSED_DIM, cfg.ACTION_DIM)
    critic = SACCriticNet(cfg.FUSED_DIM, cfg.ACTION_DIM)
    gnn = SwarmGNN(cfg.STATE_DIM)
    trans = MissionTransformer(cfg.STATE_DIM)
    meta = MetaAdapter(cfg.STATE_DIM)
    ckpt_dir = str(tmp_path / "ckpts")
    save_checkpoints(ckpt_dir, actor, critic, gnn, trans, meta)

    pol = SACPolicy(checkpoint_dir=ckpt_dir)
    before = copy.deepcopy(pol.actor.state_dict())

    states = np.random.randn(cfg.NUM_DRONES, cfg.STATE_DIM).astype(np.float32)
    states[:, ObsIdx.ALIVE] = 1.0
    states[3, ObsIdx.ALIVE] = 0.0

    a1 = pol.act(states)
    a2 = pol.act(states)
    assert np.allclose(a1, a2)  # deterministic inference
    assert np.all(a1[3] == 0.0)
    for k, v in pol.actor.state_dict().items():
        assert torch.equal(before[k], v)


def test_fair_seed_reproducibility_and_benchmark_outputs(tmp_path):
    # Same seeds must yield identical initial scenarios across policies
    env_a = SwarmEnv()
    env_b = SwarmEnv()
    env_a.curriculum_ep = 225
    env_b.curriculum_ep = 225
    sa = env_a.reset(seed=1000)
    sb = env_b.reset(seed=1000)
    assert np.allclose(sa, sb)
    assert np.allclose(env_a.targets, env_b.targets)
    assert np.allclose(env_a.obstacles, env_b.obstacles)

    # Run small 3-episode benchmark
    out_dir = str(tmp_path / "bench")
    res = run_benchmark(
        policies=[RandomPolicy(seed=1000), HeuristicPolicy()],
        episodes=3,
        seed_start=1000,
        output_dir=out_dir,
        sac_status="Not evaluated in unit test",
    )

    assert os.path.exists(res["csv_path"])
    assert os.path.exists(res["json_path"])
    assert os.path.exists(res["md_path"])
    assert len(res["plots"]) == 6
    for p in res["plots"]:
        assert os.path.exists(p)

    with open(res["csv_path"], "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6  # 2 policies * 3 episodes

    with open(res["json_path"], "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["episodes"] == 3
    assert data["seeds"] == [1000, 1001, 1002]
    assert "Random" in data["summary"] and "Heuristic" in data["summary"]
