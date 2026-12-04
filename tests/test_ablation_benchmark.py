"""Comprehensive tests for policy registry, ablation isolation, scenario fairness, and stats."""

from __future__ import annotations

import csv
import json
import os

import numpy as np
import pytest
import torch

from env.swarm_env import SwarmEnv
from evaluation.ablation import (
    AblationTarget,
    bootstrap_ci,
    run_ablation_benchmark,
    summarize_metric,
    wilson_interval,
)
from evaluation.policies import RandomPolicy, SACPolicy
from evaluation.registry import (
    ALL_ARCH_IDS,
    LEARNED_ARCH_IDS,
    build_actor_critic,
    build_encoder,
    get_policy_spec,
)
from evaluation.scenarios import apply_scenario, capture_scenario
from training.trainer import Trainer
from utils.checkpoints import load_checkpoints, read_checkpoint_metadata, save_checkpoints


def test_registry_variants_and_exact_dimensions():
    expected_ids = {
        "random_v1",
        "heuristic_v1",
        "mlp_sac_v1",
        "meta_sac_v1",
        "gnn_sac_v1",
        "transformer_sac_v1",
        "fusion_sac_v1",
    }
    assert set(ALL_ARCH_IDS) == expected_ids

    expected_dims = {
        "mlp_sac_v1": (20, 20, 22, False),
        "meta_sac_v1": (20, 20, 22, True),
        "gnn_sac_v1": (84, 84, 86, True),
        "transformer_sac_v1": (84, 84, 86, True),
        "fusion_sac_v1": (148, 148, 150, True),
    }
    for arch_id, (f_dim, a_dim, c_dim, uses_enc) in expected_dims.items():
        spec = get_policy_spec(arch_id)
        assert spec.feature_dim == f_dim
        assert spec.actor_input_dim == a_dim
        assert spec.critic_input_dim == c_dim
        assert spec.uses_encoder == uses_enc

        actor, critic = build_actor_critic(arch_id)
        assert actor.in_dim == a_dim
        assert critic.in_dim == f_dim
        assert critic.q1[0].in_features == c_dim

        enc = build_encoder(arch_id)
        if uses_enc:
            assert enc is not None
            assert enc.out_dim == f_dim
        else:
            assert enc is None


def test_ablation_encoders_isolate_components_and_zero_dead():
    states = torch.randn(3, 6, 20) * 0.4
    mask = torch.tensor(
        [
            [True, True, False, True, True, False],
            [True, False, False, False, False, False],
            [False, False, False, False, False, False],
        ]
    )
    states[..., 5] = mask.float()

    meta_enc = build_encoder("meta_sac_v1")
    gnn_enc = build_encoder("gnn_sac_v1")
    trans_enc = build_encoder("transformer_sac_v1")

    assert hasattr(meta_enc, "meta_adapter") and not hasattr(meta_enc, "swarm_gnn")
    assert hasattr(gnn_enc, "swarm_gnn") and not hasattr(gnn_enc, "meta_adapter")
    assert hasattr(trans_enc, "mission_transformer") and not hasattr(trans_enc, "swarm_gnn")

    for enc, expected_dim in [(meta_enc, 20), (gnn_enc, 84), (trans_enc, 84)]:
        out = enc(states, mask)
        assert out.shape == (3, 6, expected_dim)
        assert torch.isfinite(out).all()
        assert torch.all(out[~mask] == 0.0)


def test_all_learned_variants_checkpoint_compat_and_cross_rejection(tmp_path):
    ckpt_dirs = {}
    for arch_id in LEARNED_ARCH_IDS:
        cdir = tmp_path / arch_id
        tr = Trainer(seed=42, max_episodes=1, checkpoint_dir=str(cdir), model_arch=arch_id)
        save_checkpoints(
            str(cdir),
            tr.actor,
            tr.critic,
            training_seed=42,
            training_episodes=1,
            encoder=tr.encoder,
            model_arch=arch_id,
        )
        meta = read_checkpoint_metadata(str(cdir))
        assert meta["model_arch"] == arch_id
        pol = SACPolicy(str(cdir), expected_model_arch=arch_id)
        assert pol.model_arch == arch_id
        ckpt_dirs[arch_id] = str(cdir)

    # Cross-architecture rejection: loading gnn_sac_v1 checkpoint as transformer_sac_v1 fails.
    with pytest.raises(ValueError):
        SACPolicy(ckpt_dirs["gnn_sac_v1"], expected_model_arch="transformer_sac_v1")
    with pytest.raises(ValueError):
        actor, _ = build_actor_critic("meta_sac_v1")
        enc = build_encoder("meta_sac_v1")
        load_checkpoints(
            ckpt_dirs["mlp_sac_v1"],
            actor=actor,
            encoder=enc,
            expected_model_arch="meta_sac_v1",
        )


def test_scenario_capture_and_replay_isolation():
    spec = capture_scenario(seed=2005, curriculum_ep=225, horizon=30)
    env_a = SwarmEnv(seed=2005)
    env_b = SwarmEnv(seed=9999)

    obs_a = apply_scenario(env_a, spec)
    # Contaminate RandomPolicy RNG before applying scenario to env_b.
    _ = RandomPolicy(seed=2005).act(obs_a)
    obs_b = apply_scenario(env_b, spec)

    assert np.allclose(obs_a, obs_b)
    assert np.allclose(env_a.targets, env_b.targets)
    assert np.allclose(env_a.obstacles, env_b.obstacles)
    for da, db in zip(env_a.drones, env_b.drones):
        assert np.allclose(da.pos, db.pos)


def test_statistical_intervals_accuracy():
    low, high = wilson_interval(8, 10)
    assert 0.45 < low < 0.8 < high < 1.0
    low0, high0 = wilson_interval(0, 10)
    assert low0 == 0.0 and high0 > 0.0

    b_low, b_high = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert 1.0 <= b_low <= 3.0 <= b_high <= 5.0

    stat = summarize_metric([1.0, 0.0, 1.0, 1.0], is_binary=True)
    assert stat["numerator"] == 3 and stat["denominator"] == 4
    assert stat["ci_method"] == "wilson_95"


def test_ablation_benchmark_smoke_artifacts_and_skipped_handling(tmp_path):
    # Save a valid MLP-SAC and a valid GNN-SAC checkpoint; leave MetaAdapter missing.
    mlp_dir = tmp_path / "mlp"
    gnn_dir = tmp_path / "gnn"
    for arch_id, cdir in [("mlp_sac_v1", mlp_dir), ("gnn_sac_v1", gnn_dir)]:
        tr = Trainer(seed=42, max_episodes=1, checkpoint_dir=str(cdir), model_arch=arch_id)
        save_checkpoints(
            str(cdir),
            tr.actor,
            tr.critic,
            training_seed=42,
            training_episodes=1,
            encoder=tr.encoder,
            model_arch=arch_id,
        )

    out_dir = tmp_path / "ablation_smoke"
    targets = [
        AblationTarget("random_v1"),
        AblationTarget("heuristic_v1"),
        AblationTarget("mlp_sac_v1", {42: str(mlp_dir)}),
        AblationTarget("meta_sac_v1", {42: str(tmp_path / "missing_meta")}),
        AblationTarget("gnn_sac_v1", {42: str(gnn_dir)}),
        AblationTarget("transformer_sac_v1", None),
        AblationTarget("fusion_sac_v1", {42: str(mlp_dir)}),  # wrong arch!
    ]
    res = run_ablation_benchmark(
        targets=targets,
        seeds=[2000, 2001, 2002],
        curriculum_ep=225,
        horizon=15,
        output_dir=str(out_dir),
        label="Smoke Evaluation (Not Final Performance Evidence)",
    )

    assert res["policy_statuses"]["Random"]["status"] == "evaluated"
    assert res["policy_statuses"]["Heuristic"]["status"] == "evaluated"
    assert res["policy_statuses"]["MLP-SAC"]["status"] == "evaluated"
    assert res["policy_statuses"]["GNN-SAC"]["status"] == "evaluated"
    assert res["policy_statuses"]["MetaAdapter-SAC"]["status"] == "skipped"
    assert res["policy_statuses"]["Transformer-SAC"]["status"] == "skipped"
    assert res["policy_statuses"]["Fusion-SAC"]["status"] == "skipped"

    # Verify all required artifacts exist and schemas are valid.
    for fname in (
        "episodes.csv",
        "per_seed_results.json",
        "per_scenario_results.json",
        "summary_metrics.json",
        "config_snapshot.json",
        "environment_metadata.json",
        "provenance.json",
        "benchmark_report.md",
    ):
        assert os.path.exists(out_dir / fname), f"Missing artifact {fname}"
    assert len(res["plots"]) == 4

    with open(res["csv_path"], "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # 4 evaluated policies * 3 scenarios = 12 rows, all horizon <= 15.
    assert len(rows) == 12
    assert all(int(r["episode_length"]) <= 15 for r in rows)

    # Verify summary metric matches raw CSV rows for Heuristic.
    heur_rows = [r for r in rows if r["policy"] == "Heuristic"]
    heur_mean_rew = float(np.mean([float(r["episode_reward"]) for r in heur_rows]))
    with open(res["summary_path"], "r", encoding="utf-8") as f:
        summary_json = json.load(f)
    assert np.isclose(
        summary_json["summary"]["Heuristic"]["metrics"]["episode_reward"]["mean"],
        heur_mean_rew,
        atol=1e-6,
    )

    # Deterministic policy repeatability check.
    res_repeat = run_ablation_benchmark(
        targets=[AblationTarget("heuristic_v1")],
        seeds=[2000, 2001, 2002],
        curriculum_ep=225,
        horizon=15,
        output_dir=str(tmp_path / "repeat"),
    )
    assert np.isclose(
        res_repeat["summary"]["Heuristic"]["metrics"]["episode_reward"]["mean"],
        heur_mean_rew,
        atol=1e-6,
    )
