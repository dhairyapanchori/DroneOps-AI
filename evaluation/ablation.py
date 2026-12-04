"""Reproducible multi-architecture ablation & benchmarking evaluator."""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from dataclasses import dataclass
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from env.swarm_env import SwarmEnv
from evaluation.registry import (
    ALL_ARCH_IDS,
    HEURISTIC_ARCH_ID,
    RANDOM_ARCH_ID,
    get_policy_spec,
    load_registered_policy,
)
from evaluation.scenarios import ScenarioSpec, apply_scenario, build_scenario_suite
import utils.config as cfg

BINARY_METRICS = {"mission_success", "collision_free", "mission_abort"}

METRIC_DEFINITIONS = {
    "mission_success": "1.0 if all scenario targets are reached at least once, else 0.0.",
    "unique_target_coverage": "Fraction of unique targets reached (global_targets_reached / num_targets).",
    "target_completion_rate": "Alias of unique_target_coverage for mission completion reporting.",
    "tasks_completed": "Integer count of unique targets completed in the episode.",
    "tasks_failed": "Integer count of uncompleted targets at episode end.",
    "obstacle_collisions": "Deduplicated drone-obstacle collision events per episode.",
    "drone_collisions": "Deduplicated drone-drone collision events per episode.",
    "total_collisions": "obstacle_collisions + drone_collisions.",
    "collision_free": "1.0 if total_collisions == 0, else 0.0.",
    "obstacle_encounters": "Steps where a drone entered obstacle proximity.",
    "drones_failed": "Number of drones that ran out of energy or failed.",
    "surviving_drones": "NUM_DRONES - drones_failed.",
    "remaining_energy": "Mean remaining normalized energy across all 6 drones at episode end.",
    "energy_consumed": "1.0 - remaining_energy.",
    "return_rate": "Fraction of surviving drones within HOME_RADIUS at episode end.",
    "home_arrival_rate": "Alias of return_rate (surviving drones at home).",
    "mission_abort": "1.0 if mission entered abort state (all dead or forced return incomplete).",
    "episode_reward": "Sum of per-step mean drone rewards across the episode.",
}

ALL_METRIC_KEYS = list(METRIC_DEFINITIONS.keys())


@dataclass
class AblationTarget:
    """Specifies one policy/architecture variant and its optional seed checkpoints."""

    arch_id: str
    checkpoints_by_seed: Optional[dict[int | str, str]] = None
    display_name: Optional[str] = None


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% confidence interval for binary proportions."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_ci(
    values: list[float],
    n_boot: int = 1000,
    seed: int = 12345,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap 95% confidence interval for continuous metrics."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        val = float(arr[0])
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def summarize_metric(values: list[float], is_binary: bool = False) -> dict:
    """Compute mean, std/counts, and 95% CI (Wilson for binary, bootstrap for continuous)."""
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "n": 0, "ci95_low": 0.0, "ci95_high": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    if is_binary:
        num = int(round(float(arr.sum())))
        low, high = wilson_interval(num, n)
        return {
            "numerator": num,
            "denominator": n,
            "percentage": mean * 100.0,
            "mean": mean,
            "std": std,
            "n": n,
            "ci95_low": low,
            "ci95_high": high,
            "ci_method": "wilson_95",
        }
    low, high = bootstrap_ci(values)
    return {
        "mean": mean,
        "std": std,
        "n": n,
        "ci95_low": low,
        "ci95_high": high,
        "ci_method": "bootstrap_percentile_95",
    }


def _measure_policy_compute(policy, arch_id: str) -> dict:
    spec = get_policy_spec(arch_id)
    if spec.kind != "sac":
        dummy_obs = np.zeros((cfg.NUM_DRONES, cfg.STATE_DIM), dtype=np.float32)
        t0 = time.perf_counter()
        iters = 50
        for _ in range(iters):
            _ = policy.act(dummy_obs)
        single_ms = ((time.perf_counter() - t0) / iters) * 1000.0
        return {
            "total_params": 0,
            "representation_params": 0,
            "single_inference_ms": round(single_ms, 4),
            "batched_inference_ms": None,
            "batched_inference_reason": "unavailable_for_non_neural_policy",
            "peak_cpu_kib": None,
            "peak_accelerator_memory": None,
            "peak_accelerator_reason": "unavailable_on_cpu" if not torch.cuda.is_available() else None,
        }

    enc_params = sum(p.numel() for p in policy.encoder.parameters()) if policy.encoder is not None else 0
    actor_params = sum(p.numel() for p in policy.actor.parameters())
    dummy_obs = np.zeros((cfg.NUM_DRONES, cfg.STATE_DIM), dtype=np.float32)
    dummy_obs[:, 5] = 1.0

    for _ in range(5):
        _ = policy.act(dummy_obs)
    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        _ = policy.act(dummy_obs)
    single_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    x_batch = torch.zeros((cfg.BATCH, cfg.NUM_DRONES, cfg.STATE_DIM), dtype=torch.float32)
    x_batch[..., 5] = 1.0
    m_batch = torch.ones((cfg.BATCH, cfg.NUM_DRONES), dtype=torch.bool)
    with torch.inference_mode():
        tracemalloc.start()
        t1 = time.perf_counter()
        batch_iters = 10
        for _ in range(batch_iters):
            feat = policy.encoder(x_batch, m_batch) if policy.encoder is not None else x_batch
            _ = policy.actor.deterministic(feat.reshape(-1, spec.actor_input_dim))
        batch_ms = ((time.perf_counter() - t1) / batch_iters) * 1000.0
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    return {
        "total_params": int(enc_params + actor_params),
        "representation_params": int(enc_params),
        "single_inference_ms": round(single_ms, 4),
        "batched_inference_ms": round(batch_ms, 4),
        "peak_cpu_kib": round(peak_b / 1024.0, 2),
        "peak_accelerator_memory": None,
        "peak_accelerator_reason": "unavailable_on_cpu" if not torch.cuda.is_available() else None,
    }


def evaluate_policy_on_scenarios(
    policy,
    arch_id: str,
    training_seed: str | int,
    scenarios: list[ScenarioSpec],
) -> tuple[list[dict], float]:
    """Evaluate `policy` on `scenarios` and return (episode_records, env_steps_per_sec)."""
    records: list[dict] = []
    total_steps = 0
    t_start = time.perf_counter()

    for spec in scenarios:
        env = SwarmEnv(seed=spec.seed)
        obs = apply_scenario(env, spec)
        if hasattr(policy, "reset"):
            policy.reset(seed=spec.seed)

        ep_reward = 0.0
        done = False
        while not done and env.t < spec.horizon:
            actions = policy.act(obs)
            obs, rewards, done = env.step(actions)
            ep_reward += float(np.mean(rewards))
            total_steps += 1

        m = env.episode_metrics()
        n_targets = len(env.targets)
        completed = len(env.global_targets_reached)
        records.append(
            {
                "policy": policy.name,
                "arch_id": arch_id,
                "training_seed": str(training_seed),
                "scenario_id": spec.scenario_id,
                "seed": spec.seed,
                "curriculum_phase": spec.curriculum_phase,
                "episode_length": int(env.t),
                "mission_success": float(1.0 if m["mission_success"] else 0.0),
                "unique_target_coverage": float(m["unique_target_coverage"]),
                "target_completion_rate": float(m["target_completion_rate"]),
                "tasks_completed": float(completed),
                "tasks_failed": float(max(0, n_targets - completed)),
                "obstacle_collisions": float(m["obstacle_collisions"]),
                "drone_collisions": float(m["drone_collisions"]),
                "total_collisions": float(m["total_collisions"]),
                "collision_free": float(1.0 if m["collision_free"] else 0.0),
                "obstacle_encounters": float(m["obstacle_encounters"]),
                "drones_failed": float(m["drones_failed"]),
                "surviving_drones": float(cfg.NUM_DRONES - m["drones_failed"]),
                "remaining_energy": float(m["mean_energy"]),
                "energy_consumed": float(1.0 - m["mean_energy"]),
                "return_rate": float(m["return_rate"]),
                "home_arrival_rate": float(m["return_rate"]),
                "mission_abort": float(1.0 if m["mission_abort"] else 0.0),
                "episode_reward": float(ep_reward),
            }
        )

    elapsed = max(1e-9, time.perf_counter() - t_start)
    return records, float(total_steps / elapsed)


def _save_ablation_plots(summary: dict, plots_dir: str, num_scenarios: int) -> list[str]:
    os.makedirs(plots_dir, exist_ok=True)
    policies = list(summary.keys())
    if not policies:
        return []

    specs = [
        ("mission_success", "Mission Success Rate (%)", "Success Rate (%)", "mission_success.png", 100.0),
        ("unique_target_coverage", "Unique Target Coverage (%)", "Coverage (%)", "target_coverage.png", 100.0),
        ("total_collisions", "Total Collisions per Episode", "Collisions", "total_collisions.png", 1.0),
        ("remaining_energy", "Remaining Energy at Episode End", "Mean Energy", "remaining_energy.png", 1.0),
    ]
    paths: list[str] = []
    for key, title, ylabel, fname, scale in specs:
        means = [summary[p]["metrics"][key]["mean"] * scale for p in policies]
        lows = [max(0.0, (summary[p]["metrics"][key]["mean"] - summary[p]["metrics"][key]["ci95_low"]) * scale) for p in policies]
        highs = [max(0.0, (summary[p]["metrics"][key]["ci95_high"] - summary[p]["metrics"][key]["mean"]) * scale) for p in policies]

        fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=130)
        bars = ax.bar(
            policies,
            means,
            yerr=[lows, highs],
            capsize=4,
            color="#3b82f6",
            edgecolor="#1e293b",
            label=f"Mean ± 95% CI (n={num_scenarios} scenarios/seed)",
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Policy Variant")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        fig.tight_layout()
        out_path = os.path.join(plots_dir, fname)
        fig.savefig(out_path)
        plt.close(fig)
        paths.append(out_path)
    return paths


def run_ablation_benchmark(
    targets: list[AblationTarget],
    seeds: list[int],
    curriculum_ep: int = 225,
    horizon: int = cfg.MAX_STEPS,
    output_dir: str = "reports/ablations/latest",
    label: str = "Ablation Benchmark",
) -> dict:
    """Run fair scenario-locked ablation evaluation across all `targets`."""
    os.makedirs(output_dir, exist_ok=True)
    scenarios = build_scenario_suite(seeds, curriculum_ep=curriculum_ep, horizon=horizon)

    all_records: list[dict] = []
    per_seed_results: dict[str, dict] = {}
    policy_statuses: dict[str, dict] = {}
    summary: dict[str, dict] = {}
    provenance_checkpoints: dict[str, dict] = {}

    for target in targets:
        spec = get_policy_spec(target.arch_id)
        pname = target.display_name or spec.display_name

        if spec.kind == "baseline":
            pol = load_registered_policy(target.arch_id, seed=seeds[0], display_name=pname)
            recs, sps = evaluate_policy_on_scenarios(pol, target.arch_id, "deterministic", scenarios)
            all_records.extend(recs)
            compute = _measure_policy_compute(pol, target.arch_id)
            compute["env_steps_per_sec"] = round(sps, 2)
            policy_statuses[pname] = {"arch_id": target.arch_id, "status": "evaluated", "reason": "ok"}
            per_seed_results[pname] = {
                "deterministic": {
                    k: summarize_metric([r[k] for r in recs], is_binary=(k in BINARY_METRICS))
                    for k in ALL_METRIC_KEYS
                }
            }
            summary[pname] = {
                "arch_id": target.arch_id,
                "num_training_seeds": 1,
                "metrics": per_seed_results[pname]["deterministic"],
                "compute": compute,
            }
            continue

        # Learned SAC variant
        if not target.checkpoints_by_seed:
            policy_statuses[pname] = {
                "arch_id": target.arch_id,
                "status": "skipped",
                "reason": "checkpoint missing (no checkpoint directory supplied)",
            }
            continue

        variant_records: list[dict] = []
        variant_seeds: dict[str, dict] = {}
        compute_ref = None
        sps_list: list[float] = []
        skipped_reasons: list[str] = []

        for train_seed, ckpt_dir in target.checkpoints_by_seed.items():
            try:
                pol = load_registered_policy(
                    target.arch_id,
                    checkpoint_dir=ckpt_dir,
                    display_name=pname,
                )
            except (FileNotFoundError, ValueError) as exc:
                skipped_reasons.append(f"seed {train_seed}: {exc}")
                continue

            recs, sps = evaluate_policy_on_scenarios(pol, target.arch_id, train_seed, scenarios)
            variant_records.extend(recs)
            all_records.extend(recs)
            sps_list.append(sps)
            if compute_ref is None:
                compute_ref = _measure_policy_compute(pol, target.arch_id)
            provenance_checkpoints[f"{pname}_seed_{train_seed}"] = {
                "checkpoint_dir": ckpt_dir,
                "metadata": pol.metadata,
            }
            variant_seeds[str(train_seed)] = {
                k: summarize_metric([r[k] for r in recs], is_binary=(k in BINARY_METRICS))
                for k in ALL_METRIC_KEYS
            }

        if not variant_records:
            policy_statuses[pname] = {
                "arch_id": target.arch_id,
                "status": "skipped",
                "reason": "; ".join(skipped_reasons) or "checkpoint missing",
            }
            continue

        assert compute_ref is not None
        compute_ref["env_steps_per_sec"] = round(float(np.mean(sps_list)), 2)
        status_note = "evaluated" if not skipped_reasons else f"partial ({'; '.join(skipped_reasons)})"
        policy_statuses[pname] = {"arch_id": target.arch_id, "status": status_note, "reason": "ok"}
        per_seed_results[pname] = variant_seeds
        summary[pname] = {
            "arch_id": target.arch_id,
            "num_training_seeds": len(variant_seeds),
            "metrics": {
                k: summarize_metric([r[k] for r in variant_records], is_binary=(k in BINARY_METRICS))
                for k in ALL_METRIC_KEYS
            },
            "compute": compute_ref,
        }

    # 1. episodes.csv
    csv_path = os.path.join(output_dir, "episodes.csv")
    fieldnames = [
        "policy",
        "arch_id",
        "training_seed",
        "scenario_id",
        "seed",
        "curriculum_phase",
        "episode_length",
    ] + ALL_METRIC_KEYS
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    # 2. per_seed_results.json & per_scenario_results.json
    per_seed_path = os.path.join(output_dir, "per_seed_results.json")
    with open(per_seed_path, "w", encoding="utf-8") as f:
        json.dump(per_seed_results, f, indent=2)

    per_scenario_path = os.path.join(output_dir, "per_scenario_results.json")
    with open(per_scenario_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "scenarios": [s.to_dict() for s in scenarios],
                "records": all_records,
            },
            f,
            indent=2,
        )

    # 3. Metadata, provenance, config snapshot
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        git_commit = "unknown"

    env_meta = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
    }
    env_meta_path = os.path.join(output_dir, "environment_metadata.json")
    with open(env_meta_path, "w", encoding="utf-8") as f:
        json.dump(env_meta, f, indent=2)

    config_snapshot = {
        "label": label,
        "num_drones": cfg.NUM_DRONES,
        "state_dim": cfg.STATE_DIM,
        "action_dim": cfg.ACTION_DIM,
        "physics_version": cfg.PHYSICS_VERSION,
        "physics_substeps": cfg.PHYSICS_SUBSTEPS,
        "curriculum_ep": curriculum_ep,
        "horizon": horizon,
        "scenario_seeds": list(seeds),
        "registered_archs": list(ALL_ARCH_IDS),
    }
    cfg_path = os.path.join(output_dir, "config_snapshot.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(config_snapshot, f, indent=2)

    prov_path = os.path.join(output_dir, "provenance.json")
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "git_commit": git_commit,
                "checkpoints": provenance_checkpoints,
                "policy_statuses": policy_statuses,
                "metric_definitions": METRIC_DEFINITIONS,
            },
            f,
            indent=2,
        )

    # 4. summary_metrics.json
    summary_path = os.path.join(output_dir, "summary_metrics.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "label": label,
                "git_commit": git_commit,
                "scenario_seeds": list(seeds),
                "policy_statuses": policy_statuses,
                "summary": summary,
            },
            f,
            indent=2,
        )

    # 5. Plots
    plots = _save_ablation_plots(summary, os.path.join(output_dir, "plots"), len(scenarios))

    # 6. Markdown report
    md_path = os.path.join(output_dir, "benchmark_report.md")
    lines = [
        f"# DroneOps AI — {label}",
        "",
        f"- **Git Commit:** `{git_commit}`",
        f"- **Physics Version:** `{cfg.PHYSICS_VERSION}`",
        f"- **Scenarios:** `{len(scenarios)}` (seeds `{seeds[0]}..{seeds[-1]}` | `curriculum_ep={curriculum_ep}` | `horizon={horizon}`)",
        "",
        "## Policy Evaluation Status",
        "",
    ]
    for pname, st in policy_statuses.items():
        lines.append(f"- **{pname}** (`{st['arch_id']}`): `{st['status']}` — {st['reason']}")
    lines.extend(
        [
            "",
            "## Summary Comparison (Mean & 95% CI)",
            "",
            "| Policy | Success Rate (Wilson 95% CI) | Coverage | Avg Reward | Total Collisions | Collision-Free | Remaining Energy | Total Params | Inference (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pname, entry in summary.items():
        ms = entry["metrics"]["mission_success"]
        cf = entry["metrics"]["collision_free"]
        cov = entry["metrics"]["unique_target_coverage"]
        rew = entry["metrics"]["episode_reward"]
        col = entry["metrics"]["total_collisions"]
        eng = entry["metrics"]["remaining_energy"]
        comp = entry["compute"]
        lines.append(
            f"| {pname} "
            f"| {ms['percentage']:.1f}% [{ms['ci95_low']*100:.1f}%, {ms['ci95_high']*100:.1f}%] ({ms['numerator']}/{ms['denominator']}) "
            f"| {cov['mean']*100:.1f}% (std {cov['std']*100:.1f}%) "
            f"| {rew['mean']:.2f} [{rew['ci95_low']:.2f}, {rew['ci95_high']:.2f}] "
            f"| {col['mean']:.2f} (std {col['std']:.2f}) "
            f"| {cf['percentage']:.1f}% [{cf['ci95_low']*100:.1f}%, {cf['ci95_high']*100:.1f}%] "
            f"| {eng['mean']:.3f} "
            f"| {comp['total_params']:,} "
            f"| {comp['single_inference_ms']:.3f} |"
        )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return {
        "summary": summary,
        "policy_statuses": policy_statuses,
        "csv_path": csv_path,
        "per_seed_path": per_seed_path,
        "per_scenario_path": per_scenario_path,
        "summary_path": summary_path,
        "md_path": md_path,
        "plots": plots,
    }


def default_ablation_targets() -> list[AblationTarget]:
    """Return all 7 registered variants with standard checkpoint paths."""
    return [
        AblationTarget(RANDOM_ARCH_ID),
        AblationTarget(HEURISTIC_ARCH_ID),
        AblationTarget("mlp_sac_v1", {42: "checkpoints/final_simple_seed42"}),
        AblationTarget("meta_sac_v1", {42: "checkpoints/meta_sac_v1_seed42"}),
        AblationTarget("gnn_sac_v1", {42: "checkpoints/gnn_sac_v1_seed42"}),
        AblationTarget("transformer_sac_v1", {42: "checkpoints/transformer_sac_v1_seed42"}),
        AblationTarget("fusion_sac_v1", {42: "checkpoints/fusion_sac_v1_seed42"}),
    ]
