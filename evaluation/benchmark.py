"""Fair multi-policy benchmark runner, statistical summary, and plot generator."""

import csv
import json
import math
import os
import platform
import subprocess
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env.swarm_env import SwarmEnv
import utils.config as cfg
from utils.config import NUM_DRONES, PHYSICS_VERSION


METRIC_KEYS = [
    "mission_success",
    "unique_target_coverage",
    "targets_completed",
    "return_rate",
    "mission_abort",
    "duplicate_visits",
    "episode_reward",
    "obstacle_collisions",
    "drone_collisions",
    "total_collisions",
    "collision_free",
    "near_obstacle_steps",
    "drones_failed",
    "remaining_energy",
    "energy_consumed",
    "episode_duration",
    "surviving_drones",
]


def _stats(values: list[float], is_binary: bool = False) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {
            "n": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "ci95": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "interval_type": "wilson_95" if is_binary else "normal_95",
        }
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if is_binary:
        z = 1.96
        z2 = z * z
        denom = 1.0 + z2 / n
        center = (mean + z2 / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt((mean * (1.0 - mean)) / n + z2 / (4.0 * n * n))
        ci_low = max(0.0, center - half)
        ci_high = min(1.0, center + half)
        return {
            "n": n,
            "mean": round(mean, 4),
            "median": round(median, 4),
            "std": round(std, 4),
            "ci95": round(half, 4),
            "ci95_low": round(ci_low, 4),
            "ci95_high": round(ci_high, 4),
            "interval_type": "wilson_95",
        }

    ci95 = float(1.96 * std / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 4),
        "median": round(median, 4),
        "std": round(std, 4),
        "ci95": round(ci95, 4),
        "ci95_low": round(mean - ci95, 4),
        "ci95_high": round(mean + ci95, 4),
        "interval_type": "normal_95",
    }


def evaluate_policy(
    policy,
    seeds: list[int],
    curriculum_ep: int = 225,
) -> list[dict]:
    """Evaluate `policy` across `seeds` at fixed curriculum difficulty."""
    env = SwarmEnv()
    env.curriculum_ep = curriculum_ep
    records = []

    for seed in seeds:
        s = env.reset(seed=seed)
        policy.reset(seed=seed)
        ep_reward = 0.0
        done = False

        while not done:
            actions = policy.act(s)
            s, rewards, done = env.step(actions)
            ep_reward += float(np.mean(rewards))

        m = env.episode_metrics()
        rem_energy = m["mean_energy"]
        records.append({
            "policy": policy.name,
            "seed": seed,
            "mission_success": 1.0 if m["mission_success"] else 0.0,
            "unique_target_coverage": float(m["unique_target_coverage"]),
            "targets_completed": float(len(env.global_targets_reached)),
            "return_rate": float(m["return_rate"]),
            "mission_abort": 1.0 if m["mission_abort"] else 0.0,
            "duplicate_visits": float(m["duplicate_visits"]),
            "episode_reward": float(ep_reward),
            "obstacle_collisions": float(m["obstacle_collisions"]),
            "drone_collisions": float(m["drone_collisions"]),
            "total_collisions": float(m["total_collisions"]),
            "collision_free": 1.0 if m["collision_free"] else 0.0,
            "near_obstacle_steps": float(m["near_obstacle_steps"]),
            "drones_failed": float(m["drones_failed"]),
            "remaining_energy": float(rem_energy),
            "energy_consumed": float(1.0 - rem_energy),
            "episode_duration": float(env.t),
            "surviving_drones": float(NUM_DRONES - m["drones_failed"]),
        })

    return records


def _save_plots(summary: dict, output_dir: str) -> list[str]:
    policies = list(summary.keys())
    colors = ["#64748b", "#3b82f6", "#10b981"][:len(policies)]

    plot_specs = [
        ("episode_reward", "Average Episode Reward", "Reward", "avg_reward_comparison.png", 1.0),
        ("mission_success", "Mission Success Rate (%)", "Success Rate (%)", "mission_success_rate_comparison.png", 100.0),
        ("unique_target_coverage", "Unique Target Coverage (%)", "Coverage (%)", "target_coverage_comparison.png", 100.0),
        ("obstacle_collisions", "Drone-Obstacle Collisions per Episode", "Collisions", "obstacle_collision_comparison.png", 1.0),
        ("drone_collisions", "Drone-Drone Collisions per Episode", "Collisions", "drone_collision_comparison.png", 1.0),
        ("remaining_energy", "Remaining Energy at Episode End", "Mean Energy", "remaining_energy_comparison.png", 1.0),
    ]

    saved_paths = []
    for key, title, ylabel, fname, scale in plot_specs:
        means = [summary[p][key]["mean"] * scale for p in policies]
        low_errs = [max(0.0, (summary[p][key]["mean"] - summary[p][key]["ci95_low"]) * scale) for p in policies]
        high_errs = [max(0.0, (summary[p][key]["ci95_high"] - summary[p][key]["mean"]) * scale) for p in policies]

        fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=130)
        bars = ax.bar(
            policies,
            means,
            yerr=[low_errs, high_errs],
            capsize=5,
            color=colors,
            edgecolor="#1e293b",
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        fig.tight_layout()
        out_path = os.path.join(output_dir, fname)
        fig.savefig(out_path)
        plt.close(fig)
        saved_paths.append(out_path)
    return saved_paths


def run_benchmark(
    policies: list,
    episodes: int = 30,
    seed_start: int = 1000,
    curriculum_ep: int = 225,
    output_dir: str = "reports/benchmarks",
    sac_status: str = "Evaluated",
) -> dict:
    """Run fair multi-policy benchmark and save CSV, JSON, Markdown, and PNG plots."""
    os.makedirs(output_dir, exist_ok=True)
    seeds = [seed_start + i for i in range(episodes)]

    all_records = []
    summary = {}
    BINARY_KEYS = {"mission_success", "collision_free", "mission_abort"}
    for pol in policies:
        recs = evaluate_policy(pol, seeds, curriculum_ep=curriculum_ep)
        all_records.extend(recs)
        summary[pol.name] = {
            k: _stats([r[k] for r in recs], is_binary=(k in BINARY_KEYS))
            for k in METRIC_KEYS
        }

    # 1. Per-episode CSV
    csv_path = os.path.join(output_dir, "per_episode_results.csv")
    fieldnames = ["policy", "seed"] + METRIC_KEYS
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    # 2. Aggregated JSON + provenance & config snapshot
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
    config_snapshot = {
        "num_drones": cfg.NUM_DRONES,
        "state_dim": cfg.STATE_DIM,
        "action_dim": cfg.ACTION_DIM,
        "model_arch": cfg.MODEL_ARCH,
        "obs_schema_version": cfg.OBS_SCHEMA_VERSION,
        "mission_planning_mode": cfg.MISSION_PLANNING_MODE,
        "physics_version": cfg.PHYSICS_VERSION,
        "physics_substeps": cfg.PHYSICS_SUBSTEPS,
        "max_steps": cfg.MAX_STEPS,
        "gamma": cfg.GAMMA,
        "tau": cfg.TAU,
        "batch": cfg.BATCH,
        "drone_radius": cfg.DRONE_RADIUS,
        "obstacle_radius": cfg.OBSTACLE_RADIUS,
        "obstacle_body_radius": cfg.OBSTACLE_BODY_RADIUS,
    }
    snapshot_path = os.path.join(output_dir, "config_snapshot.json")
    with open(snapshot_path, "w", encoding="utf-8") as f:
        json.dump(
            {"git_commit": git_commit, "environment": env_meta, "config": config_snapshot},
            f,
            indent=2,
        )

    json_payload = {
        "git_commit": git_commit,
        "environment": env_meta,
        "config_snapshot": config_snapshot,
        "physics_version": PHYSICS_VERSION,
        "episodes": episodes,
        "seed_start": seed_start,
        "seeds": seeds,
        "curriculum_ep": curriculum_ep,
        "sac_status": sac_status,
        "summary": summary,
    }
    json_path = os.path.join(output_dir, "summary_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    # 3. Plots
    plots = _save_plots(summary, output_dir)

    # 4. Markdown Report
    md_path = os.path.join(output_dir, "benchmark_report.md")
    lines = [
        "# DroneOps AI — Policy Benchmark Report",
        "",
        f"- **Physics Version:** `{PHYSICS_VERSION}`",
        f"- **Episodes per Policy:** `{episodes}` (seeds `{seed_start}`..`{seed_start + episodes - 1}`)",
        f"- **Evaluation Difficulty:** Curriculum Phase 3 (`curriculum_ep = {curriculum_ep}`)",
        f"- **SAC Status:** {sac_status}",
        "",
        "## Summary Comparison (Mean ± 95% CI)",
        "",
        "| Policy | Success Rate | Target Coverage | Avg Reward | Obstacle Collisions | Drone Collisions | Collision-Free Ep | Remaining Energy | Surviving Drones |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pname, s in summary.items():
        ms = s["mission_success"]
        cf = s["collision_free"]
        lines.append(
            f"| {pname} "
            f"| {ms['mean']*100:.1f}% [{ms['ci95_low']*100:.1f}%, {ms['ci95_high']*100:.1f}%] "
            f"| {s['unique_target_coverage']['mean']*100:.1f}% ± {s['unique_target_coverage']['ci95']*100:.1f}% "
            f"| {s['episode_reward']['mean']:.2f} ± {s['episode_reward']['ci95']:.2f} "
            f"| {s['obstacle_collisions']['mean']:.2f} ± {s['obstacle_collisions']['ci95']:.2f} "
            f"| {s['drone_collisions']['mean']:.2f} ± {s['drone_collisions']['ci95']:.2f} "
            f"| {cf['mean']*100:.1f}% [{cf['ci95_low']*100:.1f}%, {cf['ci95_high']*100:.1f}%] "
            f"| {s['remaining_energy']['mean']:.3f} ± {s['remaining_energy']['ci95']:.3f} "
            f"| {s['surviving_drones']['mean']:.2f} |"
        )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return {
        "summary": summary,
        "csv_path": csv_path,
        "json_path": json_path,
        "md_path": md_path,
        "plots": plots,
    }
