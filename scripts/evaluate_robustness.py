"""Fair evaluation for Spawn-Safe & Obstacle-Robust Safe-v2 across seeds 42, 43, 44.

Supports:
  --split val    -> development validation scenarios 6000..6049 (n=50)
  --split final  -> fresh held-out scenarios 5000..5099 (n=100)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env.swarm_env import SwarmEnv, validate_spawn_geometry
from evaluation.benchmark import _stats
from evaluation.policies import HeuristicPolicy, SACPolicy
from utils.config import (
    ALLOCATOR_MODE_OPTIMAL,
    CPA_RISK_WEIGHT,
    OBS_CPA_RISK_WEIGHT,
    REWARD_MODE_PROGRESS,
)


def _eval_split(name: str, seeds: list[int], out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    safe_env_kw = {
        "reward_mode": REWARD_MODE_PROGRESS,
        "allocator_mode": ALLOCATOR_MODE_OPTIMAL,
        "stagnation_reassign": True,
        "include_rel_vel": True,
        "cpa_risk_weight": CPA_RISK_WEIGHT,
        "obs_cpa_risk_weight": OBS_CPA_RISK_WEIGHT,
    }
    candidates = [
        ("Heuristic", HeuristicPolicy(), safe_env_kw),
        ("Existing Safe-v2 (seed 42)", "checkpoints/mission_safe_seed42", safe_env_kw),
        ("New Safe-v2 (seed 42)", "checkpoints/mission_safe_v3_seed42", safe_env_kw),
        ("New Safe-v2 (seed 43)", "checkpoints/mission_safe_v3_seed43", safe_env_kw),
        ("New Safe-v2 (seed 44)", "checkpoints/mission_safe_v3_seed44", safe_env_kw),
    ]

    policies = []
    for pname, pol_or_path, env_kw in candidates:
        if isinstance(pol_or_path, str):
            if not os.path.isdir(pol_or_path):
                print(f"[SKIP] Missing checkpoint: {pol_or_path}")
                continue
            pol = SACPolicy(pol_or_path)
        else:
            pol = pol_or_path
        policies.append((pname, pol, env_kw))

    all_rows = []
    summary = {}
    by_policy_seed = {}
    spawn_stats = {}

    for pname, pol, env_kw in policies:
        recs = []
        spawn_violations = 0
        attempts_list = []
        rejections_list = []
        for seed in seeds:
            env = SwarmEnv(seed=seed, **env_kw)
            env.curriculum_ep = 225
            obs = env.reset(seed=seed)
            ok, _ = validate_spawn_geometry(
                np.array([d.pos for d in env.drones]),
                env.obstacles,
                safety_margin=env.spawn_safety_margin,
            )
            if not ok:
                spawn_violations += 1
            attempts_list.append(env.last_spawn_attempts)
            rejections_list.append(env.last_spawn_rejections)

            pol.reset(seed=seed)
            ep_r = 0.0
            done = False
            while not done:
                a = pol.act(obs)
                obs, r, done = env.step(a)
                ep_r += float(np.mean(r))
            m = env.episode_metrics()
            row = {
                "policy": pname,
                "seed": seed,
                "mission_success": 1.0 if m["mission_success"] else 0.0,
                "unique_target_coverage": float(m["unique_target_coverage"]),
                "obstacle_collisions": int(m["obstacle_collisions"]),
                "drone_collisions": int(m["drone_collisions"]),
                "total_collisions": int(m["total_collisions"]),
                "collision_free": 1.0 if m["collision_free"] else 0.0,
                "remaining_energy": float(m["mean_energy"]),
                "return_rate": float(m["return_rate"]),
                "episode_reward": float(ep_r),
                "spawn_attempts": int(env.last_spawn_attempts),
                "spawn_rejections": int(env.last_spawn_rejections),
            }
            recs.append(row)
            all_rows.append(row)

        by_policy_seed[pname] = {r["seed"]: r for r in recs}
        spawn_stats[pname] = {
            "spawn_violations": int(spawn_violations),
            "total_attempts": int(sum(attempts_list)),
            "total_rejections": int(sum(rejections_list)),
            "mean_attempts": float(np.mean(attempts_list)),
            "max_attempts": int(max(attempts_list)),
        }
        summary[pname] = {
            "mission_success": _stats([r["mission_success"] for r in recs], is_binary=True),
            "unique_target_coverage": _stats([r["unique_target_coverage"] for r in recs]),
            "obstacle_collisions": _stats([r["obstacle_collisions"] for r in recs]),
            "drone_collisions": _stats([r["drone_collisions"] for r in recs]),
            "total_collisions": _stats([r["total_collisions"] for r in recs]),
            "collision_free": _stats([r["collision_free"] for r in recs], is_binary=True),
            "remaining_energy": _stats([r["remaining_energy"] for r in recs]),
            "return_rate": _stats([r["return_rate"] for r in recs]),
            "episode_reward": _stats([r["episode_reward"] for r in recs]),
        }

    # Multi-seed aggregation across New Safe-v2 seeds 42, 43, 44
    new_names = [n for n in ("New Safe-v2 (seed 42)", "New Safe-v2 (seed 43)", "New Safe-v2 (seed 44)") if n in summary]
    multi_seed = {}
    if new_names:
        for metric in (
            "mission_success",
            "unique_target_coverage",
            "total_collisions",
            "drone_collisions",
            "obstacle_collisions",
            "collision_free",
            "remaining_energy",
            "return_rate",
        ):
            vals = [summary[n][metric]["mean"] for n in new_names]
            multi_seed[metric] = {
                "mean_across_seeds": float(np.mean(vals)),
                "std_across_seeds": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "min_seed": float(np.min(vals)),
                "max_seed": float(np.max(vals)),
            }

    # Paired comparisons vs Existing Safe-v2 (seed 42)
    paired = {}
    if "Existing Safe-v2 (seed 42)" in by_policy_seed:
        base = by_policy_seed["Existing Safe-v2 (seed 42)"]
        for n in new_names:
            cur = by_policy_seed[n]
            paired[n] = {
                "succ_diff_pp": float(np.mean([cur[s]["mission_success"] - base[s]["mission_success"] for s in seeds]) * 100.0),
                "col_diff": float(np.mean([cur[s]["total_collisions"] - base[s]["total_collisions"] for s in seeds])),
                "obs_col_diff": float(np.mean([cur[s]["obstacle_collisions"] - base[s]["obstacle_collisions"] for s in seeds])),
                "drone_col_diff": float(np.mean([cur[s]["drone_collisions"] - base[s]["drone_collisions"] for s in seeds])),
                "col_free_diff_pp": float(np.mean([cur[s]["collision_free"] - base[s]["collision_free"] for s in seeds]) * 100.0),
            }

    report = {
        "split": name,
        "n_episodes": len(seeds),
        "seed_range": [seeds[0], seeds[-1]],
        "summary": summary,
        "multi_seed_summary": multi_seed,
        "paired_vs_existing_safe_v2": paired,
        "spawn_stats": spawn_stats,
    }

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if all_rows:
        with open(os.path.join(out_dir, "episodes.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    print(f"\n=== {name} (n={len(seeds)}, seeds {seeds[0]}..{seeds[-1]}) ===")
    for pname, st in summary.items():
        ms = st["mission_success"]
        cf = st["collision_free"]
        print(
            f"{pname:26s} | succ={ms['mean']*100:5.1f}% [{ms['ci95_low']*100:5.1f}%, {ms['ci95_high']*100:5.1f}%] "
            f"| cov={st['unique_target_coverage']['mean']*100:5.1f}% "
            f"| col={st['total_collisions']['mean']:5.2f} "
            f"(obs={st['obstacle_collisions']['mean']:5.2f}, dr={st['drone_collisions']['mean']:5.2f}) "
            f"| col_free={cf['mean']*100:5.1f}% [{cf['ci95_low']*100:5.1f}%, {cf['ci95_high']*100:5.1f}%] "
            f"| eng={st['remaining_energy']['mean']:.3f} "
            f"| ret={st['return_rate']['mean']*100:5.1f}% "
            f"| spawn_viol={spawn_stats[pname]['spawn_violations']}, rej={spawn_stats[pname]['total_rejections']}"
        )
    if multi_seed:
        print(
            f"\n[3-Seed Mean±SD] succ={multi_seed['mission_success']['mean_across_seeds']*100:.1f}±{multi_seed['mission_success']['std_across_seeds']*100:.1f}% "
            f"| col={multi_seed['total_collisions']['mean_across_seeds']:.2f}±{multi_seed['total_collisions']['std_across_seeds']:.2f} "
            f"(obs={multi_seed['obstacle_collisions']['mean_across_seeds']:.2f}±{multi_seed['obstacle_collisions']['std_across_seeds']:.2f}, "
            f"dr={multi_seed['drone_collisions']['mean_across_seeds']:.2f}±{multi_seed['drone_collisions']['std_across_seeds']:.2f}) "
            f"| col_free={multi_seed['collision_free']['mean_across_seeds']*100:.1f}±{multi_seed['collision_free']['std_across_seeds']*100:.1f}%"
        )
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate Spawn-Safe & Obstacle-Robust Safe-v2")
    parser.add_argument("--split", choices=["val", "final"], required=True)
    args = parser.parse_args()
    if args.split == "val":
        _eval_split("Validation", list(range(6000, 6050)), "reports/robustness_val_6000_6049")
    else:
        _eval_split("Held-Out Final", list(range(5000, 5100)), "reports/robustness_final_5000_5099")


if __name__ == "__main__":
    main()
