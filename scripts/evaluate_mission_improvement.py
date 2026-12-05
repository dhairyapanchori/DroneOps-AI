"""Evaluate Random, Heuristic, Baseline MLP-SAC, and Improved MLP-SAC on held-out seeds 3000..3099."""

from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env.swarm_env import SwarmEnv
from evaluation.benchmark import _stats
from evaluation.policies import HeuristicPolicy, RandomPolicy, SACPolicy
from utils.config import ALLOCATOR_MODE_OPTIMAL, REWARD_MODE_PROGRESS


def main() -> None:
    out_dir = "reports/mission_improvement_3000_3099"
    os.makedirs(out_dir, exist_ok=True)
    seeds = list(range(3000, 3100))

    policies = [
        ("Random", RandomPolicy(seed=3000), {}),
        ("Heuristic", HeuristicPolicy(), {}),
        ("MLP-SAC Baseline", SACPolicy("checkpoints/final_simple_seed42"), {}),
        (
            "MLP-SAC Improved",
            SACPolicy("checkpoints/mission_improved_seed42"),
            {
                "reward_mode": REWARD_MODE_PROGRESS,
                "allocator_mode": ALLOCATOR_MODE_OPTIMAL,
                "stagnation_reassign": True,
            },
        ),
    ]

    all_rows = []
    summary = {}
    by_policy_seed = {}

    for pname, pol, env_kw in policies:
        recs = []
        for seed in seeds:
            env = SwarmEnv(seed=seed, **env_kw)
            env.curriculum_ep = 225
            obs = env.reset(seed=seed)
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
                "targets_completed": len(env.global_targets_reached),
                "unfinished_targets": len(env.targets) - len(env.global_targets_reached),
                "obstacle_collisions": int(m["obstacle_collisions"]),
                "drone_collisions": int(m["drone_collisions"]),
                "total_collisions": int(m["total_collisions"]),
                "collision_free": 1.0 if m["collision_free"] else 0.0,
                "near_obstacle_steps": int(m["near_obstacle_steps"]),
                "drones_failed": int(m["drones_failed"]),
                "remaining_energy": float(m["mean_energy"]),
                "energy_consumed": float(1.0 - m["mean_energy"]),
                "return_rate": float(m["return_rate"]),
                "episode_reward": float(ep_r),
                "duration": int(env.t),
            }
            recs.append(row)
            all_rows.append(row)
        by_policy_seed[pname] = {r["seed"]: r for r in recs}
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

    base_s = by_policy_seed["MLP-SAC Baseline"]
    imp_s = by_policy_seed["MLP-SAC Improved"]
    paired_succ_diff = [imp_s[s]["mission_success"] - base_s[s]["mission_success"] for s in seeds]
    paired_col_diff = [imp_s[s]["total_collisions"] - base_s[s]["total_collisions"] for s in seeds]
    paired = {
        "improved_won_baseline_lost": sum(1 for x in paired_succ_diff if x > 0),
        "baseline_won_improved_lost": sum(1 for x in paired_succ_diff if x < 0),
        "both_same": sum(1 for x in paired_succ_diff if x == 0),
        "mean_paired_success_diff_pp": round(float(np.mean(paired_succ_diff)) * 100.0, 2),
        "mean_paired_collision_diff": round(float(np.mean(paired_col_diff)), 2),
    }

    with open(os.path.join(out_dir, "episodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "paired": paired}, f, indent=2)

    print("PAIRED 3000..3099:", json.dumps(paired, indent=2))
    for pname, s in summary.items():
        ms = s["mission_success"]
        cf = s["collision_free"]
        print(
            f"{pname:18s} | succ={ms['mean']*100:5.1f}% [{ms['ci95_low']*100:4.1f}%, {ms['ci95_high']*100:4.1f}%] | "
            f"cov={s['unique_target_coverage']['mean']*100:5.1f}% | col={s['total_collisions']['mean']:5.2f} "
            f"(obs={s['obstacle_collisions']['mean']:4.2f}, dr={s['drone_collisions']['mean']:4.2f}) | "
            f"col_free={cf['mean']*100:5.1f}% [{cf['ci95_low']*100:4.1f}%, {cf['ci95_high']*100:4.1f}%] | "
            f"eng={s['remaining_energy']['mean']:.3f} | ret={s['return_rate']['mean']*100:4.1f}%"
        )


if __name__ == "__main__":
    main()
