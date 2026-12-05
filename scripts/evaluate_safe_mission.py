"""Evaluate Baseline, Improved (20-D), Collision-Aware (22-D), and Heuristic on val (500..549) and held-out (4000..4099)."""

from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env.swarm_env import SwarmEnv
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
    policies = [
        ("Heuristic", HeuristicPolicy(), {}),
        ("MLP-SAC Baseline (20D)", SACPolicy("checkpoints/final_simple_seed42"), {}),
        (
            "MLP-SAC Improved (20D)",
            SACPolicy("checkpoints/mission_improved_seed42"),
            {
                "reward_mode": REWARD_MODE_PROGRESS,
                "allocator_mode": ALLOCATOR_MODE_OPTIMAL,
                "stagnation_reassign": True,
            },
        ),
        (
            "MLP-SAC Safe-v2 (22D)",
            SACPolicy("checkpoints/mission_safe_seed42"),
            {
                "reward_mode": REWARD_MODE_PROGRESS,
                "allocator_mode": ALLOCATOR_MODE_OPTIMAL,
                "stagnation_reassign": True,
                "include_rel_vel": True,
                "cpa_risk_weight": CPA_RISK_WEIGHT,
                "obs_cpa_risk_weight": OBS_CPA_RISK_WEIGHT,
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
                "obstacle_collisions": int(m["obstacle_collisions"]),
                "drone_collisions": int(m["drone_collisions"]),
                "total_collisions": int(m["total_collisions"]),
                "collision_free": 1.0 if m["collision_free"] else 0.0,
                "remaining_energy": float(m["mean_energy"]),
                "return_rate": float(m["return_rate"]),
                "episode_reward": float(ep_r),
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

    imp = by_policy_seed["MLP-SAC Improved (20D)"]
    safe = by_policy_seed["MLP-SAC Safe-v2 (22D)"]
    paired = {
        "safe_vs_improved_succ_diff_pp": round(
            float(np.mean([safe[s]["mission_success"] - imp[s]["mission_success"] for s in seeds])) * 100.0, 2
        ),
        "safe_vs_improved_col_diff": round(
            float(np.mean([safe[s]["total_collisions"] - imp[s]["total_collisions"] for s in seeds])), 2
        ),
        "safe_vs_improved_col_free_diff_pp": round(
            float(np.mean([safe[s]["collision_free"] - imp[s]["collision_free"] for s in seeds])) * 100.0, 2
        ),
    }

    with open(os.path.join(out_dir, "episodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "paired": paired}, f, indent=2)

    print(f"\n=== {name} (n={len(seeds)}) ===")
    print("PAIRED (Safe-v2 vs Improved):", json.dumps(paired))
    for pname, s in summary.items():
        ms = s["mission_success"]
        cf = s["collision_free"]
        print(
            f"{pname:24s} | succ={ms['mean']*100:5.1f}% [{ms['ci95_low']*100:4.1f}%, {ms['ci95_high']*100:4.1f}%] | "
            f"cov={s['unique_target_coverage']['mean']*100:5.1f}% | col={s['total_collisions']['mean']:5.2f} "
            f"(obs={s['obstacle_collisions']['mean']:4.2f}, dr={s['drone_collisions']['mean']:4.2f}) | "
            f"col_free={cf['mean']*100:5.1f}% [{cf['ci95_low']*100:4.1f}%, {cf['ci95_high']*100:4.1f}%] | "
            f"eng={s['remaining_energy']['mean']:.3f} | ret={s['return_rate']['mean']*100:4.1f}%"
        )
    return summary


def main() -> None:
    _eval_split("Validation", list(range(500, 550)), "reports/safe_validation_500_549")
    _eval_split("Held-Out Test", list(range(4000, 4100)), "reports/safe_heldout_4000_4099")


if __name__ == "__main__":
    main()
