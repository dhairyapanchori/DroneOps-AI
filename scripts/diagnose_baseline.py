"""Diagnose why baseline MLP-SAC fails on validation scenarios 500..549 (Phase 3)."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env.swarm_env import SwarmEnv
from evaluation.policies import SACPolicy
from ml.planner.mission_state import MissionPhase


def diagnose(ckpt_dir: str = "checkpoints/final_simple_seed42", seeds=range(500, 550)) -> dict:
    pol = SACPolicy(checkpoint_dir=ckpt_dir)
    records = []

    for seed in seeds:
        env = SwarmEnv(seed=seed)
        env.curriculum_ep = 225
        obs = env.reset(seed=seed)
        pol.reset(seed=seed)

        target_completion_times: dict[int, int] = {}
        assigned_approach_steps = {i: 0 for i in range(6)}
        unassigned_live_steps = 0
        unassigned_action_norms = []
        assigned_action_norms = []
        assignments_seen = 0
        reassignments = 0
        prev_assign = dict(env.planner.state.coordination.drone_assignments)
        assignments_seen += sum(1 for v in prev_assign.values() if v is not None)

        return_trigger_reason = "none"
        prev_phase = env.planner.state.phase
        min_dist_to_unfinished = {ti: float("inf") for ti in range(len(env.targets))}

        done = False
        while not done:
            # Track min distance to unfinished targets
            for ti, tgt in enumerate(env.targets):
                if ti not in env.global_targets_reached:
                    for d in env.active_drones():
                        dist = float(np.linalg.norm(d.pos - tgt))
                        if dist < min_dist_to_unfinished[ti]:
                            min_dist_to_unfinished[ti] = dist

            # Track assigned approach steps & unassigned steps
            cs = env.planner.state.coordination
            pre_dists = {}
            for d in env.active_drones():
                tid = cs.drone_assignments.get(d.id) if cs else None
                if tid is not None and prev_phase is not MissionPhase.RETURN:
                    pre_dists[d.id] = float(np.linalg.norm(d.pos - env.targets[tid]))

            actions = pol.act(obs)
            for d in env.active_drones():
                tid = cs.drone_assignments.get(d.id) if cs else None
                anorm = float(np.linalg.norm(actions[d.id]))
                if tid is None and prev_phase is not MissionPhase.RETURN:
                    unassigned_live_steps += 1
                    unassigned_action_norms.append(anorm)
                elif tid is not None:
                    assigned_action_norms.append(anorm)

            obs, _, done = env.step(actions)

            for ti in env.global_targets_reached:
                if ti not in target_completion_times:
                    target_completion_times[ti] = env.t

            for did, d_prev in pre_dists.items():
                d_obj = env.drones[did]
                tid = cs.drone_assignments.get(did) if cs else None
                if d_obj.alive and tid is not None:
                    d_now = float(np.linalg.norm(d_obj.pos - env.targets[tid]))
                    if d_now < d_prev - 1e-3:
                        assigned_approach_steps[did] += 1

            cur_assign = dict(env.planner.state.coordination.drone_assignments)
            for did in range(6):
                if cur_assign.get(did) != prev_assign.get(did):
                    if cur_assign.get(did) is not None:
                        assignments_seen += 1
                        if prev_assign.get(did) is not None:
                            reassignments += 1
            prev_assign = cur_assign

            cur_phase = env.planner.state.phase
            if prev_phase is not MissionPhase.RETURN and cur_phase is MissionPhase.RETURN:
                if len(env.global_targets_reached) == len(env.targets):
                    return_trigger_reason = "objectives_complete"
                else:
                    return_trigger_reason = "energy_threshold"
            prev_phase = cur_phase

        m = env.episode_metrics()
        unfinished = [ti for ti in range(len(env.targets)) if ti not in env.global_targets_reached]
        final_dists_unfinished = []
        for ti in unfinished:
            alive_dists = [float(np.linalg.norm(d.pos - env.targets[ti])) for d in env.active_drones()]
            final_dists_unfinished.append(min(alive_dists) if alive_dists else float("inf"))

        records.append(
            {
                "seed": seed,
                "mission_success": bool(m["mission_success"]),
                "targets_completed": len(env.global_targets_reached),
                "unfinished_targets": len(unfinished),
                "obstacle_collisions": int(m["obstacle_collisions"]),
                "drone_collisions": int(m["drone_collisions"]),
                "collision_free": bool(m["collision_free"]),
                "remaining_energy": round(float(m["mean_energy"]), 4),
                "drones_failed": int(m["drones_failed"]),
                "final_phase": env.planner.state.phase.name,
                "return_trigger_reason": return_trigger_reason,
                "duration": int(env.t),
                "assignments": int(assignments_seen),
                "reassignments": int(reassignments),
                "unassigned_live_steps": int(unassigned_live_steps),
                "mean_unassigned_act_norm": round(float(np.mean(unassigned_action_norms)) if unassigned_action_norms else 0.0, 3),
                "mean_assigned_act_norm": round(float(np.mean(assigned_action_norms)) if assigned_action_norms else 0.0, 3),
                "approach_steps_total": int(sum(assigned_approach_steps.values())),
                "min_dists_unfinished": [round(min_dist_to_unfinished[ti], 3) for ti in unfinished],
                "final_dists_unfinished": [round(x, 3) for x in final_dists_unfinished],
                "target_times": target_completion_times,
                "near_obstacle_steps": int(m["near_obstacle_steps"]),
            }
        )

    os.makedirs("reports", exist_ok=True)
    with open("reports/diagnosis_val_500_549.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    succ = sum(1 for r in records if r["mission_success"])
    fail_recs = [r for r in records if not r["mission_success"]]
    near_miss = sum(1 for r in fail_recs if any(d < 2.5 for d in r["min_dists_unfinished"]))
    early_return = sum(1 for r in fail_recs if r["return_trigger_reason"] == "energy_threshold")
    high_col_fail = sum(1 for r in fail_recs if (r["obstacle_collisions"] + r["drone_collisions"]) >= 5)

    summary = {
        "total_scenarios": len(records),
        "success_count": succ,
        "success_rate_pct": round(succ * 100.0 / len(records), 1),
        "mean_coverage_pct": round(float(np.mean([r["targets_completed"] / 3.0 for r in records])) * 100.0, 1),
        "mean_obs_col": round(float(np.mean([r["obstacle_collisions"] for r in records])), 2),
        "mean_drone_col": round(float(np.mean([r["drone_collisions"] for r in records])), 2),
        "collision_free_pct": round(sum(1 for r in records if r["collision_free"]) * 100.0 / len(records), 1),
        "mean_energy": round(float(np.mean([r["remaining_energy"] for r in records])), 4),
        "failed_episodes": len(fail_recs),
        "failed_near_miss_min_dist_lt_2_5": near_miss,
        "failed_early_energy_return": early_return,
        "failed_with_ge5_collisions": high_col_fail,
        "mean_unassigned_act_norm": round(float(np.mean([r["mean_unassigned_act_norm"] for r in records])), 3),
        "mean_assigned_act_norm": round(float(np.mean([r["mean_assigned_act_norm"] for r in records])), 3),
        "mean_duration_success": round(float(np.mean([r["duration"] for r in records if r["mission_success"]])) if succ else 0.0, 1),
        "mean_duration_fail": round(float(np.mean([r["duration"] for r in fail_recs])) if fail_recs else 0.0, 1),
    }
    print("DIAGNOSIS SUMMARY:", json.dumps(summary, indent=2))
    print("\nSample Failed Scenarios (first 8):")
    for r in fail_recs[:8]:
        print(
            f"  seed={r['seed']} completed={r['targets_completed']}/3 dur={r['duration']} "
            f"obs_col={r['obstacle_collisions']} dr_col={r['drone_collisions']} "
            f"min_unfin={r['min_dists_unfinished']} final_unfin={r['final_dists_unfinished']} "
            f"ret={r['return_trigger_reason']} eng={r['remaining_energy']}"
        )
    return summary


if __name__ == "__main__":
    diagnose()
