"""Collision root-cause diagnosis on validation scenarios 500..549 for mission_improved_seed42."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env.swarm_env import SwarmEnv
from evaluation.policies import SACPolicy
from utils.config import ALLOCATOR_MODE_OPTIMAL, REWARD_MODE_PROGRESS


def _cpa(pos_a, vel_a, pos_b, vel_b, horizon=2.0):
    r = pos_b - pos_a
    v = vel_b - vel_a
    v_sq = float(np.dot(v, v))
    if v_sq < 1e-8:
        return 0.0, float(np.linalg.norm(r))
    t_cpa = float(np.clip(-np.dot(r, v) / (v_sq + 1e-8), 0.0, horizon))
    d_cpa = float(np.linalg.norm(r + t_cpa * v))
    return t_cpa, d_cpa


def main() -> None:
    pol = SACPolicy("checkpoints/mission_improved_seed42")
    drone_events = []
    obs_events = []

    for seed in range(500, 550):
        env = SwarmEnv(
            seed=seed,
            reward_mode=REWARD_MODE_PROGRESS,
            allocator_mode=ALLOCATOR_MODE_OPTIMAL,
            stagnation_reassign=True,
        )
        env.curriculum_ep = 225
        obs = env.reset(seed=seed)
        pol.reset(seed=seed)
        prev_assign = dict(env.planner.state.coordination.drone_assignments)
        last_reassign = {i: -999 for i in range(6)}

        done = False
        while not done:
            pre_pos = {d.id: d.pos.copy() for d in env.drones}
            pre_vel = {d.id: d.vel.copy() for d in env.drones}
            pre_obs_contacts = set(env._active_obs_contacts)
            pre_dr_contacts = set(env._active_drone_contacts)
            cur_assign = dict(env.planner.state.coordination.drone_assignments)
            for i in range(6):
                if cur_assign.get(i) != prev_assign.get(i):
                    last_reassign[i] = env.t
            prev_assign = cur_assign

            actions = pol.act(obs)
            obs, _, done = env.step(actions)

            new_obs = env._active_obs_contacts - pre_obs_contacts
            new_dr = env._active_drone_contacts - pre_dr_contacts

            for did, oi in new_obs:
                o_pos = env.obstacles[oi]
                r_vec = o_pos - pre_pos[did]
                d_pre = float(np.linalg.norm(r_vec))
                _, d_cpa = _cpa(pre_pos[did], pre_vel[did], o_pos, np.zeros(2))
                obs_events.append(
                    {
                        "seed": seed,
                        "step": env.t,
                        "drone_id": did,
                        "obs_id": oi,
                        "pre_dist": round(d_pre, 3),
                        "pred_d_cpa": round(d_cpa, 3),
                        "speed": round(float(np.linalg.norm(pre_vel[did])), 3),
                        "unassigned": cur_assign.get(did) is None,
                        "recent_reassign": (env.t - last_reassign[did]) <= 10,
                    }
                )

            for id_a, id_b in new_dr:
                r_vec = pre_pos[id_b] - pre_pos[id_a]
                v_vec = pre_vel[id_b] - pre_vel[id_a]
                d_pre = float(np.linalg.norm(r_vec))
                t_cpa, d_cpa = _cpa(pre_pos[id_a], pre_vel[id_a], pre_pos[id_b], pre_vel[id_b])
                ta, tb = cur_assign.get(id_a), cur_assign.get(id_b)
                drone_events.append(
                    {
                        "seed": seed,
                        "step": env.t,
                        "pair": [id_a, id_b],
                        "pre_dist": round(d_pre, 3),
                        "t_cpa": round(t_cpa, 3),
                        "pred_d_cpa": round(d_cpa, 3),
                        "rel_speed": round(float(np.linalg.norm(v_vec)), 3),
                        "same_target": (ta is not None and ta == tb),
                        "either_unassigned": (ta is None or tb is None),
                        "recent_reassign": ((env.t - last_reassign[id_a]) <= 10 or (env.t - last_reassign[id_b]) <= 10),
                    }
                )

    os.makedirs("reports", exist_ok=True)
    with open("reports/collision_diagnosis_500_549.json", "w", encoding="utf-8") as f:
        json.dump({"drone_events": drone_events, "obs_events": obs_events}, f, indent=2)

    n_dr = len(drone_events)
    n_obs = len(obs_events)
    summary = {
        "total_drone_collisions": n_dr,
        "total_obs_collisions": n_obs,
        "mean_drone_col_per_ep": round(n_dr / 50.0, 2),
        "mean_obs_col_per_ep": round(n_obs / 50.0, 2),
        "drone_either_unassigned": sum(1 for e in drone_events if e["either_unassigned"]),
        "drone_both_assigned": sum(1 for e in drone_events if not e["either_unassigned"]),
        "drone_recent_reassign": sum(1 for e in drone_events if e["recent_reassign"]),
        "drone_pred_cpa_lt_0_70": sum(1 for e in drone_events if e["pred_d_cpa"] < 0.70),
        "drone_mean_rel_speed": round(float(np.mean([e["rel_speed"] for e in drone_events])) if n_dr else 0.0, 3),
        "obs_unassigned": sum(1 for e in obs_events if e["unassigned"]),
        "obs_pred_cpa_lt_1_35": sum(1 for e in obs_events if e["pred_d_cpa"] < 1.35),
        "obs_mean_speed": round(float(np.mean([e["speed"] for e in obs_events])) if n_obs else 0.0, 3),
    }
    print("COLLISION DIAGNOSIS (500..549):", json.dumps(summary, indent=2))
    print("\nSample drone collisions:", drone_events[:5])
    print("Sample obs collisions:", obs_events[:5])


if __name__ == "__main__":
    main()
