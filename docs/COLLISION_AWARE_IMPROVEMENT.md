# DroneOps AI — Collision-Aware Improvement (`mlp_sac_collision_aware_v2`)

**Branch:** `feature/safe-mission-completion`  
**Base Commit:** `2082bec`  
**Checkpoints:** `checkpoints/final_simple_seed42/` (20-D baseline), `checkpoints/mission_improved_seed42/` (20-D improved), `checkpoints/mission_safe_seed42/` (22-D collision-aware)

---

## 1. Why Collisions Increased in the 87% Improved Model (`500..549`)
In [COLLISION_DIAGNOSIS.md](file:///c:/Users/Lenovo/Desktop/drone-swarm/docs/COLLISION_DIAGNOSIS.md), replacing absolute proximity hovering with progress shaping made drones fly decisively into target zones, raising collisions to `6.10/ep` on `500..549` (`5.00` drone-drone + `1.10` obstacle):
- **`235 / 250` (`94.0%`)** of drone-drone collisions had predicted `d_cpa < 0.70` prior to impact.
- **`53 / 55` (`96.4%`)** of obstacle collisions had predicted `d_cpa < 1.35` prior to impact.
- The 20-D observation lacked nearest-neighbor relative velocity, and post-impact penalties arrived too late for bounded acceleration (`±0.2/step`).

---

## 2. Implemented Changes (`mlp_sac_collision_aware_v2`)
1. **22-D Observation (`goal_conditioned_collision_v2`, [core/drone.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/core/drone.py)):**
   - Appended `[rel_vx, rel_vy] = (nearest_neighbor_vel - own_vel) / VEL_SCALE` for the exact same nearest alive neighbor used for `nearest_n_dir` (zeros if alone or dead).
   - Shared `SACActorNet` (`22 → 256 → 256 → 128 → 2`) and twin `SACCriticNet` (`24 → 256 → 256 → 1`).
2. **Predictive Drone-Drone CPA Risk ([env/swarm_env.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/env/swarm_env.py)):**
   - `t_cpa = clamp(-dot(r, v) / (dot(v, v) + 1e-8), 0, 2.0)`, `d_cpa = norm(r + t_cpa * v)`.
   - Applied symmetrically to converging/close live pairs (`d_cpa < 1.6`, `cpa_risk_weight = 0.35`, capped at `0.8/drone/step`). Diverging safe pairs receive `0.0`.
   - *Note:* Constant-velocity CPA is a predictive approximation, not a formal collision guarantee.
3. **Predictive Obstacle CPA Risk ([env/swarm_env.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/env/swarm_env.py)):**
   - For drones moving *toward* an obstacle (`dot(r_to_obs, vel) > 0`), penalizes `d_cpa < 2.0` (`obs_cpa_risk_weight = 0.25`, capped at `0.6/drone/step`).
4. **Preserved Mission Improvements:** Potential-based progress shaping, `TEAM_COMPLETION_BONUS = 1.5`, `TERMINAL_UNFINISHED_PENALTY = 0.5`, `OptimalOneToOneAllocator`, stagnation reassignment, and unassigned standby.

---

## 3. Held-Out Evaluation Results (`4000..4099`, `n=100`, Phase 3)

| Policy | Mission Success (Wilson 95% CI) | Coverage | Total Collisions (`obs + drone`) | Collision-Free (Wilson 95% CI) | Remaining Energy | Return Rate |
|---|---:|---:|---:|---:|---:|---:|
| `Heuristic` | 90.0% [82.6%, 94.5%] | 96.7% | 34.81 (15.59 + 19.22) | 0.0% [0.0%, 3.7%] | 0.886 | 17.8% |
| `MLP-SAC Baseline (20D)` | 61.0% [51.2%, 70.0%] | 80.3% | 6.13 (1.52 + 4.61) | 30.0% [21.9%, 39.6%] | 0.984 | 40.0% |
| `MLP-SAC Improved (20D)` | **92.0% [85.0%, 95.9%]** | **97.0%** | 4.56 (1.43 + 3.13) | 10.0% [5.5%, 17.4%] | 0.980 | 21.4% |
| `MLP-SAC Safe-v2 (22D)` | **83.0% [74.5%, 89.1%]** | **92.3%** | **2.77 (1.58 + 1.19)** | 12.0% [7.0%, 19.8%] | 0.980 | 17.0% |

- **Key Gain:** `MLP-SAC Safe-v2 (22D)` cut total collisions by **55% vs Baseline** (`6.13 → 2.77`) and **39% vs Improved** (`4.56 → 2.77`), driven by a **3.9× drop in drone-drone collisions** (`4.61 → 1.19`), while retaining **`83.0%` mission success** (`+22.0 pp` over Baseline), **`92.3%` coverage**, and **`0.980` energy**.

---

## 4. Remaining Limitations
- Collision-free episode rate (`12.0%`) remains below `Baseline` (`30.0%`) largely due to `1.58` obstacle collisions/ep (including `step=1` reset overlaps).
- Only training seed `42` (`500` eps, `43m 57s` on CPU) completed; seeds `43` and `44` can be run with:
  ```powershell
  .\.venv\Scripts\python.exe main.py --episodes 500 --seed 43 --model-arch mlp_sac_collision_aware_v2 --reward-mode progress_potential_v1 --allocator-mode optimal_v1 --stagnation-reassign --unassigned-standby --checkpoint-dir checkpoints/mission_safe_seed43 --no-dashboard
  .\.venv\Scripts\python.exe main.py --episodes 500 --seed 44 --model-arch mlp_sac_collision_aware_v2 --reward-mode progress_potential_v1 --allocator-mode optimal_v1 --stagnation-reassign --unassigned-standby --checkpoint-dir checkpoints/mission_safe_seed44 --no-dashboard
  ```
