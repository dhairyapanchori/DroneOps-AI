# DroneOps AI — Baseline Mission Success Diagnosis (`VAL_SEEDS = 500..549`)

**Diagnostic Script:** [diagnose_baseline.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/scripts/diagnose_baseline.py)  
**Evaluated Checkpoint:** `checkpoints/final_simple_seed42` (`mlp_sac_v1`, 500 episodes, seed 42)  
**Scenarios:** `50` Phase 3 validation scenarios (`500..549`, `curriculum_ep = 225`, `horizon = 150`)

---

## 1. Summary of Observed Validation Performance (`500..549`)

| Metric | Observed Value |
|---|---:|
| **Mission Success** | `31 / 50` (`62.0%`) |
| **Failed Missions** | `19 / 50` (`38.0%`) |
| **Unique Target Coverage** | `85.3%` |
| **Obstacle Collisions / Ep** | `0.60` |
| **Drone-Drone Collisions / Ep** | `3.28` |
| **Collision-Free Episodes** | `44.0%` |
| **Mean Remaining Energy** | `0.9827` |
| **Mean Assigned Action Norm** | `0.135` |
| **Mean Unassigned Action Norm** | `0.135` |

---

## 2. Failure Mode Breakdown (`19` Failed Scenarios)

1. **Over-Conservative Movement & Local-Optimum Hovering (`19/19` failures, `9/19` near-misses `< 2.5m`):**
   - `mean_assigned_act_norm` is only `0.135` (out of `1.0`), leaving `98.3%` battery unused.
   - Example (`seed=507`): A drone approached within `0.734m` of the unfinished target (`TARGET_RADIUS` miss) and drifted back to `4.086m` (`0` drone collisions, `1` obstacle collision, `0.9886` remaining energy).
   - Example (`seed=525`): Completed `2/3` targets with `0` collisions, got within `1.541m` of the 3rd target, and ended at `2.585m`.
   - **Root Cause:** The baseline `_reward()` gives a repeated absolute proximity reward `0.3 / (1 + dist_goal)` every step. Hovering at `1.0m` yields `+0.15/step` (`+22.5` over 150 steps) with tiny energy cost—rewarding stationary loitering instead of actually entering the target radius and completing the mission.
2. **Stalled Task Assignments Without Reassignment:**
   - When an assigned alive drone stalls or drifts away (`seed=507`: `0.734m → 4.086m`; `seed=517`: `2.879m → 7.753m`), `TaskCoordinationEngine` only requeues tasks on drone death (`OFFLINE`), never on sustained lack of progress.
   - `MultiCriteriaAllocator` also uses greedy pair selection rather than exact optimal 1-to-1 matching over the $\le 6$ drones $\times \le 3$ targets.
3. **Unnecessary Unassigned-Drone Motion (`mean_unassigned_act_norm = 0.135`):**
   - Unassigned live drones (`goal_valid = 0`) still output non-zero actions and contribute to `3.28` drone-drone collisions/episode without helping complete targets.
4. **Energy & `RETURN` Threshold (`0/19` early energy returns):**
   - `failed_early_energy_return = 0`. Remaining energy is `0.9827`, proving `PLANNER_RETURN_ENERGY = 0.25` is **not** a bottleneck and should remain unchanged.

---

## 3. Three Highest-Priority Bottlenecks
1. **Reward shaping (`env/swarm_env.py`):** Replace repeated absolute proximity `0.3 / (1 + dist)` with potential-based progress shaping `F(s, s') = gamma * Phi(s') - Phi(s)` (plus a modest one-time team completion bonus and optional bounded terminal incomplete penalty).
2. **Task allocation (`ml/planner/allocation_engine.py`, `coordination_engine.py`):** Upgrade `MultiCriteriaAllocator` to exact optimal 1-to-1 matching and add cooldown-guarded progress-stagnation reassignment.
3. **Unassigned drone standby (`evaluation/policies.py`, `training/trainer.py`):** Optional damped standby for `goal_valid = 0` drones to reduce inter-drone collisions and preserve energy for reassignment.
