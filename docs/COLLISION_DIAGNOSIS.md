# DroneOps AI — Collision Root-Cause Diagnosis (`VAL_SEEDS = 500..549`)

**Diagnostic Script:** [diagnose_collisions.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/scripts/diagnose_collisions.py)  
**Evaluated Checkpoint:** `checkpoints/mission_improved_seed42` (`87%` held-out success, `5.80` collisions/ep on `3000..3099`)  
**Scenarios:** `50` Phase 3 validation scenarios (`500..549`, `curriculum_ep = 225`, `horizon = 150`)

---

## 1. Collision Breakdown (`500..549`)

| Category | Total Events (`n=50`) | Mean / Episode | Key Finding |
|---|---:|---:|---|
| **Drone-to-Drone Collisions** | `250` | `5.00` | `235 / 250` (**94.0%**) had predicted `d_cpa < 0.70` (`2 * DRONE_RADIUS`) prior to impact |
| **Drone-to-Obstacle Collisions** | `55` | `1.10` | `53 / 55` (**96.4%**) had predicted `d_cpa < 1.35` prior to impact |

---

## 2. Root Causes Identified
1. **Missing Relative Neighbor Velocity in 20-D Observations:** Drones only observe `nearest_neighbor_dir` and sorted distances, not `nearest_neighbor_vel - own_vel`. A drone cannot distinguish a teammate flying *away* from one converging head-on.
2. **Post-Impact-Only Drone Collision Penalties:** Penalizing only after `dist < 0.70` is too late for a 2D point-mass with bounded acceleration (`±0.2/step`) to brake in time (`seed=500, step=23`: `pre_dist=0.93`, `t_cpa=1.57`, `d_cpa=0.387`, `rel_speed=0.539`).
3. **Unassigned / `RETURN` Traffic Convergence:** `250 / 250` drone-drone collisions involved at least one drone without an active target assignment (including `RETURN` convergence toward `HOME_POS = [0, 0]`).
4. **Late Obstacle Braking:** Mid-episode obstacle impacts occur with small closing speeds (`0.05–0.35`) when approaching targets near obstacles, while a few `step=1` contacts are reset-spawn overlaps (`pre_dist < 1.35, speed = 0.0`).
