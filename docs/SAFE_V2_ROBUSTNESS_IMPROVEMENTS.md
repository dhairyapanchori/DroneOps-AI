# Safe-v2 Spawn Safety, Obstacle Avoidance & Multi-Seed Robustness Improvements

**Branch:** `feature/spawn-obstacle-robustness` (branched from `feature/safe-mission-completion` @ `b5fadf1906f9f938eea61fd0b74129b8555ccad4`)

---

## 1. Problems Discovered

1. **Invalid Initial Spawn Geometry (`env/swarm_env.py`):**
   - `Drone.reset()` sampled drone positions independently in `[-8, 8]^2` without checking drone-drone or drone-obstacle separation.
   - `_place_obstacles()` avoided only `||c|| < 4.0` (the origin, not actual drone positions) and fell back to unsafe random placement after 300 attempts.
   - Consequently, drones frequently spawned overlapping obstacles (`dist < 0.35 + 1.0 = 1.35`) or each other (`dist < 0.70`), causing immediate `step=1` collisions.

2. **Obstacle CPA Shaping Weaknesses (`env/swarm_env.py`, `utils/config.py`):**
   - **Center-to-center distance vs physical clearance:** `obs_cpa_warning_dist = 2.0` was compared directly to `d_cpa`, so at actual physical collision (`d_cpa = 1.35`), severity was only `(2.0 - 1.35) / 2.0 = 0.325` (`0.081` penalty).
   - **No approach-speed urgency:** High-speed head-on approaches and slow approaches received identical scaling at the same `d_cpa`.
   - **Double-counting & away-motion penalty:** `obs_prox_pen` (`OBSTACLE_PENALTY = 0.4` for `dist < 2.0`) remained active alongside `predictive_obs_risk`, penalizing drones even when moving away from obstacles and stacking two obstacle penalties.

3. **Single-Seed Limitation:**
   - Only seed `42` had completed 500 training episodes in the prior Safe-v2 branch.

---

## 2. Initial Spawn Safety Changes

- Added `SPAWN_RANGE = 8.0`, `SPAWN_SAFETY_MARGIN = 0.20`, and `SPAWN_MAX_ATTEMPTS = 500` in `utils/config.py`.
- Added `validate_spawn_geometry(drone_positions, obstacles, safety_margin)` in `env/swarm_env.py` enforcing:
  - World-bound margins: `|pos| <= WORLD_BOUND - DRONE_RADIUS` (`11.65`) for drones and `<= WORLD_BOUND - OBSTACLE_BODY_RADIUS` (`11.0`) for obstacles.
  - Drone-drone separation `>= 2 * DRONE_RADIUS + SPAWN_SAFETY_MARGIN = 0.90`.
  - Drone-obstacle separation `>= DRONE_RADIUS + OBSTACLE_BODY_RADIUS + SPAWN_SAFETY_MARGIN = 1.55`.
  - Obstacle-obstacle separation `>= 2 * OBSTACLE_BODY_RADIUS + SPAWN_SAFETY_MARGIN = 2.20` (with `_place_obstacles()` maintaining `3.5` and `||c|| >= 4.0`, returning `None` rather than falling back to unsafe placement).
- Implemented `SwarmEnv._generate_initial_scenario()` using bounded complete-scenario rejection sampling driven deterministically by `self.rng` (independent of policy), raising `RuntimeError` explicitly if `spawn_max_attempts` is exceeded.
- Tracked `last_spawn_attempts`, `last_spawn_rejections`, `total_spawn_attempts`, and `total_spawn_rejections`.

---

## 3. Obstacle Avoidance & Reward Changes

- Updated `utils/config.py`:
  - `OBS_CPA_SAFE_CLEARANCE = 0.90`
  - `OBS_CPA_WARNING_DIST = DRONE_RADIUS + OBSTACLE_BODY_RADIUS + OBS_CPA_SAFE_CLEARANCE` (`2.25`)
  - `OBS_CPA_RISK_WEIGHT = 0.45`, `OBS_CPA_RISK_MAX = 0.80`
- Updated `SwarmEnv._compute_predictive_risks()` in `env/swarm_env.py`:
  - Projects velocity onto the drone-to-obstacle unit vector (`approach_speed = dot(r_to_obs / cur_dist, d.vel)`).
  - Returns zero risk when `approach_speed <= 0.0` (moving away or parallel).
  - Computes predicted clearance `clearance_cpa = d_cpa - (DRONE_RADIUS + OBSTACLE_BODY_RADIUS)`.
  - Scales severity `sev = clip((safe_clearance - clearance_cpa) / safe_clearance, 0.0, 1.0)` by `speed_factor = clip(0.5 + 0.5 * (approach_speed / 3.0), 0.5, 1.0)`.
- Updated `SwarmEnv._reward()`:
  - Preserved `near_obstacle_steps` metric tracking.
  - Disabled `obs_prox_pen` stacking when `obs_cpa_risk_weight > 0.0` so Safe-v2 is not double-penalized or penalized while escaping obstacles; 20-D baseline/improved modes (`obs_cpa_risk_weight == 0.0`) remain unchanged.

---

## 4. Tests Added (`tests/test_spawn_and_obstacle_robustness.py`)

- `test_no_initial_overlaps_and_within_world_bounds` (50 Phase-3 scenarios `5000..5049`)
- `test_spawn_seed_reproducibility_and_variation`
- `test_spawn_placement_failure_raises_explicitly`
- `test_obstacle_cpa_direction_and_calculations`
- `test_obstacle_risk_approaching_away_parallel_and_safe_clearance`
- `test_obstacle_high_speed_and_imminent_collision_prediction`

---

## 5. Multi-Seed Training Configuration & Results

All three runs used identical configuration (`mlp_sac_collision_aware_v2`, 22-D, `progress_potential_v1`, `optimal_v1`, `--stagnation-reassign`, `--unassigned-standby`, `500` episodes, best-validation snapshot selection):

| Seed | Episodes | Best Val Success | Mean Reward | Best Reward | Mean Targets Hit | Checkpoint |
|---:|---:|---:|---:|---:|---:|---|
| 42 | 500 | 100% | 1.020 | 4.485 | 4.242 | `checkpoints/mission_safe_v3_seed42` |
| 43 | 500 | 100% | 0.569 | 4.335 | 3.938 | `checkpoints/mission_safe_v3_seed43` |
| 44 | 500 | 100% | 1.111 | 4.776 | 4.340 | `checkpoints/mission_safe_v3_seed44` |

---

## 6. Validation (`6000..6049`, n=50) & Held-Out Final (`5000..5099`, n=100) Results

### Development Validation (`6000..6049`, `n=50`) — `spawn_violations=0`, `total_rejections=107`

| Policy | Mission Success (95% CI) | Coverage | Total Col (Obs / Drone) | Collision-Free (95% CI) | Energy | Return |
|---|---|---:|---|---:|---:|---:|
| Heuristic | 100.0% `[92.9%, 100.0%]` | 100.0% | 37.74 (`16.96` / `20.78`) | 0.0% `[0.0%, 7.1%]` | 0.872 | 17.2% |
| Existing Safe-v2 (seed 42) | 80.0% `[67.0%, 88.8%]` | 92.0% | 2.12 (`0.70` / `1.42`) | 48.0% `[34.8%, 61.5%]` | 0.981 | 15.2% |
| New Safe-v2 (seed 42) | 78.0% `[64.8%, 87.2%]` | 91.3% | 1.30 (`0.96` / `0.34`) | 56.0% `[42.3%, 68.8%]` | 0.981 | 13.6% |
| New Safe-v2 (seed 43) | 72.0% `[58.3%, 82.5%]` | 89.3% | 1.46 (`0.82` / `0.64`) | 50.0% `[36.6%, 63.4%]` | 0.984 | 12.5% |
| New Safe-v2 (seed 44) | 82.0% `[69.2%, 90.2%]` | 92.0% | 1.04 (`0.60` / `0.44`) | 58.0% `[44.2%, 70.6%]` | 0.979 | 15.6% |
| **New Safe-v2 (3-seed Mean ± SD)** | **77.3 ± 5.0%** | **90.9 ± 1.4%** | **1.27 ± 0.21** (`0.79±0.18` / `0.47±0.15`) | **54.7 ± 4.2%** | **0.982** | **13.9%** |

### Held-Out Final (`5000..5099`, `n=100`) — `spawn_violations=0`, `total_rejections=194`

| Policy | Mission Success (95% CI) | Coverage | Total Col (Obs / Drone) | Collision-Free (95% CI) | Energy | Return |
|---|---|---:|---|---:|---:|---:|
| Heuristic | 100.0% `[96.3%, 100.0%]` | 100.0% | 37.21 (`15.88` / `21.33`) | 0.0% `[0.0%, 3.7%]` | 0.876 | 18.7% |
| Existing Safe-v2 (seed 42) | 80.0% `[71.1%, 86.7%]` | 91.3% | 2.10 (`1.03` / `1.07`) | 35.0% `[26.4%, 44.8%]` | 0.981 | 15.5% |
| New Safe-v2 (seed 42) | 74.0% `[64.6%, 81.6%]` | 88.0% | 1.06 (`0.88` / `0.18`) | 47.0% `[37.5%, 56.7%]` | 0.982 | 11.9% |
| New Safe-v2 (seed 43) | 71.0% `[61.5%, 79.0%]` | 88.7% | 1.75 (`0.87` / `0.88`) | 40.0% `[30.9%, 49.8%]` | 0.985 | 12.7% |
| New Safe-v2 (seed 44) | 80.0% `[71.1%, 86.7%]` | 91.3% | 1.57 (`0.84` / `0.73`) | 45.0% `[35.6%, 54.8%]` | 0.981 | 13.0% |
| **New Safe-v2 (3-seed Mean ± SD)** | **75.0 ± 4.6%** | **89.3 ± 1.8%** | **1.46 ± 0.36** (`0.86±0.02` / `0.60±0.37`) | **44.0 ± 3.6%** | **0.983** | **12.5%** |

### Paired Comparison vs Existing Safe-v2 (`5000..5099`)
- **Seed 42:** `succ_diff = -6.0 pp`, `total_col_diff = -1.04`, `obs_col_diff = -0.15`, `drone_col_diff = -0.89`, `col_free_diff = +12.0 pp`
- **Seed 43:** `succ_diff = -9.0 pp`, `total_col_diff = -0.35`, `obs_col_diff = -0.16`, `drone_col_diff = -0.19`, `col_free_diff = +5.0 pp`
- **Seed 44:** `succ_diff = 0.0 pp`, `total_col_diff = -0.53`, `obs_col_diff = -0.19`, `drone_col_diff = -0.34`, `col_free_diff = +10.0 pp`

---

## 7. Known Limitations & Remaining Trade-Offs

- **Safety vs mission completion trade-off:** Stronger obstacle avoidance lowered 3-seed mean total collisions by **30.5%** (`2.10 → 1.46`) and raised collision-free episodes by **+9.0 pp** (`35.0% → 44.0%`, with every seed beating Existing Safe-v2), at a cost of **-5.0 pp** mean mission success (`80.0% → 75.0%`, though seed 44 matched `80.0%`).
- **Seed variance:** Seed 43 reached `71.0%` success while seed 44 reached `80.0%`, reflecting expected MARL sensitivity to random initialization.
