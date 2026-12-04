# DroneOps AI — Complete Learning Guide (`mlp_sac_v1`)

This guide takes you from zero background to complete code-level understanding of the final production **DroneOps AI** system. Every fact matches the executable source code.

---

## Source-Code Navigation Map

| Component | Exact File | Responsibility |
|---|---|---|
| Central config | [utils/config.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/utils/config.py) | Dimensions (`NUM_DRONES=6`, `STATE_DIM=20`, `ACTION_DIM=2`), SAC & physics constants |
| Drone kinematics & obs | [core/drone.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/core/drone.py) | 2D point-mass substeps, boundary bounce, energy drain, 20-D `state()` |
| Swarm simulator | [env/swarm_env.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/env/swarm_env.py) | 6-drone arena, 4-phase curriculum, 14-substep collisions, rewards, metrics |
| Mission planner | [ml/planner/mission_planner.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/planner/mission_planner.py) | `SEARCH`, `RESCUE`, `RETURN`, `IDLE` state machine |
| Task allocator | [ml/planner/coordination_engine.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/planner/coordination_engine.py) | `MultiCriteriaAllocator` (distance, battery, load) & failure requeue |
| Shared Actor | [ml/marl/actor.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/marl/actor.py) | `SACActorNet` (`20 → 256 → 256 → 128 → 2`, tanh Gaussian) |
| Twin Critics | [ml/marl/critic.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/marl/critic.py) | `SACCriticNet` (`Q1`, `Q2`: `22 → 256 → 256 → 1`) |
| Replay Buffer | [utils/replay_buffer.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/utils/replay_buffer.py) | `ReplayBuffer(200000)` storing 6-drone steps, flattening on `sample(256)` |
| Checkpoints | [utils/checkpoints.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/utils/checkpoints.py) | Atomic `.pth`/`.json` saves, metadata validation (`version=4`), `latest/` resume |
| SAC Trainer | [training/trainer.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/training/trainer.py) | Curriculum training loop, SAC updates, `VAL_SEEDS=[500..504]` snapshot selection |
| Evaluation | [evaluation/policies.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/evaluation/policies.py), [evaluation/benchmark.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/evaluation/benchmark.py) | Fair `Random`, `Heuristic`, `SAC` evaluation + Wilson 95% CIs |
| Dashboards | [visualization/swarm_dashboard.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/visualization/swarm_dashboard.py), [visualization/training_dashboard.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/visualization/training_dashboard.py) | Mission Control replay & live Training Dashboard |

---

## 1–5: Problem, MARL, Simulator, Drone State & 20-D Observation
1. **Why we built DroneOps-AI:** To teach a team of autonomous drones to visit targets, avoid obstacles and each other, handle teammate failures, and return home safely using Soft Actor-Critic (SAC) paired with a deterministic mission planner.
2. **What multi-agent reinforcement learning (MARL) means:** Multiple agents (6 drones) act simultaneously in a shared environment. Here, all 6 drones share **one** `SACActorNet` ("parameter sharing") so experience from all 6 drones trains a single generalizable policy.
3. **How the six-drone simulator works:** `SwarmEnv` (`env/swarm_env.py`) creates a `[-12, 12]²` 2D arena (`WORLD_BOUND = 12.0`), spawns 6 drones in `[-8, 8]²`, places up to 3 targets and 0–5 obstacles depending on curriculum phase, and steps for up to `MAX_STEPS = 150` timesteps.
4. **Drone state, energy, position, and velocity (`core/drone.py`):** Each `Drone` has 2D position `pos`, 2D velocity `vel` clipped to `[-3.0, 3.0]`, battery `energy ∈ [0, 1]` (starts at `1.0`, drains proportional to `||action|| * 0.001`), and `alive` flag. At `energy <= 0`, `alive` becomes `False` permanently.
5. **What each of the 20 observation values represents (`Drone.state()`):**
   - `0..1`: normalized `pos_x / 12.0`, `pos_y / 12.0`
   - `2..3`: normalized `vel_x / 3.0`, `vel_y / 3.0`
   - `4`: `energy` (`0.0` to `1.0`)
   - `5`: `alive` (`1.0` alive, `0.0` dead)
   - `6..10`: 5 sorted distances to alive teammates divided by `DIST_SCALE = 24.0` (padded with `1.0`)
   - `11..12`: unit direction vector `(dx, dy)` toward nearest alive teammate
   - `13`: distance to nearest obstacle `/ 24.0` (`1.0` if none)
   - `14`: distance to assigned target (or `HOME_POS = [0, 0]` in `RETURN`) `/ 24.0`
   - `15..16`: unit direction `(dx, dy)` toward assigned goal
   - `17..18`: unit direction `(dx, dy)` toward nearest obstacle
   - `19`: `assignment_valid` (`1.0` if assigned, `0.0` otherwise). Dead drones observe 20 zeros.

---

## 6–11: Mission Planning, Actions, 14-Substep Physics & Rewards
6. **How `MissionPlanner` and `TaskCoordinationEngine` work:** `MissionPlanner` tracks the mission phase while `MultiCriteriaAllocator` assigns unfinished targets to alive drones using distance, battery, and load weights (`TASK_ALLOC_W_DIST=1.0`, `W_BATT=0.5`, `W_LOAD=0.3`).
7. **How `SEARCH`, `RESCUE`, `RETURN`, and `IDLE` work:**
   - `SEARCH`: initial exploration/assignment.
   - `RESCUE`: active target pursuit (including dynamically reassigning tasks if a drone fails).
   - `RETURN`: triggered when all targets are reached or mean alive energy drops below `0.25`; allocations freeze and every alive drone's goal switches to `HOME_POS = [0, 0]`.
   - `IDLE`: mission complete/settled.
8. **How a drone decides which target to pursue:** The planner assigns `assigned_target` into observation indices `14..16` and `19`, so the RL policy always knows *which* goal to fly toward without needing to solve combinatorial assignment itself.
9. **What continuous acceleration actions mean:** `SACActorNet` outputs `(ax, ay) ∈ [-1, 1]²`, integrated as `vel = clip(vel + ctrl * 0.2 * dt_frac, -3.0, 3.0)`.
10. **How collision detection and 14 physics substeps work (`PHYSICS_SUBSTEPS = 14`):** Moving at max speed `3.0` in 1 step (`3.0` units) could jump right through a `DRONE_RADIUS = 0.35` drone ("tunnelling"). Splitting each step into `14` substeps (`dt_frac = 1/14`) caps relative displacement per substep at `~0.606 < 0.70 = 2 * DRONE_RADIUS`. Collisions push overlapping bodies apart, reflect normal velocity (`COLLISION_RESTITUTION = 0.5`), and deduplicate sustained contacts per step.
11. **How reward is calculated:** `+2.0` once per target (fairly attributed to closest drone), `+0.3 / (1 + dist_goal)` progress shaping, `+0.3 / (1 + dist_home)` + `+1.0` arrival bonus in `RETURN`, minus obstacle proximity penalty, discrete collision penalties (`1.5` obstacle, `1.0` drone), and `0.05 * step_energy_used`, clipped to `[-3.0, 8.0]`.

---

## 12–20: Soft Actor-Critic (SAC) & 4-Phase Curriculum
12. **What RL means here:** Drones learn by trial and error from scalar rewards stored in replay memory rather than hardcoded potential-field rules.
13. **What Soft Actor-Critic (SAC) is:** An off-policy actor-critic algorithm that maximizes both expected return **and** policy entropy (controlled randomness) for stable continuous control.
14. **What the Actor does (`SACActorNet`):** Maps `20 → 256 → 256 → 128 → (mean, log_std)`, clamps `log_std ∈ [-5, 2]`, samples via reparameterization (`mean + std * eps`), and applies `tanh` with Jacobian log-prob correction.
15. **Why we have Twin Critics (`Q1`, `Q2`):** Each maps `(20 + 2) = 22 → 256 → 256 → 1`. Using `min(Q1_target, Q2_target)` prevents optimistic overestimation bias.
16. **What the replay buffer stores (`ReplayBuffer(200000)`):** Tuples `(s, a, r / 5.0, ns, terminated)` for all 6 drones; `sample(256)` returns `(1536, ...)` per-drone training samples.
17. **How Bellman updates work:** `q_target = r + 0.99 * (1 - d) * (min(Q1_tgt, Q2_tgt) - alpha * log_pi)`. Both Critics minimize MSE against `q_target`.
18. **What entropy `alpha` means:** Balances exploration vs. exploitation; `log_alpha` is tuned automatically toward `TARGET_ENTROPY = -2.0` (`alpha_min = 0.05`).
19. **Why target networks are used:** `critic_target` is a slow Polyak-averaged copy (`tau = 0.005`) of `critic`, keeping Bellman targets stationary.
20. **How the 4 curriculum phases progress:** Phase 0 (`ep 0–74`, 0 obstacles, 0 failures) → Phase 1 (`ep 75–149`, 2 obstacles) → Phase 2 (`ep 150–224`, 4 obstacles) → Phase 3 (`ep 225+`, 5 obstacles, 3 targets).

---

## 21–26: Checkpoints, Evaluation, Results & Architecture Simplification
21. **How checkpoints and resume work:** `utils/checkpoints.py` uses atomic `.tmp` + `os.replace()` writes, validates `version=4` `metadata.json` (`model_arch="mlp_sac_v1"`, `state_dim=20`, `physics_version="collision_v2_substeps"`), and saves `latest/training_state.pt` + `replay_buffer.pt` for exact resume.
22. **How benchmarking and held-out scenarios work:** Training uses seed `42`, validation snapshot selection uses `VAL_SEEDS = [500..504]`, and final evaluation uses held-out scenarios `2000..2099` (never touched during training).
23. **What the actual 100-scenario held-out results show:** `Heuristic` achieves `97.0%` success (`99.0%` coverage) with `30.08` collisions/ep (`0%` collision-free). `MLP-SAC` achieves `56.0%` success (`80.3%` coverage) with **`4.63` collisions/ep** (`34.0%` collision-free) and `0.954` remaining energy.
24. **Why we experimented with GNN, Transformer, and MetaAdapter:** To test whether explicit k-NN neighbor message passing, global self-attention, and FiLM context modulation improved coordination over the 20-D MLP.
25. **Why we retained `mlp_sac_v1` in production:** On CPU-only hardware (`i5-11320H`), `Fusion-SAC` took `94.6 ms/update` (~`40.6 min` per 500-ep seed, `~6.5 hrs` for 15 multi-seed runs) vs `37.7 ms/update` for `MLP-SAC`, and 50-episode screening (Phase 0 only) did not provide statistically conclusive evidence to justify shipping 4 extra neural modules.
26. **Limitations & future work:** 2D kinematics without drag/wind; fixed `NUM_DRONES = 6`; single 500-ep training seed (`42`); GPU training for multi-seed GNN/Fusion ablations.

---

## Complete Trace of One Drone (Step by Step)
1. **Observe:** Drone 0 is at `(6.0, 0.0)`, `vel=(1.0, 0.0)`, `energy=0.90`, `alive=1.0`, assigned target at `(12.0, 0.0)` → `pos_norm=(0.5, 0.0)`, `vel_norm=(0.33, 0.0)`, `goal_dist=6/24=0.25`, `goal_dir=(1.0, 0.0)`, `goal_valid=1.0` → `20`-D vector.
2. **Act:** `SACActorNet` outputs `(mean, log_std)` → squashes via `tanh` → e.g. `action = (0.80, -0.10)`.
3. **Simulate:** Across `14` substeps, `Drone 0` accelerates toward `+X`, drains `~0.0008` energy, avoids collisions, and reaches the target (`dist < 1.0`).
4. **Reward & Store:** Receives `+2.0` target bonus + progress shaping minus small energy cost; `(s, a, r / 5.0, ns, 0.0)` is pushed to `ReplayBuffer`.

---

## Glossary & Common Misconceptions
- **FiLM / MetaAdapter:** Feature-wise Linear Modulation (`scale * x + shift`), NOT MAML few-shot learning.
- **Tunnelling:** Fast objects skipping across thin obstacles in a single large timestep; prevented by `14` substeps.
- **Misconception ("High reward = solved mission"):** False — surviving safely with shaping reward can still leave a target unvisited, so we always track `mission_success` and `total_collisions` separately.
- **Misconception ("SAC beats Heuristic everywhere"):** False — `Heuristic` gets higher coverage (`99%` vs `80.3%`) while `MLP-SAC` is much safer (`4.63` vs `30.08` collisions/ep).
