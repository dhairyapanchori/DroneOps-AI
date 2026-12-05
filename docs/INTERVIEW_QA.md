# DroneOps AI — Final Interview Handbook (`mlp_sac_v1`)

Every number and behavior in this handbook matches the executable codebase and verified benchmark reports.

---

## 60-Second Project Introduction
"I built **DroneOps AI**, a PyTorch multi-agent reinforcement learning platform where six autonomous 2D drones coordinate to reach mission targets, avoid obstacles and each other, handle teammate failures, and return home on limited battery. Rather than forcing one neural network to do everything, I separated high-level task assignment in a deterministic `MissionPlanner` from low-level continuous motion control in a shared-policy Soft Actor-Critic (SAC) network (`20 → 256 → 256 → 128 → 2`). I also built 14-substep collision physics to prevent high-speed tunnelling, a 4-phase difficulty curriculum, atomic resumable checkpoints, and a fair benchmarking suite with Wilson 95% confidence intervals. On 100 held-out scenarios (`2000..2099`), a potential-field heuristic gets higher raw coverage (`97%` vs `56%` success) but averages `30.08` collisions per episode, whereas my trained MLP-SAC policy reduces collisions by more than 6× (`4.63` per episode, `34%` collision-free) while conserving `95.4%` battery."

## Two-Minute Project Explanation
"In DroneOps AI, six 2D point-mass drones operate in a `[-12, 12]²` arena with up to 5 obstacles and 3 targets over 150-step episodes. Each step runs 14 physics substeps so drones cannot tunnel through obstacles or teammates. At the start of each step, `MissionPlanner` and `MultiCriteriaAllocator` track mission phases (`SEARCH`, `RESCUE`, `RETURN`, `IDLE`), assign each alive drone an unfinished target based on distance, battery, and load, and dynamically requeue tasks if a drone fails. Each drone then builds a 20-dimensional goal-conditioned observation vector—its own kinematics, energy, alive flag, 5 sorted neighbor distances, nearest neighbor direction, nearest obstacle distance/direction, and assigned goal distance/direction/validity. All 6 drones share one `SACActorNet` (`20 → 256 → 256 → 128 → 2`) that outputs bounded 2D acceleration `(ax, ay) ∈ [-1, 1]²`. Transitions are stored in a 200k `ReplayBuffer` and trained off-policy using twin `SACCriticNet`s (`22 → 256 → 256 → 1`), Polyak target networks (`tau = 0.005`), and automatic entropy tuning (`alpha_min = 0.05`). I also implemented and screened experimental GNN, Transformer, and FiLM MetaAdapter encoders, but because CPU-only profiling showed `~6.5 hours` for a 3-seed 500-episode ablation matrix and 50-episode screening was inconclusive, I made an evidence-based decision to keep `mlp_sac_v1` as the clean, reproducible production system."

## Complete Whiteboard Architecture Explanation
`SwarmEnv (6 drones)` → `MissionPlanner + TaskCoordinationEngine (assigns target or HOME)` → `20-D Goal-Conditioned Observation` → `Shared SACActorNet (20 → 256 → 256 → 128 → 2)` → `2D Acceleration (ax, ay) ∈ [-1, 1]²` → `14-Substep Collision Physics & Reward` → `ReplayBuffer (200k)` → `Twin SACCriticNet (22 → 256 → 256 → 1) + Target Critics + Auto-Alpha SAC Updates`.

---

## Section 1 — 25 Foundational Questions
*(Format: **Spoken** | **Deep** | **File** | **Follow-up** | **Caveat**)*

1. **What problem does DroneOps-AI solve?**
   - *Spoken:* Coordinating 6 energy-constrained drones to complete distributed targets while avoiding obstacles and collisions.
   - *Deep:* Combines hierarchical task allocation with continuous-action MARL under partial failure and curriculum difficulty.
   - *File:* `env/swarm_env.py`, `ml/planner/mission_planner.py`. *Follow-up:* Why 6 drones? Matches `NUM_DRONES = 6` in `utils/config.py`. *Caveat:* 2D point-mass kinematics.
2. **Why did you choose SAC?**
   - *Spoken:* SAC is sample-efficient (off-policy replay) and handles continuous 2D acceleration naturally with entropy regularization.
   - *Deep:* Maximizes expected return plus policy entropy, avoiding brittle step-size tuning in continuous control.
   - *File:* `training/trainer.py`. *Follow-up:* Why off-policy? Reuses 200k transitions on CPU. *Caveat:* Requires `WARMUP_STEPS = 1000`.
3. **Why not PPO or DQN?**
   - *Spoken:* DQN requires discrete actions, and on-policy PPO discards experience every rollout, making it slower on CPU.
   - *Deep:* Discretizing `(ax, ay)` loses smooth braking/steering; SAC reuses replay batches (`BATCH = 256`).
   - *File:* `ml/marl/actor.py`. *Follow-up:* When would PPO win? With massive parallel GPU vectorization. *Caveat:* SAC can still overfit early replay if `WARMUP_STEPS` is too small.
4. **Why do six drones share one Actor?**
   - *Spoken:* Drones are homogeneous, so parameter sharing gives 6× experience per step and generalizes across drone slots.
   - *Deep:* `ReplayBuffer.sample(256)` flattens `(256, 6, 20)` into `(1536, 20)` single-drone samples.
   - *File:* `utils/replay_buffer.py`. *Follow-up:* How do drones differentiate? Via their unique 20-D ego & assigned-goal observations. *Caveat:* Assumes identical kinematics.
5. **How is the 20-dimensional observation formed?**
   - *Spoken:* Own pos/vel/energy/alive (6), 5 sorted teammate distances + nearest teammate dir (7), nearest obstacle dist/dir (3), assigned goal dist/dir/valid (4).
   - *Deep:* Normalized by `POS_SCALE=12`, `VEL_SCALE=3`, `DIST_SCALE=24`; dead drones observe 20 zeros.
   - *File:* `core/drone.py`. *Follow-up:* Why pad missing neighbors with `1.0`? Represents max range. *Caveat:* Only nearest obstacle direction is included.
6. **How does the mission planner assign targets?**
   - *Spoken:* `MultiCriteriaAllocator` scores `(drone, target)` pairs by distance, battery, and load, assigning 1 drone per target.
   - *Deep:* Avoids crowding the same target and passes the assigned coordinates into `Drone.state()`.
   - *File:* `ml/planner/coordination_engine.py`. *Follow-up:* What weights? `W_DIST=1.0`, `W_BATT=0.5`, `W_LOAD=0.3`. *Caveat:* Heuristic assignment, not learned.
7. **How do drones handle teammate failure?**
   - *Spoken:* When a drone dies (`alive=False`), the planner immediately requeues its target to an active teammate.
   - *Deep:* `SwarmEnv` updates `failed_ids`; `MissionPlanner` detects dead assignees and triggers reallocation in `RESCUE`.
   - *File:* `ml/planner/mission_planner.py`. *Follow-up:* What if all die? `mission_aborted = True`, `done = True`. *Caveat:* Max `1` pre-episode random failure (`MAX_FAILURES=1`).
8. **How does SAC output acceleration?**
   - *Spoken:* `SACActorNet` outputs Gaussian `mean` and clamped `log_std`, samples via reparameterization, and squashes with `tanh`.
   - *Deep:* Keeps `(ax, ay) ∈ [-1, 1]²` while maintaining differentiability through `mean + std * eps`.
   - *File:* `ml/marl/actor.py`. *Follow-up:* What happens during evaluation? Uses deterministic `tanh(mean)`. *Caveat:* Near `±1`, `tanh` saturates.
9. **How are collisions detected?**
   - *Spoken:* Circle-circle geometric overlap checks between `DRONE_RADIUS=0.35` and `OBSTACLE_BODY_RADIUS=1.0` or another drone (`0.70` sum).
   - *Deep:* Separates soft proximity penalty (`OBSTACLE_RADIUS=2.0`) from hard geometric contact (`< 1.35` or `< 0.70`).
   - *File:* `env/swarm_env.py`. *Follow-up:* What about walls? `Drone.clamp_to_bounds()` enforces `WORLD_BOUND - DRONE_RADIUS`. *Caveat:* Circular bodies only.
10. **Why use 14 substeps?**
    - *Spoken:* To prevent fast drones from jumping straight through obstacles or teammates in one timestep.
    - *Deep:* Max relative displacement per substep is `~0.606 < 2 * DRONE_RADIUS = 0.70`.
    - *File:* `utils/config.py`, `env/swarm_env.py`. *Follow-up:* Does it slow `env.step()`? Only `~2 ms/step`. *Caveat:* Fixed `14` assuming `VEL_SCALE=3.0`.
11. **How does the replay buffer work?**
    - *Spoken:* A 200k-capacity FIFO `deque` storing `(s, a, r/5, ns, terminated)` for all 6 drones.
    - *Deep:* `sample(256)` draws 256 swarm steps and reshapes to `(1536, ...)` for IID updates.
    - *File:* `utils/replay_buffer.py`. *Follow-up:* Why `deque(maxlen=200000)`? Bounds memory cleanly. *Caveat:* Uniform sampling (no PER).
12. **Why do we use Twin Critics?**
    - *Spoken:* Taking `min(Q1_target, Q2_target)` prevents optimistic overestimation bias in Q-learning.
    - *Deep:* Two independently initialized `22 → 256 → 256 → 1` MLPs rarely overestimate the same `(s, a)`.
    - *File:* `ml/marl/critic.py`. *Follow-up:* Why `q1_only` in Actor loss? Halves compute for policy update. *Caveat:* Slight underestimation bias is possible.
13. **What is the Bellman target?**
    - *Spoken:* `r + 0.99 * (1 - d) * (min(Q1_tgt, Q2_tgt) - alpha * log_pi)`.
    - *Deep:* Combines immediate scaled reward with discounted soft future value, masked by termination `d`.
    - *File:* `training/trainer.py`. *Follow-up:* Why `(1 - d)`? Terminated drones have 0 future return. *Caveat:* Uses `terminated`, not `truncated`.
14. **What does `alpha` control?**
    - *Spoken:* Exploration randomness vs. reward greediness, tuned automatically toward `TARGET_ENTROPY = -2.0`.
    - *Deep:* `log_alpha` is updated by `alpha_opt` (`lr=1e-4`) and clamped at `alpha_min = 0.05`.
    - *File:* `training/trainer.py`. *Follow-up:* Why `alpha_min=0.05`? Prevents premature deterministic collapse. *Caveat:* Fixed floor.
15. **How do you resume interrupted training?**
    - *Spoken:* Pass `--resume checkpoints/.../latest` to `main.py` (or re-run `scripts/train_final.ps1`).
    - *Deep:* Restores `actor`, `critic`, `critic_target`, all 3 optimizers, `log_alpha`, metrics, 4 RNG states, and `replay_buffer.pt`.
    - *File:* `utils/checkpoints.py`, `training/trainer.py`. *Follow-up:* What about crash mid-save? Atomic `.tmp` + `os.replace()`. *Caveat:* `replay_buffer.pt` is large on disk.
16. **Why does the heuristic achieve higher mission success (`97%` vs `56%`)?**
    - *Spoken:* It deterministically rushes straight toward assigned targets, whereas SAC balances targets against collision and energy penalties.
    - *Deep:* Heuristic pays `30.08` collisions/ep (`0%` collision-free) to hit `99%` targets; SAC cuts collisions to `4.63` (`34%` collision-free).
    - *File:* `evaluation/policies.py`. *Follow-up:* Can SAC match 97%? Longer training or tuned reward weights could trade safety for speed. *Caveat:* Single-seed SAC (`42`).
17. **Why does SAC achieve fewer collisions (`4.63` vs `30.08`)?**
    - *Spoken:* Obstacle proximity and collision penalties teach SAC to brake and steer around hazards.
    - *Deep:* `COLLISION_PENALTY=1.5` and `DRONE_COLLISION_PENALTY=1.0` directly penalize risky trajectories in `SwarmEnv._reward()`.
    - *File:* `env/swarm_env.py`. *Follow-up:* Why `0.954` energy? Smooth control wastes less battery. *Caveat:* Still not 100% collision-free (`34%`).
18. **Why did you not retain the GNN/Transformer/MetaAdapter architecture in production?**
    - *Spoken:* On CPU, `Fusion-SAC` was ~2.5× slower (`94.6 ms` vs `37.7 ms/update`), requiring ~6.5 hours for 3-seed training, and 50-episode screening didn't justify the extra complexity.
    - *Deep:* We preserved all experimental findings in `docs/ARCHITECTURE_DECISION.md` and Git history while shipping the verified `mlp_sac_v1` system.
    - *File:* `docs/ARCHITECTURE_DECISION.md`. *Follow-up:* Would GPU change this? Yes, batched `256×6` updates would be fast on GPU. *Caveat:* 50-ep screening only saw Phase 0.
19. **What would you improve with more compute?**
    - *Spoken:* Run the 3-seed (`42, 43, 44`) 500-episode ablation matrix on GPU for `GNN-SAC`, `MetaAdapter-SAC`, and `Fusion-SAC`.
    - *Deep:* Gives statistical power across 100 held-out scenarios to test whether relational encoders beat `mlp_sac_v1`.
    - *File:* `docs/ARCHITECTURE_DECISION.md`. *Follow-up:* Which looked most promising? `GNN-SAC` had `90%` screening success. *Caveat:* Higher screening collisions (`13.4`).
20. **What are the biggest limitations of the simulator?**
    - *Spoken:* 2D point-mass physics without drag/wind, fixed 6-drone count, and single-seed baseline training.
    - *Deep:* Reactive collision bounce isn't a hard safety shield, and `NUM_DRONES=6` is baked into observation padding.
    - *File:* `core/drone.py`, `utils/config.py`. *Follow-up:* How to add wind? Perturb `vel` in `step_substep`. *Caveat:* Changes physics version.
21. **How would you scale this to more drones (e.g., 20 drones)?**
    - *Spoken:* Replace fixed 5-neighbor distance slots with a permutation-invariant neighbor encoder (like k-NN GNN) and scale `MultiCriteriaAllocator`.
    - *Deep:* `20`-D observation hardcodes `neighbor_dists(5)`; a k-NN encoder handles arbitrary `N` with `O(N log N)` or `O(N²)` k-NN.
    - *File:* `core/drone.py`. *Follow-up:* Does shared Actor still work? Yes, parameter sharing scales naturally. *Caveat:* Allocator complexity grows.
22. **What are the 4 curriculum phases?**
    - *Spoken:* Phase 0 (`ep 0–74`: 0 obstacles), Phase 1 (`75–149`: 2 obstacles), Phase 2 (`150–224`: 4 obstacles), Phase 3 (`225+`: 5 obstacles, 3 targets).
    - *Deep:* Gradually introduces obstacle avoidance and teammate failures (`fp` ramps up).
    - *File:* `env/swarm_env.py`. *Follow-up:* What phase is evaluation? Phase 3 (`curriculum_ep=225`). *Caveat:* 50-ep runs only see Phase 0.
23. **What is the difference between `SEARCH`, `RESCUE`, `RETURN`, and `IDLE`?**
    - *Spoken:* `SEARCH` initializes, `RESCUE` pursues targets, `RETURN` flies home (`[0,0]`) on completion or low energy, `IDLE` means done.
    - *Deep:* `RETURN` freezes task allocation and overrides `assigned_target` to `HOME_POS`.
    - *File:* `ml/planner/mission_planner.py`. *Follow-up:* Low energy threshold? `PLANNER_RETURN_ENERGY = 0.25`. *Caveat:* `mission_aborted` if forced return before all targets.
24. **Why separate `VAL_SEEDS = [500..504]` from test seeds `2000..2099`?**
    - *Spoken:* To prevent overfitting checkpoint selection to the final held-out benchmark scenarios.
    - *Deep:* Validation selects `best_snapshot` every 25 episodes; held-out `2000..2099` runs only once at evaluation.
    - *File:* `utils/config.py`, `training/trainer.py`. *Follow-up:* What if test seeds were used for validation? Data leakage! *Caveat:* 5 val seeds is small.
25. **What does `evaluate.py` do if a checkpoint is missing?**
    - *Spoken:* It prints a clear warning, marks SAC as `Skipped`, and continues benchmarking `Random` and `Heuristic`.
    - *Deep:* Never silently falls back to untrained weights or another model.
    - *File:* `evaluate.py`. *Follow-up:* What if `metadata.json` mismatches? Raises `ValueError`. *Caveat:* Legacy physics needs `--allow-legacy-physics`.

---

## Section 2 — 25 Deeper Technical Questions
26. **Explain the tanh log-det-Jacobian term in `SACActorNet.sample`.** *Spoken:* `tanh` compresses Gaussian tails, so we subtract `sum(log(1 - action^2 + 1e-6))` for exact entropy. *Deep:* Change-of-variables `p(a) = p(u) |det da/du|^{-1}`. *File:* `ml/marl/actor.py`. *Follow-up:* Why `+ 1e-6`? Avoids `log(0)`. *Caveat:* Numerical precision near `±1`.
27. **Why clamp `log_std` to `[-5, 2]`?** *Spoken:* Prevents std from collapsing to 0 or exploding. *Deep:* `exp(-5)≈0.0067`, `exp(2)≈7.39`. *File:* `ml/marl/actor.py`.
28. **How does `Drone.step_substep` update velocity and energy?** *Spoken:* `vel = clip(vel + ctrl * 0.2 * dt_frac, -3, 3)` and `energy -= ||ctrl|| * 0.001 * dt_frac`. *File:* `core/drone.py`.
29. **How is contact deduplication implemented in `SwarmEnv`?** *Spoken:* Active contacts are tracked in `_active_obs_contacts` / `_active_drone_contacts` sets so sustained overlap only penalizes once per new contact. *File:* `env/swarm_env.py`.
30. **What happens if two drones hit the same target in the same step?** *Spoken:* Fair closest-drone attribution awards the `+2.0` bonus only to the closest reaching drone. *File:* `env/swarm_env.py`.
31. **How does `Trainer` select the best validation snapshot?** *Spoken:* Lexicographic tuple `(val_success, val_coverage, -val_collisions, val_reward, val_energy)`. *File:* `training/trainer.py`.
32. **Why restore `actor.train(was_training)` after `_validate()`?** *Spoken:* Ensures validation `.eval()` never leaks into training mode. *File:* `training/trainer.py`.
33. **How does `save_checkpoints` prevent half-written files?** *Spoken:* `_atomic_torch_save` / `_atomic_json_dump` write to `.tmp.<pid>` and `os.replace()`. *File:* `utils/checkpoints.py`.
34. **What does `metadata.json` (`version=4`) validate?** *Spoken:* `model_arch`, `num_drones`, `state_dim`, `action_dim`, `obs_schema_version`, `mission_planning_mode`, `physics_version`. *File:* `utils/checkpoints.py`.
35. **Why scale rewards by `1 / REWARD_SCALE` (`1 / 5.0`) in replay?** *Spoken:* Keeps Q-targets numerically well-conditioned for ReLU MLPs. *File:* `training/trainer.py`.
36. **Why clip gradient norms at `1.0`?** *Spoken:* Prevents occasional TD-error spikes from destabilizing Actor or Critic weights. *File:* `training/trainer.py`.
37. **Why `UPDATE_EVERY = 4` and `UPDATES_PER_STEP = 2`?** *Spoken:* Gives a 0.5 update-to-env-step ratio for CPU efficiency. *File:* `training/trainer.py`.
38. **Why `weights_only=True` when loading inference `.pth` files?** *Spoken:* Safer deserialization of state dicts. *File:* `utils/checkpoints.py`.
39. **Why `weights_only=False` for `training_state.pt`?** *Spoken:* Stores Python/NumPy RNG tuples and `Metrics` objects needed for exact resume. *File:* `utils/checkpoints.py`.
40. **How does `Wilson 95% CI` work for `mission_success`?** *Spoken:* Asymmetric binomial interval that never overshoots `[0%, 100%]`. *File:* `evaluation/benchmark.py`.
41. **Why is `HeuristicPolicy` deterministic yet `RandomPolicy` seeded?** *Spoken:* `RandomPolicy(seed)` resets its own `np.random.default_rng` per scenario so it doesn't touch global RNG. *File:* `evaluation/policies.py`.
42. **What is `collision_v2_substeps` vs legacy physics?** *Spoken:* Added `14`-substep resolution, `DRONE_RADIUS=0.35`, and contact deduplication; legacy checkpoints are rejected unless `--allow-legacy-physics`. *File:* `utils/checkpoints.py`.
43. **How does `Drone.clamp_to_bounds()` handle wall hits?** *Spoken:* Clamps to `±(12.0 - 0.35)` and reflects normal velocity by `COLLISION_RESTITUTION = 0.5`. *File:* `core/drone.py`.
44. **What does `goal_valid = 0.0` signal?** *Spoken:* Alive drone has no assigned target (e.g., idle/excess drone), so `goal_dist=1.0` and `goal_dir=[0, 0]`. *File:* `core/drone.py`.
45. **How does `MultiCriteriaAllocator` handle fewer drones than targets?** *Spoken:* Assigns 1 target per alive drone and leaves remaining targets queued until a drone finishes. *File:* `ml/planner/coordination_engine.py`.
46. **Why does `SACActorNet` initialize heads near zero (`±3e-3`)?** *Spoken:* Starts with a near-zero-mean broad Gaussian for uniform early exploration. *File:* `ml/marl/actor.py`.
47. **Why freeze `critic_target` with `requires_grad = False`?** *Spoken:* Target networks only update via Polyak averaging (`tau = 0.005`), never backprop. *File:* `training/trainer.py`.
48. **What does `Trainer.best_snapshot` restore at the end of `train()`?** *Spoken:* Restores the highest-validation `actor` and `critic` weights before saving final checkpoints. *File:* `training/trainer.py`.
49. **Why `matplotlib.use("Agg")` in `trainer.py` and `benchmark.py`?** *Spoken:* Enables headless PNG plot generation in CI and `--no-dashboard` runs without a display server. *File:* `training/trainer.py`.
50. **What does `.github/workflows/ci.yml` verify?** *Spoken:* Python `3.11` & `3.13` `compileall`, `ruff check`, and `pytest -v` with `QT_QPA_PLATFORM=offscreen`. *File:* `.github/workflows/ci.yml`.

---

## Section 3 — 15 Debugging & Scenario Questions
51. **Training reward rises, why did `mission_success` drop?** Shaping rewards (`+0.3/(1+dist)` + low collisions) can reward safe hovering without finishing all targets. *File:* `env/swarm_env.py`.
52. **`ValueError: Incompatible checkpoint`** — `metadata.json` mismatched `state_dim`, `model_arch`, or `physics_version`. *File:* `utils/checkpoints.py`.
53. **`ValueError: Corrupt or unreadable metadata`** — Truncated `metadata.json`. *File:* `utils/checkpoints.py`.
54. **`FileNotFoundError` in `SACPolicy`** — Checkpoint directory missing; run `.\scripts\train_final.ps1`. *File:* `utils/checkpoints.py`.
55. **Drone freezes mid-episode** — Check if `energy <= 0` (`alive=False`) or `goal_valid=0.0`. *File:* `core/drone.py`.
56. **Drones pass through obstacles** — Would happen if `PHYSICS_SUBSTEPS` were reduced below `14`. *File:* `utils/config.py`.
57. **Training crashes at step 1000** — Check `WARMUP_STEPS >= BATCH` (`1000 >= 256`). *File:* `utils/config.py`.
58. **`NaN` in Actor `log_prob`** — Check `+ 1e-6` in `log(1 - action^2 + 1e-6)` and `LOG_STD_MIN=-5`. *File:* `ml/marl/actor.py`.
59. **Qt fails in headless CI** — Ensure `QT_QPA_PLATFORM=offscreen` and `libegl1`/`libgl1` are installed. *File:* `.github/workflows/ci.yml`.
60. **Evaluation scores don't match `README.md`** — Check `--episodes 100 --seed-start 2000` vs `--episodes 30` (`scripts/evaluate_final.ps1`). *File:* `evaluate.py`.
61. **Resume starts from wrong episode** — Check `latest/training_state.pt` `next_ep` and `max_episodes`. *File:* `training/trainer.py`.
62. **Old `gnn_trained.pth` confusion** — Retired in Prompt 7; only `checkpoints/final_simple_seed42/` is used. *File:* `.gitignore`.
63. **Data leakage in `run_experiments.py` (`2000..2099` as `val_seeds`)** — Caught and retired in Prompt 7; `VAL_SEEDS=[500..504]`. *File:* `docs/ARCHITECTURE_DECISION.md`.
64. **Dashboard shows stale GNN title** — Fixed in `visualization/swarm_dashboard.py` to `Shared MLP-SAC + Mission Planner`.
65. **All 6 drones dead at step 50** — `done = True`, `mission_aborted = True`, `env.step()` ends episode cleanly. *File:* `env/swarm_env.py`.

---

## Section 4 — 10 Reinforcement-Learning Questions
66. **Why off-policy SAC over on-policy A2C/PPO on CPU?** Reuses 200k transitions.
67. **What is the role of `gamma = 0.99`?** Balances immediate target/collision rewards vs multi-step return-home horizon (`150` steps).
68. **Why is `TARGET_ENTROPY = -2.0`?** Standard `-dim(A)` heuristic for 2D continuous control.
69. **What happens if `tau` is too large (e.g. `0.5`)?** Target Critics chase online Critics too fast, risking Q-divergence.
70. **Why `q1_only` instead of `min(Q1, Q2)` in Actor loss?** Saves compute while Twin Critics still guard the Bellman target.
71. **Does `terminated` differ from `truncated`?** Yes: `terminated` is per-drone death (`d=1`), `truncated` is `t >= 150` (`d=0` for alive drones).
72. **Why clip rewards to `[-3.0, 8.0]`?** Prevents outlier penalty spikes from destabilizing Q-targets.
73. **What is the effective batch size per SAC gradient step?** `BATCH = 256` swarm steps × `6` drones = `1,536` transitions.
74. **Why separate `actor_opt` (`3e-4`), `critic_opt` (`3e-4`), `alpha_opt` (`1e-4`)?** Independent learning rates and clean gradient ownership.
75. **How does deterministic evaluation differ from training?** Uses `tanh(mean)` instead of sampling `mean + std * eps`.

---

## Section 5 — 10 System-Design & Engineering Questions
76. **How did you keep the codebase modular?** Clear boundaries: `core/` (kinematics), `env/` (sim), `ml/` (planner + SAC), `training/`, `evaluation/`, `utils/`, `visualization/`.
77. **Why keep `MissionPlanner` outside the neural network?** Explicit task assignment and failure requeuing are reliable and interpretable; RL focuses on continuous collision-safe flight.
78. **How did you prevent silent checkpoint corruption?** Atomic `.tmp` + `os.replace()` + `metadata.json` schema validation.
79. **How did you ensure reproducible benchmarks?** Fixed `seed_start = 2000`, `curriculum_ep = 225`, Wilson 95% CIs, and `config_snapshot.json` provenance.
80. **Why retire 4 implemented neural modules (`MetaAdapter`, `GNN`, `Transformer`, `Fusion`)?** Engineering discipline: CPU cost was `~2.5×` higher (`~6.5 hrs` for 3-seed matrix) without conclusive multi-seed evidence.
81. **How is experimental work still preserved?** Preserved in Git history (`7b6c73e`) and documented in `docs/ARCHITECTURE_DECISION.md`.
82. **Why two dashboards (`SwarmDashboard` and `TrainingDashboard`)?** Distinct purposes: post-training Mission Control replay vs live training telemetry.
83. **How does CI prevent regressions on Windows & Linux?** Headless Qt (`offscreen`), `Agg` Matplotlib, `compileall`, `ruff`, and `pytest` across Python `3.11` & `3.13`.
84. **Why keep binary checkpoints out of Git?** `.gitignore` excludes `checkpoints/`, `reports/`, `*.pth`, `*.pt` so repo stays lightweight and reproducible via `.\scripts\train_final.ps1`.
85. **How would you deploy this policy to a real drone?** Export `SACActorNet` (`104,580` params, `0.163 ms` CPU inference), wrap with a real-time safety filter (CBF), and replace 2D kinematics with 3D state estimation.

---

## Section 6 — 7 Collision-Aware Navigation Questions (`mlp_sac_collision_aware_v2`)
86. **What is relative velocity?** `nearest_neighbor_vel - own_vel` (normalized by `VEL_SCALE=3.0`), appended at indices `20..21` in `goal_conditioned_collision_v2`.
87. **How do you predict a possible collision?** Constant-velocity Closest Point of Approach (`compute_cpa` in `env/swarm_env.py`) over a `2.0`-step horizon.
88. **What is closest point of approach (CPA)?** The minimum predicted separation `d_cpa = ||r + t_cpa * v||` occurring at `t_cpa = clamp(-dot(r, v) / (dot(v, v) + eps), 0, horizon)`.
89. **Why is distance alone not enough?** A nearby neighbor moving *away* is safe, whereas a neighbor at the same distance moving *toward* you will collide unless you steer early.
90. **How do you train an agent to avoid collisions?** Combine the 22-D relative velocity input with symmetric, bounded CPA risk penalties (`cpa_risk_weight=0.35`, `obs_cpa_risk_weight=0.25`) so the Critic/Actor learn early evasion.
91. **What is the difference between reward shaping and a safety shield?** Reward shaping trains the Actor's own weights consistently across training and evaluation; a shield overrides actions post-hoc.
92. **How do you preserve mission completion while improving safety?** Keep potential-based progress shaping, `OptimalOneToOneAllocator`, and cap CPA penalties (`0.8` drone, `0.6` obs) so safety never overwhelms target rewards (`83%` success, `2.77` collisions on `4000..4099`).
