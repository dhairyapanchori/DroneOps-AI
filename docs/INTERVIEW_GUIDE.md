# DroneOps AI — Technical Interview Guide

This guide explains the **DroneOps AI** architecture, algorithms, design trade-offs, and failure modes in clear, interview-ready language tied directly to the actual codebase.

---

## 1. High-Level Story

> *"DroneOps AI is a cooperative multi-agent reinforcement learning (MARL) simulation where six 2D drones share a goal-conditioned Soft Actor-Critic (SAC) policy to cover mission targets, avoid obstacles and collisions, conserve energy, and return to base — even when teammates fail."*

```text
MissionPlanner (SEARCH / RESCUE / RETURN)
        │  assigns target_id (or HOME in RETURN)
        ▼
Local Drone Observation (20-d) + alive_mask
        │
        ▼
Representation Stack (MetaAdapter → SwarmGNN + MissionTransformer → 148-d)
        │
        ▼
Shared SAC Actor (2D continuous acceleration)
        │
        ▼
Substepped Collision-Aware 2D Environment (PHYSICS_SUBSTEPS = 14)
        │
        ▼
Rewards, Metrics & Replay Buffer → SAC Updates + Validation Checkpointing
```

### Key Design Questions
- **Why 6 drones?** Large enough to require non-trivial spatial coordination, target splitting, and failure recovery, yet small enough for `O(N^2)` self-attention and pairwise collision checks to run on a CPU.
- **Why one shared Actor & Critic (parameter sharing)?** Homogeneous drones share the same physics and task structure. Sharing one policy gives 6× sample efficiency per environment step and makes the policy permutation-invariant when paired with set-based encoders.
- **Why Soft Actor-Critic (SAC)?** Drone acceleration is continuous (`[-1, 1]^2`). SAC maximizes both expected return and policy entropy, using automatic temperature ($\alpha$) tuning instead of brittle manual exploration noise schedules.
- **Why Curriculum Learning?** Starting with 0 obstacles, 2 close targets, and 0% failure rate (Phase 0) lets SAC learn basic goal-directed flight before facing 5 obstacles, 3 wide targets, and binomial failures (Phase 3).

---

## 2. Component Breakdown (9-Point Reference)

### A. Hierarchical Mission Planner & Task Coordination (`ml/planner/`)
1. **Problem solved:** Decides *which* objective each drone should pursue and tracks mission phases (`IDLE`, `SEARCH`, `RESCUE`, `RETURN`).
2. **Why needed:** Without explicit task allocation, greedy or local policies crowd the same nearest target and cause drone-drone collisions.
3. **How it works:** `TaskCoordinationEngine` creates one `MissionTask` per target (`PENDING → ASSIGNED → IN_PROGRESS → COMPLETED | FAILED`). `MultiCriteriaAllocator` scores `(task, drone)` pairs by proximity, battery, and workload. In `RETURN`, pending tasks are frozen and all alive drones receive `HOME_POS = [0, 0]`.
4. **Implementation:** `ml/planner/mission_planner.py`, `ml/planner/coordination_engine.py`, `ml/planner/allocation_engine.py`, `ml/planner/task.py`.
5. **Inputs:** Live drone positions, energy, `alive` flags, and `env.targets_reached`.
6. **Outputs:** `CoordinationState.drone_assignments` (`dict[drone_id, task_id | None]`) and `MissionPhase`.
7. **Tests:** `tests/test_planner_integration.py`, `tests/test_phase2_integration.py`, `tests/test_hardening_phase1.py`.
8. **Limitation:** Greedy `MultiCriteriaAllocator` is not globally optimal like Hungarian matching, and extra drones (`6 drones > 3 targets`) remain unassigned during `SEARCH`/`RESCUE`.
9. **Interviewer Q:** *"What happens if a drone dies mid-task?"* → `_advance_task_lifecycles()` detects the assigned drone is offline, marks the task `FAILED`, and immediately calls `requeue()` back to `PENDING` so another available drone is assigned on the same step.

### B. Goal-Conditioned Observation (`core/drone.py`, `env/swarm_env.py`)
1. **Problem solved:** Encodes local kinematics, safety, neighbour proximity, and the planner's assigned goal into a fixed 20-dim normalized vector.
2. **Why needed:** If planner assignments never entered the observation, the SAC Actor could not follow them.
3. **How it works:** `[pos(2), vel(2), energy(1), alive(1), neighbor_dists(5), nearest_neighbor_dir(2), nearest_obs_dist(1), goal_dist(1), goal_dir(2), obs_dir(2), goal_valid(1)]`. Missing neighbours pad with `1.0` (distinct from `0.0` collocated); dead drones output all zeros (`alive=0.0`).
4. **Implementation:** `Drone.state()` in `core/drone.py`, called by `SwarmEnv.states()`.
5. **Inputs:** Neighbour drones, obstacles, and `assigned_target` (target in `SEARCH`/`RESCUE`, `[0, 0]` in `RETURN`, `None` if unassigned).
6. **Outputs:** `np.ndarray` of shape `(6, 20)`.
7. **Tests:** `tests/test_phase1_core.py`, `tests/test_planner_integration.py`.
8. **Limitation:** A drone only senses the single nearest obstacle and nearest neighbour direction directly; multi-drone context relies on the GNN/Transformer.
9. **Interviewer Q:** *"How do you distinguish a dead drone from a missing neighbour?"* → Dead drones have `alive = 0.0` (index 5) and all-zero features, whereas alive drones with dead teammates have `alive = 1.0` and `1.0` (max distance) in unused neighbour slots.

### C. Representation Stack: MetaAdapter, SwarmGNN & MissionTransformer (`ml/meta/`, `ml/gnn/`, `ml/transformer/`)
1. **Problem solved:** Gives each drone swarm-wide context beyond its 20-dim local observation while ignoring dead drones.
2. **Why needed:** Local observations alone do not tell a drone where all other teammates are heading.
3. **How it works:**
   - `MetaAdapter`: Computes masked mean over alive drones to generate FiLM `scale ∈ [0.5, 1.5]` and `shift` on the 20-dim state.
   - `SwarmGNN`: Masked mean-aggregation message passing → 64-dim social vector.
   - `MissionTransformer`: 2-layer, 4-head permutation-equivariant Transformer with `src_key_padding_mask` (plus an all-dead NaN guard) → 64-dim attention context.
   - Concatenated into `FUSED_DIM = 148`. Co-trained by the **Critic loss**; Actor receives `fused.detach()` to prevent Actor/Critic gradient tug-of-war, while target encoders are Polyak-averaged (`TAU = 0.005`).
4. **Implementation:** `ml/meta/meta_adapter.py`, `ml/gnn/swarm_gnn.py`, `ml/transformer/mission_transformer.py`, `Trainer._fuse()` in `training/trainer.py`.
5. **Inputs:** `(B, 6, 20)` states and `(B, 6)` alive mask (`states[..., 5] > 0.5`).
6. **Outputs:** `(B, 6, 148)` fused embeddings (zeroed for dead drones).
7. **Tests:** `tests/test_phase1_core.py` (shapes, masking, all-dead NaN guard, gradient flow).
8. **Limitation:** Adds significant CPU overhead (~10–15s/episode during updates) and may not always outperform a direct 20-dim MLP without long training.
9. **Interviewer Q:** *"Why detach fused features in the Actor update?"* → Letting both Actor and Critic backprop into shared encoders couples their losses and destabilizes Bellman targets. Training encoders via the Critic + Polyak target encoders keeps value targets stationary.

### D. Soft Actor-Critic (`ml/marl/actor.py`, `ml/marl/critic.py`, `training/trainer.py`)
1. **Problem solved:** Learns continuous 2D acceleration control `(ax, ay) ∈ [-1, 1]^2`.
2. **Why needed:** Continuous control with entropy regularization explores smoothly and avoids premature deterministic collapse.
3. **How it works:** `SACActorNet` outputs Gaussian `mean` and `log_std ∈ [-5, 2]`, applies `tanh` squashing with exact log-det-Jacobian correction. `SACCriticNet` uses twin Q-heads (`min(Q1', Q2')`) to curb overestimation. `log_alpha` is tuned toward `TARGET_ENTROPY = -2.0` (`alpha_min = 0.05`). Crucially, `terminated` (dead drone) stops bootstrapping (`d = 1`), whereas `truncated` (`t >= MAX_STEPS`) continues bootstrapping (`d = 0`).
4. **Implementation:** `ml/marl/actor.py`, `ml/marl/critic.py`, `training/trainer.py`.
5. **Inputs:** `(B*6, 148)` fused states (and `(B*6, 2)` actions for Critic).
6. **Outputs:** `action ∈ [-1, 1]^2`, `log_prob`, and `(Q1, Q2)`.
7. **Tests:** `tests/test_phase1_core.py`, `tests/test_phase3_comprehensive.py`.
8. **Limitation:** Off-policy uniform replay (`ReplayBuffer`) does not prioritize rare collision or failure transitions.
9. **Interviewer Q:** *"Why separate terminated from truncated?"* → A time-limit cutoff (`t = 150`) is not a failure state; zeroing future Q-values at `t = 150` creates artificial value drops near the horizon.

### E. Collision-Aware Substepped Physics (`core/drone.py`, `env/swarm_env.py`)
1. **Problem solved:** Prevents high-speed tunnelling and enforces physical radii (`DRONE_RADIUS = 0.35`, `OBSTACLE_BODY_RADIUS = 1.0`).
2. **Why needed:** Single-step Euler integration at max speed `3.0` (`disp ≈ 4.24`) can jump straight across a `2 * 0.35 = 0.70` drone or `1.35` obstacle-drone threshold.
3. **How it works:** `SwarmEnv.step()` runs `PHYSICS_SUBSTEPS = 14` substeps (`max relative disp ≈ 0.606 < 0.70`), resolving drone-obstacle overlaps (normal reflection, tangential preservation), symmetric drone-drone overlaps, and radius-adjusted walls (`±11.65`) per substep, then deduplicates active contacts once per `env.step()`.
4. **Implementation:** `Drone.step_substep()` in `core/drone.py`, `SwarmEnv._resolve_collisions_substep()` in `env/swarm_env.py`.
5. **Inputs:** `(6, 2)` acceleration actions.
6. **Outputs:** Updated positions/velocities, `obstacle_collisions`, `drone_collisions`, and `near_obstacle_steps`.
7. **Tests:** `tests/test_collision_physics.py`, `tests/test_hardening_phase1.py`.
8. **Limitation:** Reactive collision resolution resolves overlaps after movement; it does **not** guarantee collision-free navigation.
9. **Interviewer Q:** *"How do you avoid counting one collision every frame?"* → `_active_obs_contacts` and `_active_drone_contacts` track ongoing contact pairs across steps; only newly initiated pairs increment collision counters and trigger discrete penalties.

### F. Reward, Checkpointing & Benchmarking (`env/swarm_env.py`, `utils/checkpoints.py`, `evaluation/`)
1. **Reward & Attribution:** `_process_target_completions()` runs once per step, awarding `+2.0` (`TARGET_REWARD`) **only to the closest alive drone** per uncovered target (deterministic tie-break by `drone.id`). Clipped to `[-3.0, 8.0]`.
2. **Checkpointing:** `Trainer` separates **latest resumable state** (`checkpoints/<run>/latest/` with optimizers, RNGs, and replay buffer) from **best consistent inference snapshot** (selected on fixed `VAL_SEEDS = [500..504]` by `(success, coverage, -collisions, reward, energy)`).
3. **Benchmarking:** `evaluate.py` compares `Random`, `Heuristic`, and `SAC` on 30 held-out seeds (`1000..1029`) using asymmetric Wilson 95% CIs for binary rates and normal 95% CIs for continuous metrics.

---

## 3. Scenario-Based Interview Q&A

- **Q: Two drones reach the same target in the same step. Who gets the bonus?**
  `SwarmEnv._process_target_completions()` evaluates all alive drones within `TARGET_RADIUS = 1.5` simultaneously and awards `TARGET_REWARD` only to `min(candidates, key=lambda c: (dist, drone_id))`. The second drone's visit is logged as a `duplicate_visit` with no bonus.
- **Q: Why can reward increase while mission success stays low?**
  Drones earn dense proximity shaping (`1 / (1 + dist)`) and energy reward (`0.01 * energy`) every step. A policy that hovers near targets without touching them—or wanders safely for all 150 steps—can accumulate higher total reward than a policy that finishes targets quickly and damps to rest. That is why we evaluate Mission Success, Target Coverage, Collisions, and Energy separately.
- **Q: How do you know a checkpoint is compatible?**
  `utils/checkpoints.py` validates `metadata.json` (`version=3`, `obs_schema_version="goal_conditioned_v1"`, `mission_planning_mode="goal_conditioned_task_engine"`, `physics_version="collision_v2_substeps"`, and `state_dim/action_dim/fused_dim`) plus tensor shapes, failing loudly on mismatch.

---

## 4. Quick-Reference Cheat Sheet

| Constant / File | Value / Role |
|---|---|
| `NUM_DRONES / STATE_DIM / ACTION_DIM / FUSED_DIM` | `6 / 20 / 2 / 148` (`utils/config.py`) |
| `PHYSICS_SUBSTEPS` | `14` (`env/swarm_env.py`) |
| `VAL_SEEDS / EVO_SEEDS / Test Seeds` | `500..504` / `900..902` / `1000..1029` |
| Train command | `python main.py --episodes 500 --seed 42 --no-dashboard --checkpoint-dir checkpoints/seed42` |
| Resume command | `python main.py --resume checkpoints/seed42/latest --episodes 500 --no-dashboard --checkpoint-dir checkpoints/seed42` |
| Benchmark command | `python evaluate.py --episodes 30 --seed-start 1000 --checkpoint-dir checkpoints/seed42` |
| Test command | `python -m pytest -v` |
