# DroneOps AI

**Multi-Agent Reinforcement Learning for Cooperative 2D Drone Swarm Coordination**

*Soft Actor-Critic (SAC) · FiLM MetaAdapter · Swarm GNN · Mission Transformer · Evolutionary Search · Curriculum Learning · Hierarchical Mission Planner*

---

## 1. Project Overview & Objectives

**DroneOps AI** is a 2D multi-agent reinforcement learning (MARL) simulation and monitoring suite in which a swarm of six autonomous drones learns to navigate toward mission targets, split coverage across targets, avoid obstacle penalty zones, conserve battery energy, and adapt when teammates fail.

The project is built in pure Python / PyTorch / NumPy with real-time Qt/PyQtGraph training analytics and a Matplotlib Mission Control Center.

---

## 2. Main Features

- **Shared-Policy SAC**: Twin critics, tanh-squashed Gaussian actor, automatic entropy temperature ($\alpha$) tuning, and Polyak target updates.
- **End-to-End Masked Representation Pipeline**: FiLM-style `MetaAdapter`, `SwarmGNN`, and `MissionTransformer` with explicit alive-drone masking, co-trained via the Critic loss with Polyak-averaged target encoders.
- **2D Point-Mass Swarm Environment**: 6 drones, hard boundary walls, obstacle penalty zones, global first-touch target rewards, and pre-episode binomial failure injection.
- **4-Phase Curriculum Learning**: Scales obstacle count (0 → 5), target count (2 → 3), target spread, and failure probability across training episodes.
- **Elitist `(1 + 8)` Evolutionary Search**: Periodically mutates the actor and evaluates candidates over multiple episodes, copying winning weights in-place so optimizer state remains intact.
- **Advisory Hierarchical Mission Planner & Task Coordination Engine**: Tracks mission phases (`IDLE`, `SEARCH`, `RESCUE`, `RETURN`), task lifecycles (`PENDING → ASSIGNED → IN_PROGRESS → COMPLETED | FAILED`), and dynamic reassignment on drone failure.
- **Two Real-Time Dashboards**:
  - **Training Dashboard** (`PySide6` + `pyqtgraph`): live RL curves, KPI cards, and synchronized Live/Historical Episode Replay.
  - **Mission Control Center** (`matplotlib`): live swarm map, communication links, velocity vectors, battery levels, task coordination status, and mission event log.
- **Versioned Checkpoints**: Saves all five model `state_dict`s plus `metadata.json` in `checkpoints/` and validates dimensions on load.

---

## 3. System Architecture

```mermaid
flowchart TD
    ENV["SwarmEnv (6 Drones, Collision-Aware 2D Arena)"] -->|"updates objectives & tasks"| PLANNER["MissionPlanner & TaskCoordinationEngine"]
    PLANNER -->|"assigned_target_id per drone"| OBS["Goal-Conditioned Local Obs (6 × 20) + alive_mask"]
    OBS --> META["MetaAdapter (FiLM, masked mean)"]

    META -->|"adapted (6, 20)"| GNN["SwarmGNN (masked mean-pool, 64-d)"]
    META -->|"adapted (6, 20)"| TRANS["MissionTransformer (masked self-attn, 64-d)"]

    META --> FUSE["Concatenate → Fused Embedding (6, 148)"]
    GNN --> FUSE
    TRANS --> FUSE

    FUSE -->|"detached features"| ACTOR["SACActorNet (2D tanh-Gaussian)"]
    FUSE -->|"critic gradients train encoders"| CRITIC["SACCriticNet (Twin Q1, Q2)"]
    ACTOR -->|"actions (6, 2)"| ENV
    EVO["EvolutionEngine (1+8 ES, in-place weight copy)"] -->|"periodic elitist update"| ACTOR
```

**Why this architecture?**
- **Shared policy**: All 6 drones share one Actor and Twin Critic, giving 6× sample efficiency and permutation-symmetric coordination.
- **Goal-conditioned observations**: `MissionPlanner` / `TaskCoordinationEngine` decides *which* target each drone owns, while the SAC Actor decides *how* to fly there safely.
- **SAC**: Continuous entropy-regularised control with automatic $\alpha$ tuning handles smooth 2D acceleration without manual exploration noise schedules.
- **MetaAdapter, GNN & Transformer**: Provide swarm-level context (masked FiLM normalization, mean-field social pooling, and content-based self-attention) that a single drone's local observation lacks.

---

## 4. Simulation Environment & Collision Physics

- **Arena & Boundary Collisions**: $[-12, 12]^2$ 2D square world (`WORLD_BOUND = 12.0`). Each drone has physical radius `DRONE_RADIUS = 0.35`, so drone centres are clamped to `±(WORLD_BOUND - DRONE_RADIUS)` with damped velocity reflection (`COLLISION_RESTITUTION = 0.5`), including corner collisions.
- **Kinematics & Energy**: Each drone is a 2D circular rigid-kinematics body (`core/drone.py`). Acceleration `action[:2]` is scaled by `0.2`, added to velocity, and clipped to `[-3.0, 3.0]` per axis. Each step drains `||action||_2 * 0.001` from initial energy `1.0`; reaching `0.0` permanently disables the drone (`alive = False`).
- **Obstacle Proximity vs. Physical Collisions**:
  - **Near-obstacle proximity steps** (`OBSTACLE_RADIUS = 2.0`): entering `< 2.0` triggers a linear soft proximity penalty (`OBSTACLE_PENALTY = 0.4`) and increments `near_obstacle_steps`.
  - **Solid physical obstacle core** (`OBSTACLE_BODY_RADIUS = 1.0`): geometric contact (`dist < DRONE_RADIUS + OBSTACLE_BODY_RADIUS = 1.35`) is resolved across `PHYSICS_SUBSTEPS = 14` substeps per step (preventing high-speed tunnelling, since max relative substep displacement `~0.606 < 2 * DRONE_RADIUS = 0.70`), reflects inward normal velocity while preserving tangential motion, handles exact-centre overlaps without NaN, increments `obstacle_collisions` once per new contact, and applies `COLLISION_PENALTY = 1.5`.
- **Drone-to-Drone Collisions**: Pairwise geometric overlap (`dist < 2 * DRONE_RADIUS = 0.70`) is resolved symmetrically across both drones over bounded iterative passes (`COLLISION_SAFETY_MARGIN = 0.01`) with deterministic fallback separation for exact overlaps, velocity impulse reflection, and `DRONE_COLLISION_PENALTY = 1.0` per new contact.
- **Sustained Contact Deduplication**: Active obstacle and drone contacts are tracked across steps so resting contact does not repeatedly count new collision events or multiply-penalize every frame.
- **Failures & Reproducibility**: Binomial pre-episode failure injection scaled by the curriculum phase, using an environment-owned `np.random.Generator` (`SwarmEnv(seed=...)`).

> **Safety Note:** Physical collision response resolves overlaps after movement and penalizes contacts; it does **not** guarantee collision-free navigation.

---

## 5. Observation & Action Spaces

### Action Space (`ACTION_DIM = 2`)
- Continuous 2D acceleration control `(ax, ay) ∈ [-1, 1]^2`.
- Energy consumption is proportional to the 2D control norm `||action||_2`.

### Observation Space (`STATE_DIM = 20` per drone)
| Indices | Feature | Range / Notes |
|---|---|---|
| `0..1` | Normalized position `(x, y) / 12.0` | `[-1, 1]` |
| `2..3` | Normalized velocity `(vx, vy) / 3.0` | `[-1, 1]` |
| `4` | Remaining battery energy | `[0, 1]` |
| `5` | Alive flag (`1.0` alive, `0.0` dead) | `{0, 1}` |
| `6..10` | Sorted distances to up to 5 alive neighbours (`/ 24.0`), padded with `1.0` | `[0, 1]` |
| `11..12` | Unit direction vector to nearest alive neighbour | `[-1, 1]` |
| `13` | Normalized distance to nearest obstacle (`/ 24.0`, `1.0` if none) | `[0, 1]` |
| `14` | Normalized distance to **assigned target** (`/ 24.0`, `1.0` if unassigned) | `[0, 1]` |
| `15..16` | Unit direction vector to **assigned target** (`[0, 0]` if unassigned) | `[-1, 1]` |
| `17..18` | Unit direction vector to nearest obstacle | `[-1, 1]` |
| `19` | `assignment_valid` flag (`1.0` if assigned, `0.0` if unassigned/dead) | `{0, 1}` |

Dead drones return all zeros (`alive = 0.0, assignment_valid = 0.0`), making dead status unambiguously distinguishable from missing-neighbour padding (`1.0`).

---

## 6. SAC Architecture & Training Process

- **Algorithm**: Shared-policy Soft Actor-Critic (`training/trainer.py`).
- **Actor (`SACActorNet`)**: 3-layer MLP (`147 → 256 → 256 → 128`) outputting Gaussian `mean` and clamped `log_std ∈ [-5, 2]`, squashed with `tanh` and exact log-determinant Jacobian correction.
- **Twin Critics (`SACCriticNet`)**: Dual Q-networks (`Q1`, `Q2`) taking `[fused_state, action]`; Bellman target uses `min(Q1', Q2') - α · log π(a'|s')`.
- **Automatic Entropy Tuning**: `log_alpha` optimized toward `TARGET_ENTROPY = -2.0` with `alpha_min = 0.05`.
- **Termination vs. Truncation**: `SwarmEnv` distinguishes genuine per-drone termination (`terminated[i] = not drone.alive`, Bellman mask `0`) from episode time-limit truncation (`truncated = (t >= MAX_STEPS)`, Bellman mask `1` so bootstrapping continues).
- **Schedule**: Warm-up for `1000` steps with uniform random actions, then `2` gradient updates every `4` environment steps (`BATCH = 256`, `GAMMA = 0.99`, `TAU = 0.005`, `REWARD_SCALE = 5.0`).

---

## 7. MetaAdapter, GNN & Transformer Roles

The three representation networks are **trained end-to-end via the Critic loss**, while **Polyak-averaged target copies** (`meta_target`, `gnn_target`, `trans_target`) stabilize Bellman targets. The Actor receives `fused_s.detach()` to prevent Actor/Critic gradient tug-of-war on shared encoders.

- **`MetaAdapter` (`ml/meta/meta_adapter.py`)**: Computes the masked mean over alive drones and applies bounded FiLM modulation (`scale ∈ [0.5, 1.5]`, `shift`) to each drone's 19-dim state. Dead drone outputs are zeroed.
- **`SwarmGNN` (`ml/gnn/swarm_gnn.py`)**: Performs masked mean-aggregation message passing across alive drones, producing a 64-dim social embedding per drone.
- **`MissionTransformer` (`ml/transformer/mission_transformer.py`)**: 2-layer, 4-head permutation-equivariant Transformer encoder treating alive drones as tokens via `src_key_padding_mask` (with all-dead NaN guard), producing a 64-dim global context vector.
- **Feature Fusion**: Concatenates `[adapted (19) | gnn (64) | transformer (64)]` → `FUSED_DIM = 147`.

---

## 8. Reward System & Coordination

Per alive drone, per step (`env/swarm_env.py`), clipped to `[-3.0, 8.0]`:

$$r_i = \text{clip}\!\left(\sum_{t \notin \mathcal{G}} \frac{1}{1 + d_{i,t}} + 2.0 \cdot \mathbb{I}[\text{first global hit}] + 0.15 \cdot \mathbb{I}[\text{closest alive to } t \notin \mathcal{G}] - \sum_{o:\,d_{i,o}<2} 0.4\!\left(1 - \frac{d_{i,o}}{2}\right) + 0.01 \cdot e_i,\; -3,\; 8\right)$$

- **Global First-Touch Bonus (Fair Attribution)**: `_process_target_completions()` evaluates all targets once per step and awards `+2.0` **only to the closest alive drone** (deterministic tie-break by `drone.id`), eliminating iteration-order bias and multi-drone target farming.
- **Return-Home Shaping**: During `MissionPhase.RETURN`, alive drones receive `HOME_POS = [0, 0]` as their goal and earn `0.5 / (1 + dist_home)` plus a one-time `+1.0` arrival bonus within `HOME_RADIUS = 2.0`.
- **Tracked Episode Metrics** (`SwarmEnv.episode_metrics()` / `Metrics`): `unique_target_coverage`, `all_objectives_completed`, `drones_returned`, `return_rate`, `mission_abort`, `duplicate_visits`, `near_obstacle_steps`, `obstacle_collisions`, `drone_collisions`, `total_collisions`, `collision_penalties`, `collision_affected_drones`, `collision_free`, `mean_energy`, `drones_failed`, `mission_success`, and `coordination`.

---

## 9. Curriculum Learning

Normal training (`DEMO_FAST_CURRICULUM = False` in `utils/config.py`) uses the full 500-episode schedule:

| Phase | Episodes | Obstacles | Targets | Target Range | Failure Prob (Max) |
|---|---|---|---|---|---|
| 0 | 0 – 74 | 0 | 2 | `±4` | `0.00` (0) |
| 1 | 75 – 149 | 2 | 2 | `±5` | `0.01` (1) |
| 2 | 150 – 224 | 4 | 3 | `±6` | `0.02` (1) |
| 3 | 225+ | 5 | 3 | `±7` | `0.03` (1) |

Setting `DEMO_FAST_CURRICULUM = True` accelerates transitions to episodes `10 / 20 / 30` for quick demonstrations without altering environment physics.

---

## 10. Evolution Mechanism

Every `EVOLVE_EVERY = 50` episodes, `EvolutionEngine` (`ml/evolution/evolution_engine.py`) generates `8` Gaussian-perturbed actor mutants (`sigma = 0.02`) and evaluates each over `3` deterministic episodes (`Trainer._fitness`). If a mutant beats the current actor, its weights are copied **in-place** via `load_state_dict()`, keeping `Trainer.actor_opt` bound to the active actor parameters.

---

## 11. Mission Planner & Goal-Conditioned Task Allocation

`MissionPlanner` (`ml/planner/mission_planner.py`) and `TaskCoordinationEngine` (`ml/planner/coordination_engine.py`) manage mission phases (`IDLE`, `SEARCH`, `RESCUE`, `RETURN`), task lifecycles (`PENDING → ASSIGNED → IN_PROGRESS → COMPLETED | FAILED`), and `MultiCriteriaAllocator` (distance, battery, workload) with automatic task reassignment when an assigned drone goes offline.

`SwarmEnv` owns the planner and injects each drone's assigned target (`assigned_target_dist`, `assigned_target_dir`, `assignment_valid`) directly into its 20-dim observation during both `Trainer` rollouts and `evaluate.py` benchmarks. Unassigned drones receive `assignment_valid = 0.0` so they avoid crowding already-assigned targets.

---

## 12. Training Dashboard & Mission Control

- **Training Dashboard** (`visualization/training_dashboard.py`): Launched automatically by `python main.py` while training runs in a background thread. Displays live reward, losses, alpha, replay buffer size, real mission success rate, and a synchronized **Episode Replay** (Live mode follows the active training episode; Past Episode dropdown replays preserved historical episodes with their real obstacles and failures).
- **Mission Control Center** (`visualization/swarm_dashboard.py`): Launched by `python run_dashboard.py`. Loads validated checkpoints from `checkpoints/` and renders the live 2D swarm map, communication links, velocity vectors, battery bars, task coordination status, and mission event log.

---

## 13. Checkpoint Structure

Trained models are saved to `checkpoints/`:

```
checkpoints/
├── actor_trained.pth
├── critic_trained.pth
├── gnn_trained.pth
├── trans_trained.pth
├── meta_trained.pth
└── metadata.json       # includes version=2, physics_version="collision_v1", dims, and radii
```

`utils/checkpoints.py` validates `metadata.json` (architecture dimensions and `physics_version`) and tensor shapes on load, raising a clear error if checkpoints are missing, dimension-mismatched, or trained under older pre-collision physics (`allow_legacy_physics=True` enables explicit transfer evaluation). Legacy root-level `*_trained.pth` files (16-dim state, 4-dim action) are preserved for reference and are never silently loaded.

---

## 14. Policy Benchmarking (`evaluate.py`)

`evaluate.py` compares three policies under identical Phase-3 scenarios (`curriculum_ep = 225`) using fixed environment-owned seeds (`1000..1029` by default):

1. **Random Policy** (`evaluation/policies.py`): seeded uniform continuous actions in `[-1, 1]^2` with dead-drone masking.
2. **Heuristic Policy** (`evaluation/policies.py`): local observation-based controller combining target attraction, obstacle repulsion, neighbour separation, and velocity damping.
3. **Trained SAC Policy** (`evaluation/policies.py`): deterministic squashed policy mean (`actor.deterministic`) using validated checkpoints and the masked MetaAdapter + GNN + Transformer fusion pipeline under `torch.inference_mode()` (never falls back to random weights if checkpoints are missing).

### Running Evaluation & Generating Plots

```bash
python evaluate.py --episodes 30 --seed-start 1000
```

Outputs are saved to `reports/benchmarks/`:
- `per_episode_results.csv` (all 15 mission, safety, and energy metrics per episode)
- `summary_metrics.json` (mean, median, std, and 95% confidence interval per policy)
- `benchmark_report.md` (summary comparison table)
- 6 comparison plots (`avg_reward_comparison.png`, `mission_success_rate_comparison.png`, `target_coverage_comparison.png`, `obstacle_collision_comparison.png`, `drone_collision_comparison.png`, `remaining_energy_comparison.png`)

### Held-Out 30-Seed Benchmark & Ablation Results (`seeds 1000..1029`, Phase 3, `collision_v2_substeps`)

| Policy | Success Rate (95% Wilson CI) | Target Coverage | Avg Reward | Obstacle Collisions | Drone Collisions | Collision-Free Ep (95% Wilson CI) | Remaining Energy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random** | 80.0% [62.7%, 90.5%] | 91.1% ± 7.0% | 19.69 ± 3.56 | 12.60 ± 1.15 | 4.70 ± 0.81 | 0.0% [0.0%, 11.3%] | 0.888 ± 0.002 |
| **Heuristic (Goal-Conditioned)** | **93.3% [78.7%, 98.2%]** | **97.8% ± 3.0%** | 14.38 ± 1.33 | 10.40 ± 2.12 | 17.60 ± 3.32 | 0.0% [0.0%, 11.3%] | 0.887 ± 0.011 |
| **SAC Model A (Direct 20-d MLP, 25 eps)** | 43.3% [27.4%, 60.8%] | 74.4% ± 10.2% | 26.03 ± 3.27 | 5.37 ± 1.65 | 1.93 ± 0.55 | 0.0% [0.0%, 11.3%] | 0.998 ± 0.000 |
| **SAC Model B (Full Rep Stack, 25 eps)** | 40.0% [24.6%, 57.7%] | 66.7% ± 11.3% | **30.92 ± 4.40** | **3.67 ± 0.96** | **1.33 ± 0.42** | **6.7% [1.8%, 21.3%]** | 0.997 ± 0.000 |

> **Honest Note on Training Budget & Ablation:** Full 500-episode CPU training takes ~2 hours per seed (`~14s/ep` with `MissionTransformer`). Both `Model A` and `Model B` above were evaluated at the **25-episode checkpoint** (`seed 42`, still in Curriculum Phase 0). Even early in training, `Model B` (MetaAdapter + GNN + Transformer) achieves fewer obstacle/drone collisions (`3.67` / `1.33` vs `5.37` / `1.93`) and higher reward, while `Model A` trains ~2.2× faster. `checkpoints/seed42/latest` is resumable to 500 episodes via:
> ```bash
> python main.py --resume checkpoints/seed42/latest --episodes 500 --seed 42 --no-dashboard --checkpoint-dir checkpoints/seed42
> ```
> See also [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) and [docs/PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md).

---

## 15. Installation

```bash
git clone https://github.com/dhairyapanchori/DroneOps-AI.git
cd DroneOps-AI

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Requires **Python 3.10+** (CPU supported; no GPU required).

---

## 16. How to Start Training

```bash
python main.py
```

Trains for `MAX_EPISODES = 500` episodes under `collision_v1` physics, opens the Training Dashboard, and saves validated checkpoints to `checkpoints/`. (Because collision physics alters transition dynamics, retrain with `python main.py` after upgrading from pre-collision checkpoints.)

---

## 17. How to Launch Each Dashboard

- **Mission Control Center** (requires trained checkpoints in `checkpoints/`):
  ```bash
  python run_dashboard.py
  ```
- **7-Scene Showcase Demo** (requires trained checkpoints in `checkpoints/`):
  ```bash
  python swarm_dashboard_demo.py
  ```

---

## 18. How to Run Tests & CI

```bash
python -m pytest -v
```

GitHub Actions CI (`.github/workflows/ci.yml`) automatically runs bytecode compilation, Ruff linting, and the full `pytest` suite on every push and pull request to `main`.

---

## 19. Project Directory Structure

```
drone-swarm/
├── main.py                         # Training + TrainingDashboard entry point
├── evaluate.py                     # Multi-policy benchmark CLI
├── run_dashboard.py                # Mission Control evaluation entry point
├── swarm_dashboard_demo.py         # 7-scene showcase demo
├── requirements.txt
├── core/
│   └── drone.py                    # 2D circular kinematics, energy, 19-dim obs
├── env/
│   └── swarm_env.py                # SwarmEnv, collision physics, curriculum, rewards
├── evaluation/
│   ├── policies.py                 # RandomPolicy, HeuristicPolicy, SACPolicy
│   └── benchmark.py                # Fair evaluator, stats (CI95), CSV/JSON/MD/plots
├── ml/
│   ├── marl/
│   │   ├── actor.py                # SAC tanh-Gaussian actor
│   │   └── critic.py               # Twin Q-networks
│   ├── meta/
│   │   └── meta_adapter.py         # Masked FiLM context adapter
│   ├── gnn/
│   │   └── swarm_gnn.py            # Masked mean-aggregation SwarmGNN
│   ├── transformer/
│   │   └── mission_transformer.py  # Masked permutation-equivariant Transformer
│   ├── evolution/
│   │   └── evolution_engine.py     # (1+λ) elitist ES (in-place weight copy)
│   └── planner/                    # Advisory MissionPlanner & TaskCoordinationEngine
├── training/
│   └── trainer.py                  # SAC + critic-driven representation training
├── utils/
│   ├── config.py                   # Central configuration (incl. collision geometry)
│   ├── checkpoints.py              # Versioned save/load & physics/dim validation
│   └── replay_buffer.py            # Uniform swarm transition replay buffer
├── metrics/
│   └── logger.py                   # Per-episode metrics logger
├── visualization/
│   ├── training_dashboard.py       # PySide6/PyQtGraph RL dashboard
│   └── swarm_dashboard.py          # Matplotlib Mission Control Center
└── tests/                          # Automated unit, physics, benchmark & integration tests
```

---

## 20. Current Limitations & Future Improvements

- **Retraining Required for Collision-Aware SAC**: A fresh 500-episode `python main.py` run is required to produce `collision_v1` SAC checkpoints in `checkpoints/` before SAC can be included in `evaluate.py` benchmarks.
- **Physical Response vs. Predictive Avoidance**: Collision handling resolves overlaps and penalizes contacts; it does not guarantee collision-free navigation.
- **Advisory Planner**: `MissionPlanner` task assignments are not yet conditioned into the SAC Actor's observation or reward; drones coordinate purely via learned observations, GNN/Transformer context, and the closest-drone coordination reward.
- **2D Kinematics & Fixed Swarm Size**: No aerodynamic drag or wind disturbances; `NUM_DRONES = 6` is fixed across environment and replay buffer flattening.
- **Future Work**: Goal-conditioned policy integration with `TaskCoordinationEngine`, distance-thresholded sparse GNN adjacency, and vectorized multi-env training.
