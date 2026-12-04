# DroneOps AI

**Cooperative Multi-Agent Reinforcement Learning for 2D Autonomous Drone Swarm Coordination**

*Shared-Policy Soft Actor-Critic (MLP-SAC) · Goal-Conditioned Mission Planning · 14-Substep Collision Physics · 4-Phase Curriculum · Reproducible Benchmarking*

---

## 1. Problem Statement & What the Six Drones Do

**DroneOps AI** is a pure-Python/PyTorch multi-agent reinforcement learning (MARL) simulation and benchmarking platform where **six 2D drones** coordinate to:
- Reach 3 spatial targets without crowding the same objective.
- Avoid solid obstacles (`OBSTACLE_BODY_RADIUS = 1.0`, `OBSTACLE_RADIUS = 2.0`) and inter-drone collisions (`DRONE_RADIUS = 0.35`).
- Conserve battery energy and dynamically reassign tasks when a teammate fails.
- Return to base (`HOME_POS = [0, 0]`) once objectives complete or energy drops below threshold (`PLANNER_RETURN_ENERGY = 0.25`).

---

## 2. Production Architecture (`mlp_sac_v1`)

![DroneOps-AI Production Architecture](docs/assets/architecture.png)

```text
Swarm Environment (6 drones)
  ↓
MissionPlanner + TaskCoordinationEngine (SEARCH / RESCUE / RETURN / IDLE)
  ↓
20-D Goal-Conditioned Observation per Drone
  ↓
Shared SAC Actor (20 → 256 → 256 → 128 → 2)
  ↓
2D Continuous Acceleration (ax, ay) ∈ [-1, 1]²
  ↓
14-Substep Collision Physics, Energy & Reward
  ↓
Replay Buffer (200k) + Twin Critics (22 → 256 → 256 → 1) + SAC Updates
  ↓
Shared Actor Improves Across 4-Phase Curriculum
```

- **Separation of concerns:** `MissionPlanner` decides *what* target each drone should pursue; the shared `SACActorNet` learns *how* to fly there safely and efficiently.
- **Why `mlp_sac_v1`?** See [ARCHITECTURE_DECISION.md](docs/ARCHITECTURE_DECISION.md) — `mlp_sac_v1` is the verified, fastest-to-train, 500-episode production baseline, whereas experimental GNN/Transformer/MetaAdapter/Fusion variants only completed 50-episode CPU screening (`SCREENING — NOT FINAL EVIDENCE`) and are preserved in Git history rather than shipped in production code.

---

## 3. Environment, Observations, Planning & SAC

- **20-D Goal-Conditioned Observation (`core/drone.py`):** `[pos(2), vel(2), energy(1), alive(1), neighbor_dists(5), nearest_neighbor_dir(2), nearest_obs_dist(1), goal_dist(1), goal_dir(2), obs_dir(2), goal_valid(1)]`. Dead drones observe all zeros.
- **Mission Planner (`ml/planner/`):** `MissionPlanner` + `TaskCoordinationEngine` (`MultiCriteriaAllocator` scoring distance, battery, and load) manages `SEARCH → RESCUE → RETURN → IDLE` and automatically requeues targets on teammate failure.
- **Shared Actor & Twin Critics (`ml/marl/`):** One `SACActorNet(20, 2)` (tanh-squashed Gaussian, `log_std ∈ [-5, 2]`) shared across all 6 drones; twin `SACCriticNet(20, 2)` (`22 → 256 → 256 → 1`) with target networks (`tau = 0.005`) and automatic entropy tuning (`target_entropy = -2.0`, `alpha_min = 0.05`).
- **4-Phase Curriculum (`env/swarm_env.py`):** Phase 0 (`ep 0–74`, 0 obstacles, 0 failures) → Phase 1 (`ep 75–149`, 2 obstacles) → Phase 2 (`ep 150–224`, 4 obstacles) → Phase 3 (`ep 225+`, 5 obstacles, 3 targets).
- **14-Substep Collision Physics (`collision_v2_substeps`):** Each step runs `14` physics substeps (`max relative displacement/substep ~0.606 < 2 * DRONE_RADIUS = 0.70`) to prevent tunnelling, with damped velocity reflection and contact deduplication.

---

## 4. Installation & Exact Run Commands

```powershell
git clone https://github.com/dhairyapanchori/DroneOps-AI
cd DroneOps-AI
.\scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
```

| Task | Command | Notes |
|---|---|---|
| **Train (500 eps, seed 42, headless)** | `.\scripts\train_final.ps1` | Saves & auto-resumes `checkpoints/final_simple_seed42/` |
| **Train (custom args)** | `python main.py --episodes 500 --seed 42 --no-dashboard` | Add `--resume checkpoints/.../latest` to resume |
| **Evaluate (30 held-out seeds `2000..2029`)** | `.\scripts\evaluate_final.ps1` | Writes CSV/JSON/MD/plots to `reports/final_benchmark/` |
| **Evaluate (custom seeds)** | `python evaluate.py --episodes 100 --seed-start 2000 --checkpoint-dir checkpoints/final_simple_seed42` | Compares Random, Heuristic, and SAC |
| **Mission Control Dashboard** | `.\scripts\run_demo.ps1` | Launches `run_dashboard.py` with trained checkpoint |
| **Run Test Suite** | `python -m pytest -v` | Runs full automated suite |

---

## 5. Held-Out Benchmark Results (100 Scenarios: Seeds `2000..2099`)

Evaluated under Phase 3 difficulty (`curriculum_ep = 225`, `collision_v2_substeps`), comparing `Random`, `Heuristic`, and `MLP-SAC` (`checkpoints/final_simple_seed42`, trained 500 episodes on seed `42`; validation selection on `VAL_SEEDS = [500..504]`):

| Policy | Mission Success (Wilson 95% CI) | Target Coverage | Avg Reward (95% CI) | Total Collisions | Collision-Free (Wilson 95% CI) | Remaining Energy |
|---|---:|---:|---:|---:|---:|---:|
| **Random** | 79.0% [70.0%, 85.8%] (79/100) | 92.0% (std 16.5%) | -1.69 [-2.04, -1.33] | 17.77 (std 4.35) | 0.0% [0.0%, 3.7%] | 0.859 |
| **Heuristic** | **97.0% [91.5%, 99.0%]** (97/100) | **99.0%** (std 5.7%) | 1.45 [1.08, 1.82] | 30.08 (std 9.91) | 0.0% [0.0%, 3.7%] | 0.854 |
| **MLP-SAC** | 56.0% [46.2%, 65.3%] (56/100) | 80.3% (std 26.0%) | **6.81 [5.79, 7.94]** | **4.63 (std 10.71)** | **34.0% [25.5%, 43.7%]** | **0.954** |

- **Honest Trade-Off:** `Heuristic` achieves higher raw mission success (`97%` vs `56%`) and target coverage (`99.0%` vs `80.3%`) by rushing directly toward assigned targets, at the cost of **`30.08` collisions/episode** and `0%` collision-free runs. `MLP-SAC` learns strong collision avoidance and energy conservation (`4.63` collisions/episode, `34.0%` collision-free, `0.954` remaining energy).
- *Note on preliminary experimental screening:* Experimental representation modules (`MetaAdapter`, `SwarmGNN`, `MissionTransformer`, `FusionEncoder`) were evaluated in a preliminary 50-episode CPU screening run (Curriculum Phase 0 only, `n=10` validation scenarios) and deferred prior to production release; see [ARCHITECTURE_DECISION.md](docs/ARCHITECTURE_DECISION.md).

---

## 6. Testing, CI & Known Limitations

- **Tests & Lint:** `python -m pytest -v` (36 tests covering physics, tunnelling, planner integration, SAC updates, atomic checkpoints, corruption rejection, Wilson CI, and dashboards), `compileall`, and `ruff check` run on GitHub Actions (`.github/workflows/ci.yml`, Python `3.11` & `3.13`).
- **Known Limitations:** 2D point-mass kinematics without wind/drag; fixed `NUM_DRONES = 6`; single 500-episode training seed (`42`) in the shipped baseline; reactive collision resolution does not guarantee 100% collision-free flight.

---

## 7. Project Structure & Documentation

```text
drone-swarm/
├── core/drone.py                  # 2D point-mass kinematics & 20-D observation
├── env/swarm_env.py               # 6-drone arena, 14-substep collisions, curriculum, reward
├── ml/
│   ├── marl/{actor,critic}.py     # Shared SACActorNet & twin SACCriticNet
│   └── planner/                   # MissionPlanner & TaskCoordinationEngine
├── training/trainer.py            # Shared MLP-SAC training, validation & resume loop
├── evaluation/{policies,benchmark}.py  # Fair Random / Heuristic / SAC evaluation
├── utils/{config,checkpoints,replay_buffer}.py
├── visualization/                 # Mission Control & Training Dashboards
├── scripts/                       # setup.ps1, train_final.ps1, evaluate_final.ps1, run_demo.ps1
├── tests/                         # Automated unit, physics, integration & reliability tests
└── docs/                          # Canonical learning, interview, decision & audit docs
```

- [Learning Guide](docs/LEARNING_GUIDE.md) — Complete beginner-to-code walkthrough (26 topics + glossary + trace)
- [Interview Q&A Handbook](docs/INTERVIEW_QA.md) — 60s/2min intros + 85 grounded interview questions
- [Interview Mastery Plan](docs/INTERVIEW_MASTERY_PLAN.md) — 7-day structured study plan
- [Architecture Decision](docs/ARCHITECTURE_DECISION.md) — Evidence-based `mlp_sac_v1` selection & screening archive
- [Experiment Results Guide](docs/EXPERIMENT_RESULTS_GUIDE.md) — How to interpret metrics & Wilson/bootstrap CIs
- [Final Release Audit](docs/FINAL_RELEASE_AUDIT.md) — Independent clean-clone verification report
