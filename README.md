# DroneOps AI

**Cooperative Multi-Agent Reinforcement Learning for 2D Autonomous Drone Swarm Coordination**

*Shared-Policy Soft Actor-Critic (SAC) · Goal-Conditioned Mission Planning · Substepped Collision Physics · 4-Phase Curriculum · Reproducible Benchmarking*

---

## 1. Project Purpose

**DroneOps AI** is a pure-Python/PyTorch simulation and benchmarking platform where **six 2D drones** learn to coordinate:
- Reach mission targets without crowding the same objective.
- Avoid solid obstacles and inter-drone collisions.
- Conserve battery energy and adapt when teammates fail.
- Return to base (`[0, 0]`) once objectives are complete or battery is low.

---

## 2. Simplified Final Architecture

```mermaid
flowchart TD
    ENV["SwarmEnv (6 Drones, Collision-Aware 2D Arena)"] -->|"updates objectives & failures"| PLANNER["MissionPlanner + TaskCoordinationEngine"]
    PLANNER -->|"assigned target_id (or HOME in RETURN)"| OBS["20-dim Goal-Conditioned Observation"]
    OBS --> ACTOR["Shared SAC Actor MLP (20 → 256 → 256 → 128 → 2)"]
    ACTOR -->|"2D acceleration (ax, ay) ∈ [-1, 1]²"| ENV
    ENV -->|"reward, next_obs, terminated"| BUF["Replay Buffer (200k)"]
    BUF -->|"mini-batch (256)"| CRITIC["Twin SAC Critics + Target Critics + Actor Update"]
```

- **Why a simplified MLP SAC?** All 6 homogeneous drones share one `SACActorNet` (`20 → 256 → 256 → 128 → 2`) and twin `SACCriticNet`s (`20+2 → 256 → 256 → 1`). Removing experimental representation layers (GNN/Transformer/MetaAdapter/Evolution) cut CPU training time ~3× (~4s/episode) and makes every step transparent and easy to explain.

---

## 3. Tech Stack

- **Python 3.13** (3.10+ compatible) · **PyTorch** · **NumPy** · **Matplotlib** · **PySide6 + PyQtGraph** · **tqdm** · **pytest** · **Ruff**

---

## 4. Environment, Observations & Physics

- **Arena & Substepped Collisions (`collision_v2_substeps`)**: `[-12, 12]²` world (`WORLD_BOUND = 12.0`). Each `env.step()` runs **`PHYSICS_SUBSTEPS = 14`** substeps (`max relative displacement/substep ~0.606 < 2 * DRONE_RADIUS = 0.70`) to prevent high-speed tunnelling through obstacles (`OBSTACLE_BODY_RADIUS = 1.0`) or other drones (`DRONE_RADIUS = 0.35`).
- **Soft Proximity vs. Physical Contact**: Entering `OBSTACLE_RADIUS = 2.0` adds a linear proximity penalty (`near_obstacle_steps`). Geometric contact (`< 1.35` for obstacles, `< 0.70` for drones) resolves overlap, reflects normal velocity, and applies discrete penalties once per new contact.
- **Observation Space (`STATE_DIM = 20`)**: `[pos(2), vel(2), energy(1), alive(1), neighbor_dists(5), nearest_neighbor_dir(2), nearest_obs_dist(1), goal_dist(1), goal_dir(2), obs_dir(2), goal_valid(1)]`.
- **Action Space (`ACTION_DIM = 2`)**: Continuous 2D acceleration `(ax, ay) ∈ [-1, 1]²`.

---

## 5. Mission Planning, `RETURN` & Reward

- **Mission Planner (`ml/planner/`)**: `MissionPlanner` + `TaskCoordinationEngine` (`MultiCriteriaAllocator`) assigns one drone per unfinished target (`SEARCH` / `RESCUE`), requeues tasks if an assigned drone fails, and freezes allocations while switching every alive drone's goal to `HOME_POS = [0, 0]` during `RETURN`.
- **Reward (`env/swarm_env.py`)**: Objective completion (`+2.0` once per target to the closest reaching drone) + goal progress (`+0.3 / (1 + dist_goal)`) + return-home progress (`+0.3 / (1 + dist_home)` and `+1.0` arrival bonus within `HOME_RADIUS = 2.0`) − obstacle proximity/collision penalties − energy usage penalty (`0.05 * step_energy_used`), clipped to `[-3.0, 8.0]`.

---

## 6. Installation & One-Command Scripts

```powershell
git clone https://github.com/dhairyapanchori/DroneOps-AI
cd DroneOps-AI
.\scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
```

| Task | Command |
|---|---|
| **Train (500 episodes, seed 42, headless)** | `.\scripts\train_final.ps1` |
| **Evaluate (30 held-out seeds `2000..2029`)** | `.\scripts\evaluate_final.ps1` |
| **Launch Mission Control Demo** | `.\scripts\run_demo.ps1` |
| **Run Test Suite** | `python -m pytest -v` |

---

## 7. Final Training & 30-Seed Benchmark Results

- **Training Configuration**: `500` episodes, `seed = 42`, normal 4-phase curriculum (`0 / 75 / 150 / 225`), CPU (`torch 2.15.0+cpu`), checkpoint saved to `checkpoints/final_simple_seed42/` (validation best snapshot at episode 475 on `VAL_SEEDS = [500..504]`: `80%` success, `93%` coverage).
- **Held-Out Evaluation (`30` scenarios, `seeds 2000..2029`, Phase 3 difficulty, `collision_v2_substeps`)**:

| Policy | Success Rate (95% Wilson CI) | Target Coverage | Avg Reward | Obstacle Collisions | Drone Collisions | Collision-Free Ep | Return Rate | Remaining Energy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random** | 80.0% [62.7%, 90.5%] | 92.2% ± 6.0% | -1.88 ± 0.50 | 12.27 ± 1.45 | 5.10 ± 0.97 | 0.0% [0.0%, 11.3%] | 1.7% | 0.888 ± 0.002 |
| **Heuristic (Goal-Conditioned)** | **100.0% [88.6%, 100.0%]** | **100.0% ± 0.0%** | 1.47 ± 0.55 | 11.37 ± 1.89 | 18.83 ± 2.76 | 0.0% [0.0%, 11.3%] | 20.0% | 0.879 ± 0.006 |
| **SAC (500 eps, seed 42)** | 66.7% [48.8%, 80.8%] | 86.7% ± 7.4% | **6.47 ± 1.77** | **0.90 ± 0.43** | 6.43 ± 4.06 | **26.7% [14.2%, 44.5%]** | **38.7%** | **0.984 ± 0.001** |

- **Honest Interpretation**:
  - **SAC learned clear safety, return-home, and energy-efficiency behaviour**: `0.90` obstacle collisions/ep (>12× safer than Heuristic's `11.37`), `26.7%` collision-free episodes (`0.0%` for Random/Heuristic), `38.7%` return-home rate (nearly 2× Heuristic), and `0.984` remaining energy.
  - **Heuristic still leads in raw target completion** (`100.0%` vs `66.7%`) because its deterministic rule-based attraction rushes straight into targets — at the cost of `11.37` obstacle collisions and `18.83` drone-drone collisions per episode.

---

## 8. Testing, CI & Documentation

- **Automated Tests**: `python -m pytest -v` passes **34 / 34** tests across physics, tunnelling, planner integration, SAC updates, resumable checkpoints, Wilson CI, and dashboards.
- **GitHub Actions CI** (`.github/workflows/ci.yml`): Runs bytecode compilation (`compileall`), Ruff lint (`ruff check`), and `pytest` on every push/PR to `main`.
- **Interview & Summary Docs**:
  - [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)
  - [docs/INTERVIEW_QUICK_REVISION.md](docs/INTERVIEW_QUICK_REVISION.md)
  - [docs/PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md)

---

## 9. Known Limitations

- 2D point-mass kinematics without aerodynamic drag or wind disturbances.
- Fixed swarm size (`NUM_DRONES = 6`).
- Reactive physical collision resolution (does not guarantee collision-free flight).
- Single-seed 500-episode SAC run on CPU (~33 minutes); multi-seed training can be run with `python main.py --seed <S>`.
