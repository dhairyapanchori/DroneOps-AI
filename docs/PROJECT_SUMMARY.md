# DroneOps AI — Project Summary

## Project Description
**DroneOps AI** is a reproducible 2D multi-agent reinforcement learning (MARL) simulation and benchmarking platform in which six drones coordinate via a goal-conditioned Soft Actor-Critic (SAC) MLP policy to reach mission targets, avoid solid obstacles and inter-drone collisions, conserve battery energy, and return to base under random teammate failures.

## Core Architecture
- **Goal-Conditioned Control**: `MissionPlanner` + `TaskCoordinationEngine` (`SEARCH → RESCUE → RETURN`) assigns one drone per unfinished target (or `HOME = [0, 0]` in `RETURN`) and embeds `goal_dist`, `goal_dir`, and `goal_valid` into each drone's 20-dim observation.
- **Shared-Policy SAC**: One `SACActorNet` (`20 → 256 → 256 → 128 → 2`) and twin `SACCriticNet`s (`22 → 256 → 256 → 1`) with automatic entropy tuning (`alpha`) and Polyak target updates.
- **Substepped Collision Physics (`collision_v2_substeps`)**: `PHYSICS_SUBSTEPS = 14` prevents high-speed tunnelling, resolves obstacle/drone overlaps and velocity impulses symmetrically, and deduplicates sustained contacts.

## Actual Training Configuration
- `500` episodes, `seed = 42`, normal 4-phase curriculum (`0 / 75 / 150 / 225`), CPU (`torch 2.15.0+cpu`), validation selection on `VAL_SEEDS = [500..504]`, resumable `latest/` checkpoints every 25 episodes.

## Actual 30-Seed Held-Out Results (`seeds 2000..2029`, Phase 3)
- **Random**: `80.0%` success `[62.7%, 90.5%]`, `92.2%` coverage, `12.27` obstacle collisions, `5.10` drone collisions, `0.0%` collision-free, `1.7%` return rate, `0.888` energy.
- **Heuristic (Goal-Conditioned)**: `100.0%` success `[88.6%, 100.0%]`, `100.0%` coverage, `11.37` obstacle collisions, `18.83` drone collisions, `0.0%` collision-free, `20.0%` return rate, `0.879` energy.
- **SAC (500 eps, seed 42)**: `66.7%` success `[48.8%, 80.8%]`, `86.7%` coverage, **`0.90` obstacle collisions**, `6.43` drone collisions, **`26.7%` collision-free**, **`38.7%` return rate**, **`0.984` energy**, **`+6.47` reward**.

## Engineering Challenges Solved
1. **Architecture Simplification**: Removed GNN/Transformer/MetaAdapter/Evolution layers from the default pipeline, cutting CPU training time ~3× while keeping full testability and interview explainability.
2. **High-Speed Collision Tunnelling**: Added 14-substep movement resolution (`max rel disp ~0.606 < 2 * DRONE_RADIUS = 0.70`) and contact deduplication.
3. **Checkpoint & Reward Correctness**: Replaced single-episode actor-only restores with validation-selected joint snapshots, resumable replay-buffer state, fair closest-drone target attribution, and asymmetric Wilson 95% intervals.

## Test Coverage & CI Status
- **34 / 34** `pytest` tests passing in `.venv`, `ruff` lint passing, `compileall` passing, and GitHub Actions CI configured in `.github/workflows/ci.yml`.

## Known Limitations
- 2D kinematics without wind/drag, fixed 6-drone swarm size, reactive collision resolution, and single-seed 500-episode SAC run.

## Resume Bullet Variations
- **ML/RL Focus**: Engineered a 6-agent goal-conditioned Soft Actor-Critic (SAC) swarm simulation in PyTorch with 4-phase curriculum learning and resumable replay-buffer checkpointing, reducing obstacle collisions by >12× (`0.90` vs `11.37`/ep) and improving return-home rate (`38.7%` vs `20.0%`) over a rule-based heuristic across 30 held-out scenarios.
- **Systems & Physics Focus**: Built a substepped 2D multi-drone physics engine (`PHYSICS_SUBSTEPS = 14`) preventing high-speed collision tunnelling, with deterministic task reallocation (`SEARCH → RESCUE → RETURN`), Wilson 95% statistical benchmarking, and 34 automated `pytest` tests.
- **Full-Stack AI Focus**: Designed and delivered DroneOps AI end-to-end—from continuous-control SAC training and PySide6/PyQtGraph telemetry dashboards to reproducible PowerShell setup scripts, Ruff linting, and GitHub Actions CI.
