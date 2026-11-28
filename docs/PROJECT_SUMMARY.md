# DroneOps AI — Project Summary

## Overview
**DroneOps AI** is a pure-Python/PyTorch multi-agent reinforcement learning (MARL) simulation and evaluation platform in which six autonomous 2D drones share a goal-conditioned Soft Actor-Critic (SAC) policy to cover mission targets, avoid obstacle and inter-drone collisions, conserve battery energy, and return to base under random teammate failures.

## Final Architecture
- **Environment (`env/swarm_env.py`, `core/drone.py`)**: Substepped (`PHYSICS_SUBSTEPS = 14`) 2D circular kinematics (`DRONE_RADIUS = 0.35`, `OBSTACLE_BODY_RADIUS = 1.0`, `WORLD_BOUND = 12.0`), binomial failure injection, fair closest-drone target attribution, and `RETURN` home-waypoint conditioning.
- **Planner (`ml/planner/`)**: `MissionPlanner` + `TaskCoordinationEngine` (`SEARCH → RESCUE → RETURN`), preventing task reallocation during `RETURN`/`IDLE` and feeding `goal_dist`, `goal_dir`, and `goal_valid` into the 20-dim observation.
- **Learning Stack (`training/trainer.py`, `ml/`)**: Shared `SACActorNet` (2D tanh-Gaussian) and `SACCriticNet` (twin Q-networks) with critic-driven masked `MetaAdapter`, `SwarmGNN`, and `MissionTransformer` (`FUSED_DIM = 148`), Polyak target encoders, `(1+8)` elitist `EvolutionEngine` on fixed `EVO_SEEDS`, and resumable `latest/` + validation-selected (`VAL_SEEDS`) checkpointing.
- **Evaluation & CI (`evaluate.py`, `evaluation/`, `.github/workflows/ci.yml`)**: Fair 30-seed held-out benchmarking (`Random` vs `Heuristic` vs `SAC`) with Wilson 95% intervals for binary rates, CSV/JSON/Markdown/PNG reporting, `pytest` suite, and GitHub Actions CI.

## Technologies Used
Python 3.13, PyTorch, NumPy, Matplotlib, PySide6, PyQtGraph, pytest, GitHub Actions.

## Key Engineering Challenges & Decisions
1. **High-Speed Collision Tunnelling**: Replaced single-step overlap checks with 14 physics substeps per environment step so maximum relative displacement per substep (`~0.606`) stays strictly below `2 * DRONE_RADIUS = 0.70`.
2. **Encoder–Actor Consistency**: Replaced single-episode actor-only best-weight saving with validation-selected joint snapshots (`actor + critic + meta + gnn + trans`) and full resumable training checkpoints (`latest/` with optimizers, RNG states, and replay buffer).
3. **Fair Target Attribution & Statistical Rigour**: Resolved simultaneous target-reach bias via closest-drone tie-breaking and implemented asymmetric Wilson 95% confidence intervals for binary success/collision-free rates.

## Measured Results (30 Held-Out Seeds `1000..1029`, Phase 3, `collision_v2_substeps`)
- **Random**: `80.0% [62.7%, 90.5%]` success, `91.1%` coverage, `12.60` obstacle collisions, `4.70` drone collisions.
- **Heuristic (Goal-Conditioned)**: `93.3% [78.7%, 98.2%]` success, `97.8%` coverage, `10.40` obstacle collisions, `17.60` drone collisions.
- **SAC Full Rep (25-ep checkpoint, `seed 42`)**: `40.0% [24.6%, 57.7%]` success, `66.7%` coverage, `3.67` obstacle collisions, `1.33` drone collisions, `6.7%` collision-free.
- **SAC Ablation No-Rep (25-ep checkpoint, `seed 42`)**: `43.3% [27.4%, 60.8%]` success, `74.4%` coverage, `5.37` obstacle collisions, `1.93` drone collisions, `0.0%` collision-free.

## Tests & CI Status
- **Automated Tests**: 35 unit, physics, planner, checkpoint, and integration tests (`pytest`) + bytecode compilation (`compileall`) + GitHub Actions CI (`.github/workflows/ci.yml`).
- **Limitations**: Full 500-episode CPU training takes ~2 hours per seed and was checkpointed at episode 25 (`checkpoints/seed42/latest`) for resumable completion; collision physics is reactive rather than predictive.

## Resume Bullet Options
- Engineered a 6-agent goal-conditioned Soft Actor-Critic (SAC) swarm simulation in PyTorch with masked FiLM, GNN, and Transformer representations, reducing actor–encoder desync via joint validation-selected checkpointing and resumable replay-buffer state.
- Implemented substepped 2D rigid-kinematics collision physics (`PHYSICS_SUBSTEPS = 14`), contact-deduplicated penalties, and phase-guarded `MissionPlanner` task reallocation (`SEARCH → RESCUE → RETURN`).
- Built a reproducible 30-seed benchmarking pipeline (`evaluate.py`) with Wilson 95% confidence intervals, controlled representation ablation, 35 automated `pytest` tests, and GitHub Actions CI.
