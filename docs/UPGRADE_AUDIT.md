# DroneOps AI — Baseline Audit & Upgrade Plan

**Baseline Commit:** `f93825e` (`main`)
**Upgrade Branch:** `feature/representation-fusion`
**Audit Date:** 2026-12-04

---

## 1. Environment & Baseline Verification

| Item | Observed Value |
|---|---|
| **OS** | `Windows-11-10.0.26300-SP0` |
| **Python** | `3.13.3` (`.venv\Scripts\python.exe`) |
| **PyTorch** | `2.15.0+cpu` (`CUDA: False`) |
| **NumPy** | `2.5.5` |
| **Test Suite** | `34 passed` in `60.26s` (`python -m pytest -v`) |
| **Ruff Lint** | `All checks passed!` |
| **Bytecode Check** | `compileall` exit code `0` |
| **GitHub Actions CI** | Run `46135742506` (`main`) — `completed / success` (`1m59s`) |

---

## 2. Repository Map & Important Source Files

- [utils/config.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/utils/config.py): Central dimensions (`NUM_DRONES=6`, `STATE_DIM=20`, `ACTION_DIM=2`), SAC hyperparameters, physics radii/substeps, and validation seeds.
- [core/drone.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/core/drone.py): 2D circular point-mass (`DRONE_RADIUS=0.35`), substep kinematics (`step_substep`), boundary clamping, energy drain, and 20-dim goal-conditioned observation (`Drone.state`).
- [env/swarm_env.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/env/swarm_env.py): 6-drone arena (`WORLD_BOUND=12.0`), 4-phase curriculum, `PHYSICS_SUBSTEPS=14` collision resolution, fair closest-drone target attribution, `RETURN` home-goal conditioning, and `episode_metrics()`.
- [ml/planner/mission_planner.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/planner/mission_planner.py) & [ml/planner/coordination_engine.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/planner/coordination_engine.py): `SEARCH → RESCUE → RETURN` phase machine, `MultiCriteriaAllocator`, failure requeuing, and phase-guarded allocation.
- [ml/marl/actor.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/marl/actor.py) & [ml/marl/critic.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/marl/critic.py): Shared `SACActorNet` (`20 → 256 → 256 → 128 → 2`) and twin `SACCriticNet`s (`22 → 256 → 256 → 1`).
- [training/trainer.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/training/trainer.py) & [main.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/main.py): Headless/dashboard SAC training, `VAL_SEEDS=[500..504]` snapshot selection, and resumable `latest/` checkpoints.
- [utils/checkpoints.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/utils/checkpoints.py): `version=4` metadata validation (`model_arch="mlp_sac_v1"`, `obs_schema_version="goal_conditioned_v1"`, `physics_version="collision_v2_substeps"`).
- [evaluation/policies.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/evaluation/policies.py), [evaluation/benchmark.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/evaluation/benchmark.py), [evaluate.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/evaluate.py): Fair multi-policy evaluation (`Random`, `Heuristic`, `SAC`) with Wilson 95% intervals and CSV/JSON/Markdown/PNG outputs.

---

## 3. Current Baseline Architecture & Dimensions

- **Observation (`STATE_DIM = 20`)**: `[pos(2), vel(2), energy(1), alive(1), neighbor_dists(5), nearest_neighbor_dir(2), nearest_obs_dist(1), goal_dist(1), goal_dir(2), obs_dir(2), goal_valid(1)]`.
- **Action (`ACTION_DIM = 2`)**: `(ax, ay) ∈ [-1, 1]²`.
- **Baseline Actor (`SACActorNet`)**: `20 → 256 → 256 → 128 → 2` (tanh-squashed Gaussian).
- **Baseline Twin Critics (`SACCriticNet`)**: `(20 + 2) = 22 → 256 → 256 → 1` (each head).

---

## 4. Existing Baseline Results (`checkpoints/final_simple_seed42/`, 500 eps, `seeds 2000..2029`)

Historical baseline artifacts in `reports/final_benchmark/` (from commit `f93825e`) recorded:
- **Random**: `80.0% [62.7%, 90.5%]` success, `92.2%` coverage, `12.27` obstacle collisions, `5.10` drone collisions, `0.0%` collision-free, `0.888` energy.
- **Heuristic (Goal-Conditioned)**: `100.0% [88.6%, 100.0%]` success, `100.0%` coverage, `11.37` obstacle collisions, `18.83` drone collisions, `0.0%` collision-free, `0.879` energy.
- **MLP-SAC (500 eps, seed 42)**: `66.7% [48.8%, 80.8%]` success, `86.7%` coverage, `0.90` obstacle collisions, `6.43` drone collisions, `26.7%` collision-free, `0.984` energy, `+6.47` reward.

---

## 5. Known Limitations & Technical Risks

1. **Local-only perception**: The MLP Actor sees only the nearest neighbour direction and 5 sorted neighbour distances, without structured permutation-equivariant message passing or self-attention across the swarm.
2. **Single-seed baseline**: Only seed `42` was trained to 500 episodes; multi-seed variance is not yet measured.
3. **CPU runtime cost**: Adding `SwarmGNN` and `MissionTransformer` increases forward/backward pass cost during batched `BATCH=256` updates (~3× slower on CPU).
4. **Actor/Critic gradient coupling risk**: If shared encoders are updated by both Actor and Critic losses, Q-targets can become non-stationary; Critic-driven encoder training with Polyak-averaged target encoders and detached Actor inputs mitigates this.

---

## 6. Proposed Upgrade Plan (Target Specification — Not Yet Implemented)

1. Introduce `MetaAdapter` (`20 → 20`), `SwarmGNN` (`20 → 64`), and `MissionTransformer` (`20 → 64`) with explicit alive-drone masking (`obs[..., 5] > 0.5`).
2. Concatenate into a **148-dim** fused representation (`20 + 64 + 64`).
3. Update `SACActorNet` input to `148` (`148 → 256 → 256 → 128 → 2`) and `SACCriticNet` input to `150` (`148 + 2`).
4. Train encoders end-to-end via the Critic loss with Polyak-averaged target encoders and detached Actor inputs, preserving `version=4+` checkpoint validation so MLP-SAC and fused-SAC checkpoints are never mixed silently.
