# DroneOps AI — 7-Day Interview Mastery Plan

By the end of 7 days, you will be able to draw the architecture from memory, trace a drone through the SAC loop, navigate every file, and defend all benchmarks and trade-offs honestly.

---

## Day 1 — Problem, Simulator & Physics (`core/drone.py`, `env/swarm_env.py`)
- **Study:** 2D point-mass kinematics, `14`-substep collision resolution, `DRONE_RADIUS=0.35`, `OBSTACLE_BODY_RADIUS=1.0`, 4-phase curriculum (`0 / 75 / 150 / 225`).
- **Read:** [core/drone.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/core/drone.py), [env/swarm_env.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/env/swarm_env.py).
- **Exercise:** Draw the `[-12, 12]²` arena with an obstacle and show why `dt_frac = 1/14` prevents tunnelling (`0.606 < 0.70`).
- **5 Aloud Questions:** (1) Why 14 substeps? (2) What happens when energy hits 0? (3) How is a target attributed when two drones arrive together? (4) What changes in Curriculum Phases 0–3? (5) Difference between `terminated` and `truncated`?
- **Revision:** Physics is deterministic per seed and prevents tunnelling via substeps + contact deduplication.

## Day 2 — 20-D Observation & Mission Planner (`ml/planner/`)
- **Study:** 20-D goal-conditioned observation layout, `SEARCH → RESCUE → RETURN → IDLE`, `MultiCriteriaAllocator`.
- **Read:** [ml/planner/mission_planner.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/planner/mission_planner.py), [ml/planner/coordination_engine.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/planner/coordination_engine.py).
- **Exercise:** Write down all 20 indices of `Drone.state()` from memory and verify against `core/drone.py`.
- **5 Aloud Questions:** (1) What does `goal_valid` mean? (2) When does `RETURN` trigger? (3) How does failure reassignment work? (4) Why separate planner from Actor? (5) What do dead drones observe?
- **Revision:** Planner decides *what* target to pursue; SAC decides *how* to fly.

## Day 3 — Shared SAC Actor & Twin Critics (`ml/marl/`)
- **Study:** Parameter sharing, tanh-squashed Gaussian + Jacobian correction, Twin Q (`min(Q1, Q2)`), `q1_only`.
- **Read:** [ml/marl/actor.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/marl/actor.py), [ml/marl/critic.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/marl/critic.py).
- **Exercise:** Trace tensor shapes from `(256, 6, 20)` → `(1536, 20)` → `(1536, 2)` and `(1536, 22)` → `(1536, 1)`.
- **5 Aloud Questions:** (1) Why share one Actor across 6 drones? (2) Why `tanh` + log-det-Jacobian? (3) Why two Critics? (4) Why `q1_only` in Actor loss? (5) Why clamp `log_std` to `[-5, 2]`?
- **Revision:** Shared `SACActorNet(20, 2)` + twin `SACCriticNet(20, 2)` cut overestimation bias.

## Day 4 — Training Loop, Replay Buffer & Auto-Alpha (`training/trainer.py`)
- **Study:** `ReplayBuffer(200000)`, `WARMUP_STEPS=1000`, `UPDATE_EVERY=4, UPDATES_PER_STEP=2`, Bellman target, Polyak `tau=0.005`, `alpha_min=0.05`.
- **Read:** [training/trainer.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/training/trainer.py), [utils/replay_buffer.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/utils/replay_buffer.py).
- **Exercise:** Explain one `_update()` call step-by-step on a whiteboard without looking at the file.
- **5 Aloud Questions:** (1) Why `REWARD_SCALE=5.0`? (2) What does `(1 - d)` do in the Bellman target? (3) Why `critic_target`? (4) What does `alpha` control? (5) Why clip gradients at `1.0`?
- **Revision:** Off-policy SAC updates Critics, Actor, `log_alpha`, and Polyak targets every 4 steps.

## Day 5 — Checkpoints, Reliability & CI (`utils/checkpoints.py`, `.github/workflows/ci.yml`)
- **Study:** Atomic `.tmp` + `os.replace()`, `version=4` metadata validation, `latest/` resume, GitHub Actions CI.
- **Read:** [utils/checkpoints.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/utils/checkpoints.py), [.github/workflows/ci.yml](file:///c:/Users/Lenovo/Desktop/drone-swarm/.github/workflows/ci.yml).
- **Exercise:** Run `python -m pytest -v` and inspect one test in `tests/test_mlp_reliability.py`.
- **5 Aloud Questions:** (1) How do atomic saves prevent corrupt checkpoints? (2) What does `metadata.json` check? (3) What is saved in `latest/`? (4) Why separate `VAL_SEEDS` and test seeds? (5) What does CI verify?
- **Revision:** Versioned atomic checkpoints + 36 automated tests keep the system reliable.

## Day 6 — Benchmarks, Trade-Offs & Architecture Decision (`evaluation/`, `docs/ARCHITECTURE_DECISION.md`)
- **Study:** 100-scenario held-out results (`2000..2099`), Wilson 95% CI, Heuristic vs MLP-SAC trade-off, why experimental GNN/Transformer were retired.
- **Read:** [evaluation/benchmark.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/evaluation/benchmark.py), [docs/ARCHITECTURE_DECISION.md](file:///c:/Users/Lenovo/Desktop/drone-swarm/docs/ARCHITECTURE_DECISION.md).
- **Exercise:** Explain the `97%` vs `56%` success / `30.08` vs `4.63` collisions table aloud in 45 seconds.
- **5 Aloud Questions:** (1) Why is Heuristic higher on coverage? (2) Why is SAC safer? (3) Why Wilson 95% CI? (4) Why retire GNN/Transformer from production? (5) What data-leakage bug was fixed?
- **Revision:** Honest engineering means choosing the simplest verified model (`mlp_sac_v1`) over unverified complexity.

## Day 7 — Full Whiteboard Mock Interview
- **Exercise:** Deliver the 60-second intro, draw `docs/assets/architecture.png` from memory, and answer 15 random questions from `docs/INTERVIEW_QA.md` aloud.
- **Checklist:** Verify all 9 mastery goals: whiteboard diagram, SAC intuition, env step, 1-drone trace, file navigation, real bug story (`14`-substep tunnelling or data-leakage fix), honest benchmarks, simplification rationale, and simulator limitations.
