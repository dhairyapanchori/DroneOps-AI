# DroneOps AI — Interview Quick Revision

## 1. Whiteboard Flow
```text
SwarmEnv ──► MissionPlanner (assigns target or HOME)
                │
                ▼
       20-d Drone Observation
                │
                ▼
     Shared SAC Actor MLP (20→256→256→128→2)
                │
                ▼
      2D Acceleration ∈ [-1, 1]²
                │
                ▼
  14-Substep Collision-Aware 2D Physics
                │
                ▼
  Replay Buffer ──► Twin Critics & Actor Update
```

## 2. Key Numbers to Remember
- **Swarm:** `6` drones, `20-d` observation, `2-d` continuous action (`[-1, 1]²`)
- **Arena:** `[-12, 12]²`, `DRONE_RADIUS = 0.35`, `OBSTACLE_BODY_RADIUS = 1.0`, `OBSTACLE_RADIUS = 2.0`
- **Substeps:** `14` per step (`max rel disp ~0.606 < 2 * 0.35 = 0.70`)
- **SAC:** `LR = 3e-4`, `GAMMA = 0.99`, `TAU = 0.005`, `BATCH = 256`, `BUFFER = 200k`, `TARGET_ENTROPY = -2.0`
- **Seeds:** Train `42`, Validation `500..504`, Held-out Evaluation `2000..2029` (30 episodes)

## 3. Core Decisions (1-Liner Answers)
- **Why simplified MLP instead of GNN/Transformer?** Faster CPU training, simpler to debug/explain, zero unverified overhead.
- **Why goal-conditioned obs?** Planner decides *what* target to pursue; SAC decides *how* to fly there safely.
- **Why Twin Critics?** `min(Q1, Q2)` curbs Q-value overestimation.
- **Why separate `terminated` vs `truncated`?** Dead drones stop bootstrapping; `t=150` time limits keep bootstrapping.
- **Why Wilson 95% CI?** Binary success/collision-free rates stay bounded in `[0, 1]` even near `0%` or `100%`.

## 4. Commands
```powershell
.\scripts\setup.ps1
.\scripts\train_final.ps1
.\scripts\evaluate_final.ps1
.\scripts\run_demo.ps1
python -m pytest -v
```
