# DroneOps AI — Learning Phase 1 (Beginner's Guide)

Welcome! This guide explains how the current **MLP-SAC baseline** works in plain language before we upgrade it with `MetaAdapter`, `SwarmGNN`, and `MissionTransformer`.

---

## 1. What DroneOps-AI Actually Does
Six simulated drones fly inside a 2D square room (`[-12, 12] × [-12, 12]`). Their job is to reach mission targets (like delivery drop-off points or rescue beacons), avoid solid obstacles, avoid crashing into each other, save battery, and fly back to base `(0, 0)` when done.

## 2. How Six Drones Interact
Think of six delivery couriers in a warehouse:
- Every drone is a circle of radius `0.35`.
- If two drones bump into each other, both bounce apart and lose points.
- If a drone's battery hits zero—or it fails at the start of a mission—it stays offline, and the remaining drones must cover its targets.

## 3. What an Observation Is
An **observation** is what one drone "sees" at a single moment—like a dashboard of 20 numbers on its onboard computer. It does **not** see the entire map from above; it only sees local sensors and its current assigned goal.

## 4. The 20 Observation Values
Every drone receives a vector of `20` numbers normalized roughly to `[-1, 1]` or `[0, 1]`:
- `0..1`: My `(x, y)` position.
- `2..3`: My `(vx, vy)` velocity.
- `4`: My remaining battery (`1.0` = full, `0.0` = empty).
- `5`: Am I alive? (`1.0` = yes, `0.0` = dead).
- `6..10`: Distances to my 5 teammates (sorted nearest first; `1.0` if a teammate is dead).
- `11..12`: Direction arrow `(dx, dy)` pointing toward my nearest alive teammate.
- `13`: Distance to the nearest obstacle.
- `14`: Distance to my **assigned goal** (target or home base).
- `15..16`: Direction arrow `(dx, dy)` pointing toward my **assigned goal**.
- `17..18`: Direction arrow `(dx, dy)` pointing toward the nearest obstacle.
- `19`: Is my goal valid? (`1.0` = yes, `0.0` = no goal assigned right now).

## 5. What Continuous Actions Mean
Each drone outputs **2 continuous numbers** `(ax, ay)` between `-1` and `+1`—like pushing a joystick in X and Y to accelerate left/right and up/down. Because the actions are continuous (not just "up/down/left/right" buttons), drones can steer smoothly at any angle and speed.

## 6. How SAC Works at a High Level
**Soft Actor-Critic (SAC)** learns by trial and error stored in a memory bank (**Replay Buffer**). Unlike algorithms that only maximize reward, SAC maximizes **Reward + Entropy (controlled randomness)** so drones keep exploring smooth paths instead of getting stuck in one bad habit.

## 7. What the Actor and Twin Critics Do
- **The Actor** (`20 → 256 → 256 → 128 → 2`) is the **pilot**: it reads the 20-number observation and outputs the 2D acceleration.
- **The Twin Critics** (`22 → 256 → 256 → 1` each) are **two independent coaches**: each reads `(observation + action)` and predicts how much total future reward that action will earn. Taking the *minimum* of the two coaches prevents over-optimistic mistakes.

## 8. How `MissionPlanner` and `TaskCoordinationEngine` Work
- The **Planner** is the **air-traffic controller**:
  - In `SEARCH` / `RESCUE`, it assigns one drone per unfinished target (so all 6 drones don't crowd the same spot).
  - If a drone dies mid-mission, it automatically reassigns that target to a healthy teammate.
  - Once all targets are reached (or swarm battery is low), it switches to `RETURN`, stops assigning new targets, and sets every alive drone's goal to home `(0, 0)`.

## 9. What Happens During One Environment Step
1. Planner tells each drone its current goal (`20-d` observation).
2. The shared Actor picks `(ax, ay)` for each alive drone.
3. `SwarmEnv` runs **14 tiny physics substeps** so fast drones can't teleport through obstacles or teammates, resolving bounces and wall collisions.
4. `SwarmEnv` awards target bonuses (to the closest reaching drone), goal progress, return-home progress, and subtracts collision/energy penalties.
5. Planner updates task statuses, and the transition `(s, a, r, s', terminated)` is saved to the Replay Buffer.

## 10. Why Preserve an MLP-SAC Baseline First?
Before adding complex neural modules (`MetaAdapter`, `SwarmGNN`, `MissionTransformer`), we need a clean, fast, verified **control baseline**. That way, when we add the new modules next, we can prove scientifically whether they actually improve target coverage, collisions, or energy—or just add compute cost!

---

## Comprehension Questions & Answers

1. **Q: Why does a dead drone have `alive = 0.0` while a missing neighbour distance is `1.0`?**
   *A:* If both used `0.0`, an alive drone couldn't tell a dead teammate apart from a teammate standing right on top of it at distance `0.0`.
2. **Q: Why does `SwarmEnv` run 14 physics substeps per step?**
   *A:* At max speed, a drone can move ~`4.24` units in one step, which is wider than a drone (`0.70`) or obstacle (`1.35`). 14 substeps keep movement per substep below `0.70` so objects can't tunnel through each other.
3. **Q: What is the difference between `MissionPlanner` and the `SAC Actor`?**
   *A:* `MissionPlanner` decides *what* target a drone should go to; the `SAC Actor` decides *how* to accelerate and steer there safely.
4. **Q: Why does SAC use two Critics instead of one?**
   *A:* Taking `min(Q1, Q2)` stops the Actor from exploiting an accidental overestimate by a single Critic.
5. **Q: Why keep training (`42–44`), validation (`500–549`), and test (`2000–2099`) seeds separate?**
   *A:* So we don't accidentally tune our model on the final exam questions—only held-out test seeds give an honest measure of generalization.
