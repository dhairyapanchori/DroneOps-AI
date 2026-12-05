# Learning Guide — Collision-Aware 22-D MLP-SAC

This guide explains how we cut drone-to-drone collisions nearly 4× (`4.61 → 1.19`) while keeping `83%` mission success.

---

## 1. Why Distance Alone Is Not Enough
Suppose Drone B is `1.0 m` away from Drone A:
- If Drone B is flying **away** from Drone A, `1.0 m` is completely safe.
- If Drone B is flying **straight at** Drone A, they will crash in `< 1` second!
Adding `[rel_vx, rel_vy] = (nearest_neighbor_vel - own_vel) / 3.0` (indices `20..21`) lets the Actor tell the difference.

## 2. Closest Point of Approach (CPA) in Plain English
Imagine both drones keep their current velocity for `2.0` steps:
$$t_{\text{cpa}} = \text{clamp}\left(-\frac{r \cdot v}{v \cdot v + \epsilon}, 0, 2.0\right), \qquad d_{\text{cpa}} = \|r + t_{\text{cpa}} v\|$$
- **Example:** Drone A at `(-1, 0)` moving `(+1, 0)` and Drone B at `(+1, 0)` moving `(-1, 0)`: `r = (2, 0)`, `v = (-2, 0)`, so `t_cpa = 1.0` and `d_cpa = 0.0` (predicted head-on crash!). Both drones receive a smooth warning penalty before touching.

## 3. Reward Shaping vs. a Safety Shield
- **Reward shaping (what we used):** Teaches the Actor *during training* to steer early and smoothly when `d_cpa < 1.6`, keeping training and evaluation identical.
- **Safety shield:** Overrides actions at runtime; harder to keep mathematically consistent with SAC's policy gradient.
