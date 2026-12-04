# DroneOps AI — Experiment Results & Metrics Guide

This guide explains how to read every table, metric, uncertainty interval, and plot in `reports/experiments/`.

---

## 1. Mission, Safety, Energy & Compute Metrics
- **Success Rate (`mission_success`):** Percentage of episodes where all targets in the scenario were reached (`global_targets_reached == len(targets)`). Reported with **Wilson 95% CI** and exact `(numerator/denominator)`.
- **Target Coverage (`unique_target_coverage`):** Average fraction of unique targets reached (`0%–100%`), reported with sample `std`.
- **Total Collisions (`total_collisions`):** Deduplicated `obstacle_collisions + drone_collisions` per episode. Lower is safer.
- **Collision-Free Rate (`collision_free`):** Percentage of episodes with `total_collisions == 0`, reported with **Wilson 95% CI**.
- **Remaining Energy (`remaining_energy`):** Mean battery remaining (`0.0–1.0`) across all 6 drones at episode end.
- **Total Params & Inference Latency (`ms`):** Actor + Encoder parameter count (at inference) and single-swarm `(6, 20)` forward latency in milliseconds on CPU.

---

## 2. How to Read Uncertainty & Avoid Overclaiming
- **Overlapping 95% CIs:** If `MLP-SAC` is `60.0% [31.3%, 83.2%]` and `GNN-SAC` is `90.0% [59.6%, 98.2%]` on `n=10` screening scenarios, the intervals overlap substantially — this is a **promising screening trend**, NOT proof of superiority.
- **Screening vs. Final Held-Out:** Screening (`50` eps, `1` seed, `10` validation seeds) only checks trainability and stability. Final decisions require `500` eps × `3` seeds (`42, 43, 44`) evaluated once on `2000..2099`.
