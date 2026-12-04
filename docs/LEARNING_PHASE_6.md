# Learning Phase 6 — Screening, Multi-Seed Training, and Evidence-Based Decisions

This guide explains how real ML engineers run experiments and make architecture decisions without fooling themselves.

---

## 12 Key Concepts Grounded in Our Results

1. **How screening experiments work:** Before spending `6.5 hours` on 15 full 500-episode runs on CPU, we ran a `~21 min` Stage A screening (`50` episodes, seed `42`) across all 5 architectures to confirm none explode, produce `NaN`s, or stall.
2. **Why multiple training seeds are required:** A single seed (`42`) can get lucky or unlucky with initial weights and random exploration; 3 seeds (`42, 43, 44`) reveal seed-to-seed variance.
3. **What training variance means:** How much final performance fluctuates when you only change the random seed while keeping architecture and hyperparameters identical.
4. **How validation chooses a checkpoint:** Every 25 episodes, `Trainer._validate()` evaluates deterministically on `VAL_SEEDS = [500..504]` using a lexicographic score `(mission_success, unique_target_coverage, -total_collisions, reward, energy)` so we don't pick a lucky training episode.
5. **Why held-out test data must remain untouched:** Scenarios `2000..2099` are never used during training or validation selection; touching them during tuning leaks test information.
6. **How ablation results isolate model contributions:** Comparing `mlp_sac_v1` (20-D), `meta_sac_v1` (20-D), `gnn_sac_v1` (84-D), `transformer_sac_v1` (84-D), and `fusion_sac_v1` (148-D) shows what each piece adds relative to its `17–41 min` CPU cost.
7. **How to interpret confidence intervals:** On `n=10` screening scenarios, Wilson 95% CIs are wide (`±25–30%`), warning us not to overclaim from small sample sizes.
8. **Why target success, collisions, and energy must be evaluated separately:** `Heuristic` got `100%` success on screening (`10/10`) but suffered `29.0` collisions/episode and `0.862` remaining energy, whereas RL policies had `5.0–13.9` collisions and `~0.978` energy.
9. **Why a model can achieve high reward but poor mission success:** Small shaping rewards (like surviving or moving safely) can accumulate even if a drone misses the final target.
10. **How to compare model complexity and latency:** `Fusion-SAC` uses `479,086` training params (`94.6 ms/update`, `40.6 min` est. for 500 eps) vs `MLP-SAC`'s `248,454` params (`37.7 ms/update`, `17.2 min` est. for 500 eps).
11. **How to decide whether a Transformer is justified for six drones:** Only if `fusion_sac_v1` or `transformer_sac_v1` beats `mlp_sac_v1` and `gnn_sac_v1` consistently across 3 full 500-episode seeds enough to justify the `~2.4×` slower CPU training.
12. **What the actual current results mean:** All 5 architectures train stably (`critic_loss ~ 0.0014–0.0021`, `alpha ~ 0.1445`), and Stage B (`3` seeds × `500` eps) is cleanly queued with exact resumable commands while `mlp_sac_v1` remains the verified 500-ep default.
