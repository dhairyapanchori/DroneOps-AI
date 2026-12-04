# DroneOps AI — Experiment Protocol

To prevent data leakage, overfitting to test scenarios, or cherry-picking, all experiments strictly separate seeds into three disjoint sets:

| Split | Seed Range | Count | Purpose |
|---|---|---:|---|
| **Training** | `42, 43, 44` | 3 runs | Independent SAC training runs (`500` episodes each) |
| **Validation** | `500–549` | 50 seeds | Periodic model selection & architecture tuning (`VAL_SEEDS`) |
| **Held-Out Test** | `2000–2099` | 100 seeds | Final benchmark comparison (`Random`, `Heuristic`, `MLP-SAC`, `Fused-SAC`) |

## Rules
1. **No test-set tuning**: Never adjust hyperparameters, reward weights, or checkpoint selection using seeds `2000–2099`.
2. **No single-seed overclaiming**: Never report a multi-seed mean unless all 3 training seeds (`42, 43, 44`) have actually completed.
3. **Baseline preservation**: Historical `reports/final_benchmark/` artifacts remain untouched; new reproductions write to `reports/baseline_reproduction/`.
4. **Runtime budgeting**: Before launching full 500-episode multi-seed fused-SAC runs on CPU, measure 5 episodes to estimate total wall-clock runtime (`~33 min/seed` for MLP-SAC; `~90–120 min/seed` expected with Transformer on CPU).
