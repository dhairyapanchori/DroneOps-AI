# Learning Phase 5 — Ablation Studies, Fair Benchmarks & Confidence Intervals

This guide explains how we test whether each piece of our 6-drone AI actually earns its keep.

---

## 12 Essential Concepts in Simple Language

1. **What an ablation study is:** Removing or isolating one piece at a time (only `MetaAdapter`, only `SwarmGNN`, only `MissionTransformer`, vs. all three together) to see which part truly helps.
2. **Why we compare one component at a time:** If you turn on 3 new networks at once and the score improves, you don't know if all 3 helped or if 1 did all the work while the others just slowed down CPU training.
3. **What a control baseline is:** `Random`, `Heuristic`, and `MLP-SAC` (`20`-D) act as our reference points so we know if a complex model actually beats simple rules.
4. **Why all models must experience the same scenarios:** If `GNN-SAC` gets easy obstacle layouts and `MLP-SAC` gets hard ones, the comparison is unfair. `ScenarioSpec` locks the exact drone, target, and obstacle positions per seed.
5. **Why training seeds and test seeds must be different:** Testing on training seeds (`42..44`) measures memorization; testing on held-out seeds (`2000..2099`) measures real generalization.
6. **What held-out evaluation means:** Scenarios `2000..2099` are never used for training, hyperparameter tuning, or checkpoint selection.
7. **What Wilson confidence intervals mean:** For pass/fail rates (like 20/30 mission success = 66.7%), a Wilson 95% interval (`[48.8%, 80.8%]`) tells us the plausible true rate without breaking near 0% or 100%.
8. **Why standard deviation matters:** Two models with the same average reward can behave very differently if one is consistent (`std=0.5`) and the other is erratic (`std=5.0`).
9. **Why average reward alone is insufficient:** A policy can farm small positive rewards without finishing targets or while colliding; real metrics (`mission_success`, `total_collisions`, `remaining_energy`) tell the true story.
10. **How to understand our benchmark plots:** Bar height shows the mean, and error bars show the 95% confidence interval across `n` scenarios. Overlapping error bars warn against overclaiming!
11. **Why more parameters do not necessarily mean a better model:** `Fusion-SAC` has `132,328` encoder parameters vs `0` in `MLP-SAC` — more parameters can overfit or slow learning if not justified by better safety/success.
12. **What inference latency and training cost tell us:** Knowing `single_inference_ms` and `env_steps_per_sec` tells us whether a model is practical for real-time drone control on CPU.
