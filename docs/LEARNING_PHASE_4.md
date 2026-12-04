# Learning Phase 4 — Reliability, Masking, Checkpoints & CI

This guide explains why reliability engineering matters in ML systems in simple, everyday language.

---

## 10 Core Reliability Concepts

1. **What reliability means in an ML project:** Your code doesn't just work on one lucky run — it handles edge cases (like all drones dying), rejects bad inputs/checkpoints loudly, and produces reproducible results.
2. **Why masking is important for drone failures:** When a drone runs out of battery, its sensor row shouldn't pollute teammates' `MetaAdapter` average, `SwarmGNN` neighbor messages, or `MissionTransformer` attention weights.
3. **How NaNs can break neural-network training:** One `0 / 0` or `softmax(-inf)` creates a single `NaN` that spreads through every weight on the next optimizer step, permanently destroying the model.
4. **How gradient leakage happens:** If you forget `.detach()` or leave `requires_grad=True` on the Critic during the Actor step, Actor losses accidentally overwrite Critic or Encoder weights.
5. **Why online and target networks must be separate:** If the Bellman target moved at the exact same speed as the online Q-network, Q-learning would chase a moving goalpost and oscillate.
6. **Why checkpoint compatibility matters:** Loading a 20-D MLP checkpoint into a 148-D Fusion Actor (or vice versa) would crash or silently compute garbage. Versioned `metadata.json` prevents silent mismatches.
7. **What happens when training is interrupted:** Without atomic writes (`.tmp` + `os.replace`), a crash mid-save leaves a half-written corrupt `.pth` file. Saving `latest/` atomically lets you resume cleanly.
8. **Why deterministic seeds matter:** Setting `seed` on Python, NumPy, PyTorch, and `SwarmEnv` lets you reproduce bugs and compare `mlp_sac_v1` vs `fusion_sac_v1` on identical scenarios.
9. **What CI does:** GitHub Actions automatically runs `compileall`, `ruff`, and all `pytest` tests on every push/PR so regressions are caught before merging.
10. **How regression tests protect existing code:** Every time we add a feature or fix a bug, a dedicated test locks in that behavior so future edits cannot break it silently.
