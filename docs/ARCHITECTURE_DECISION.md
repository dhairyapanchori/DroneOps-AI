# DroneOps AI — Evidence-Based Architecture Decision Memo

**Date:** 2026-12-04  
**Branch:** `feature/representation-fusion`  
**Base Commit:** `96c437d`

---

## 1. Decision: Outcome C — Keep `mlp_sac_v1` as Current Verified Default (Pending Stage B)

At this checkpoint, **`mlp_sac_v1` remains the verified default architecture** because:
1. It is the only learned architecture with a completed **500-episode** training run (`checkpoints/final_simple_seed42`), evaluated on all `100` held-out scenarios (`2000..2099`): `56.0% [46.2%, 65.3%] (56/100)` success, `34.0% [25.5%, 43.7%]` collision-free, `4.63` mean collisions, and `0.954` remaining energy at `0.163 ms` inference latency.
2. **Stage A Screening (`50` eps, seed `42`, `n=10` validation scenarios `500..509`)** proved all 5 learned architectures train stably without `NaN`s (`critic_loss ~ 0.0014–0.0021`, `alpha ~ 0.1445`), with promising early trends (`GNN-SAC` `90%`, `MetaAdapter-SAC` `80%`, `Transformer-SAC` `80%`, `Fusion-SAC` `70%` vs `MLP-SAC` `60%`), **but** 50 episodes only covers Curriculum Phase 0 (`0` obstacles in training!) and has strongly overlapping Wilson 95% CIs (`n=10`).
3. **Stage B (`5` architectures × `3` seeds `42, 43, 44` × `500` episodes = `15` runs)** was measured at **`~6.5 hours`** on this CPU-only laptop (`i5-11320H`, `15.79 GB` RAM, `cuda_available: False`) and is therefore cleanly deferred rather than fabricated or silently truncated.

---

## 2. Stage A Screening Evidence (`50` Episodes, Seed `42`, `500..509`)

| Variant | Train Time (s) | Val Success (`500..509`) | Coverage | Collisions | Total Params (Train) | Inference (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `mlp_sac_v1` | 188.69 | 60.0% [31.3%, 83.2%] (6/10) | 86.7% | 5.00 | 248,454 | 0.145 |
| `meta_sac_v1` | 222.07 | 80.0% [49.0%, 94.3%] (8/10) | 93.3% | 7.60 | 256,558 | 0.436 |
| `gnn_sac_v1` | 250.26 | 90.0% [59.6%, 98.2%] (9/10) | 96.7% | 13.40 | 349,382 | 1.036 |
| `transformer_sac_v1` | 240.16 | 80.0% [49.0%, 94.3%] (8/10) | 93.3% | 13.90 | 370,054 | 0.723 |
| `fusion_sac_v1` | 375.15 | 70.0% [39.7%, 89.2%] (7/10) | 90.0% | 6.50 | 479,086 | 1.722 |

---

## 3. Cost-Benefit & Trade-Off Analysis
- **Fastest / lightest:** `mlp_sac_v1` (`188.69 s` for 50 eps; `37.7 ms/update`) and `meta_sac_v1` (`222.07 s`; `38.7 ms/update`).
- **Highest screening coverage:** `gnn_sac_v1` (`96.7%` coverage, `9/10` success), but with higher screening collisions (`13.40`) than `fusion_sac_v1` (`6.50`) or `mlp_sac_v1` (`5.00`).
- **Highest compute cost:** `fusion_sac_v1` (`375.15 s` for 50 eps, `94.6 ms/update`, `40.6 min` est. per 500-ep seed).
- **Primary bottleneck:** Batched `BATCH=256` (`1536` drone tokens) forward+backward passes through `SwarmGNN` and `MissionTransformer` on CPU, NOT `SwarmEnv.step()` (`~2.0 ms/step`).

---

## 4. Data-Leakage Audit & Simplification (Prompt 7)
- **Leakage Issue Fixed:** In Prompt 6, `scripts/run_experiments.py --stage full` mistakenly passed `list(range(2000, 2100))` as `val_seeds` instead of `500..549`. Because the 6.5-hour Stage B run was never executed, **no held-out results were contaminated**.
- **Production Simplification:** In Prompt 7, experimental representation code (`ml/meta/`, `ml/gnn/`, `ml/transformer/`, `ml/representation/`, `evaluation/registry.py`, `evaluation/ablation.py`, `evaluate_ablation.py`, `scripts/run_experiments.py`) and obsolete root `.pth` binaries were retired from the shipping codebase (while preserved in Git history at `7b6c73e`), leaving `mlp_sac_v1` as the clean, single-path production system.
- **Strict Seed Separation:** `VAL_SEEDS = [500, 501, 502, 503, 504]` (in `utils/config.py`) is strictly disjoint from held-out test scenarios (`2000..2099` in `evaluate.py`).
