# DroneOps AI — Experiment Resource & Runtime Estimate

**Measured Date:** 2026-12-04  
**Measurement Script:** [profile_experiments.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/scripts/profile_experiments.py)

---

## 1. Actual Machine Configuration
- **OS:** `Windows-11-10.0.26300-SP0`
- **CPU:** `11th Gen Intel(R) Core(TM) i5-11320H @ 3.20GHz` (`8` logical cores)
- **RAM:** `15.79 GB`
- **Python:** `3.13.3`
- **PyTorch:** `2.15.0+cpu` (`cuda_available: False`)

---

## 2. Measured Training Speed & Resource Profile (5 Episodes = 750 Steps, `WARMUP_STEPS=300`)

| Arch ID | Steps/s | Sec/Ep | Infer (ms) | Env Step (ms) | SAC Update (ms) | Total Params | Encoder Params | Ckpt Size (KB) | Est. 50-Ep (min) | Est. 500-Ep (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_sac_v1` | 72.62 | 2.066 | 0.366 | 2.031 | 37.708 | 248,454 | 0 | 980.2 | 1.72 | 17.2 |
| `meta_sac_v1` | 69.71 | 2.152 | 0.547 | 2.115 | 38.735 | 256,558 | 8,104 | 1,016.6 | 1.79 | 17.9 |
| `gnn_sac_v1` | 45.20 | 3.319 | 1.066 | 2.062 | 63.007 | 349,382 | 51,776 | 1,384.7 | 2.77 | 27.7 |
| `transformer_sac_v1` | 47.71 | 3.144 | 1.029 | 1.966 | 59.589 | 370,054 | 72,448 | 1,467.4 | 2.62 | 26.2 |
| `fusion_sac_v1` | 30.78 | 4.873 | 1.871 | 2.082 | 94.645 | 479,086 | 132,328 | 1,905.4 | 4.06 | 40.6 |

- **Peak Python traced memory per update:** `~141 KiB` (PyTorch C++ tensor allocations fit comfortably within 15.79 GB RAM).
- **Primary bottleneck:** Batched `BATCH=256` (`1536` drone tokens) forward + backward passes through `SwarmGNN` (`63.0 ms/update`), `MissionTransformer` (`59.6 ms/update`), and `FusionEncoder` (`94.6 ms/update`) on CPU-only PyTorch.
- **Storage estimate:** Best checkpoints are `1.0–1.9 MB` each; `latest/replay_buffer.pt` at 75,000 steps (~500 eps) is `~35–50 MB` per active run (gitignored).

---

## 3. Total Wall-Clock Estimates & Schedule Recommendation

- **Stage A — Screening (5 architectures × 1 seed `42` × 50 episodes):** **`~13.0 minutes`** -> **Run immediately.**
- **Stage B — Full Matrix (5 architectures × 3 seeds `42, 43, 44` × 500 episodes = 15 runs):** **`~6.5 hours`** on CPU-only laptop -> **Defer full 15-run matrix** to an overnight/dedicated compute window using the resumable commands in `scripts/run_experiments.py` (with `latest/` checkpointing every 25 episodes).
