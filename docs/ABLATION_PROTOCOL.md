# DroneOps AI — Ablation & Reproducible Benchmarking Protocol

**Branch:** `feature/representation-fusion`  
**Phase:** Prompt 5 (Ablation & Benchmarking Framework — Pre-Training)

---

## 1. Policy Registry & Feature Contracts

| Arch ID | Display Name | Kind | Feature Dim | Actor In | Critic In | Experimental Hypothesis |
|---|---|---|---:|---:|---:|---|
| `random_v1` | Random | Baseline | 20 | 20 | — | Lower-bound stochastic control reference |
| `heuristic_v1` | Heuristic | Baseline | 20 | 20 | — | Hand-engineered potential-field upper-coverage reference (high collisions) |
| `mlp_sac_v1` | MLP-SAC | Learned | 20 | 20 | 22 | Local-only RL control baseline without structured swarm context |
| `meta_sac_v1` | MetaAdapter-SAC | Learned | 20 | 20 | 22 | Tests whether swarm-context FiLM modulation alone improves coordination |
| `gnn_sac_v1` | GNN-SAC | Learned | 84 | 84 | 86 | Tests whether local k=3 edge-aware message passing reduces collisions |
| `transformer_sac_v1` | Transformer-SAC | Learned | 84 | 84 | 86 | Tests whether global all-to-all self-attention improves target allocation/success |
| `fusion_sac_v1` | Fusion-SAC | Learned | 148 | 148 | 150 | Tests whether FiLM + parallel local GNN + global Transformer outperforms isolated parts |

---

## 2. Disjoint Seed Splits

- **Training Seeds:** `42, 43, 44` (`500` episodes each)
- **Validation Seeds:** `500–549` (`VAL_SEEDS` for best-snapshot selection)
- **Held-Out Test Scenarios:** `2000–2099` (`100` scenarios, Phase 3 difficulty `curriculum_ep=225`)

---

## 3. Fair Scenario Capture & Replay

`evaluation/scenarios.py` captures a `ScenarioSpec` once per seed (`drone_positions`, `targets`, `obstacles`, `pre_failed_ids`, `curriculum_phase`, `horizon`) and replays those exact initial conditions via `apply_scenario()` before each policy rollout. Policy RNG (`RandomPolicy`) cannot contaminate another policy's initial scenario.

---

## 4. Metric Definitions & Statistical Reporting

- **Binary metrics (`mission_success`, `collision_free`, `mission_abort`):** Numerator/denominator, percentage, and **Wilson 95% confidence interval** (`z=1.96`).
- **Continuous metrics:** Mean, sample standard deviation (`ddof=1`), sample count `n`, and **deterministic percentile bootstrap 95% CI** (`n_boot=1000`, `seed=12345`).
- **Per-seed preservation:** `per_seed_results.json` preserves per-training-seed metrics alongside pooled `summary_metrics.json`.
- **Missing/incompatible checkpoints:** Explicitly marked `status: "skipped"` with reason; never silently substituted.

---

## 5. Output Artifact Structure (`reports/ablations/<run_id>/`)

- `episodes.csv`, `per_seed_results.json`, `per_scenario_results.json`, `summary_metrics.json`
- `config_snapshot.json`, `environment_metadata.json`, `provenance.json`
- `benchmark_report.md`, `plots/*.png`

---

## 6. Reproduction Commands

```powershell
# Train any learned variant:
.\.venv\Scripts\python.exe main.py --model-arch <arch_id> --seed 42 --episodes 500 --checkpoint-dir checkpoints/<arch_id>_seed42 --no-dashboard

# Evaluate a single policy:
.\.venv\Scripts\python.exe evaluate_ablation.py --arch fusion_sac_v1 --checkpoint-dir checkpoints/fusion_sac_v1_seed42 --episodes 100 --seed-start 2000

# Evaluate all 7 registered variants:
.\.venv\Scripts\python.exe evaluate_ablation.py --arch all --episodes 100 --seed-start 2000
```
