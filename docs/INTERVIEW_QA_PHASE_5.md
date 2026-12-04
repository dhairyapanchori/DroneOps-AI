# Interview Q&A — Phase 5: Ablation Studies & Benchmarking

---

## Section A — 15 Questions on Ablation Studies
1. **Why run an ablation study instead of only comparing `MLP-SAC` vs `Fusion-SAC`?** *Spoken:* To prove which component (`MetaAdapter`, `SwarmGNN`, `MissionTransformer`) actually drives any gain. *Technical:* Isolates `meta_sac_v1` (20-D), `gnn_sac_v1` (84-D), and `transformer_sac_v1` (84-D) under identical SAC hyperparameters.
2. **How does `gnn_sac_v1` avoid silently using `MetaAdapter`?** `GNNOnlyEncoder` feeds raw `states` and raw `states[..., 0:2]` directly to `SwarmGNN`, outputting `[raw_20, gnn_64] = 84`.
3. **How does `transformer_sac_v1` isolate self-attention?** `TransformerOnlyEncoder` passes raw `states` to `MissionTransformer`, outputting `[raw_20, trans_64] = 84`.
4. **Why do `gnn_sac_v1` and `transformer_sac_v1` both keep the raw 20-D features?** So ego kinematics, target direction, and obstacle direction remain directly accessible without message-passing smoothing.
5. **Why is `meta_sac_v1` 20-D instead of 84-D?** `MetaAdapter` outputs a FiLM-modulated 20-D vector, so Actor/Critic stay `20`/`22`.
6. **Why include `Random` and `Heuristic` in the ablation table?** `Random` sets a floor and `Heuristic` shows what simple potential fields achieve (high coverage, high collisions).
7. **Why avoid duplicating `Trainer` for each ablation?** `Trainer` uses `build_encoder(model_arch)` and `build_actor_critic(model_arch)` from `evaluation/registry.py`.
8. **How do you prevent mixing `gnn_sac_v1` and `transformer_sac_v1` checkpoints (both 84-D)?** `metadata.json` checks `model_arch`, `gnn_config`, and `transformer_config`.
9. **What happens if `MetaAdapter-SAC` hasn't been trained yet when running `--arch all`?** It is marked `status: "skipped"` with reason `"checkpoint missing"` rather than failing or faking results.
10. **Why exclude `EvolutionEngine` from these ablations?** To keep the comparison strictly controlled to representation architecture differences.
11. **What is the parameter count difference across variants?** `FusionEncoder` adds `132,328` params; `MetaOnly`, `GNNOnly`, and `TransformerOnly` isolate subsets of those.
12. **If `GNN-SAC` matches `Fusion-SAC`, what does that imply?** That local k-NN geometry provides most of the benefit without needing Transformer overhead.
13. **If `Fusion-SAC` beats all single components, what does that show?** Complementary value from FiLM context, local geometry, and global attention.
14. **Why keep `WARMUP_STEPS=1000`, `LR=3e-4`, `GAMMA=0.99` identical across variants?** Confounding hyperparameter changes would invalidate architectural attribution.
15. **What if an ablation uses more CPU time than its gain justifies?** Latency and parameter counts in `summary_metrics.json` quantify that trade-off explicitly.

## Section B — 10 Questions on Reproducibility
16. **How do you guarantee identical initial scenarios across policies?** `ScenarioSpec` snapshots `drone_positions`, `targets`, `obstacles`, and `pre_failed_ids` once per seed and replays them via `apply_scenario()`.
17. **Why wasn't `env.reset(seed=seed)` alone enough?** If a policy's own randomness shared `np.random`, it could shift RNG state; `ScenarioSpec` isolates environment state completely.
18. **What provenance is saved in every benchmark run?** `git_commit`, `environment_metadata.json`, `config_snapshot.json`, `provenance.json`, and exact `scenario_seeds`.
19. **Why separate training (`42..44`), validation (`500..549`), and test (`2000..2099`) seeds?** Prevents overfitting checkpoint selection or tuning to test scenarios.
20. **Why preserve `per_seed_results.json`?** Pooling episodes across seeds hides seed-to-seed training instability.
21. **How do you handle unavailable GPU metrics on CPU?** `peak_accelerator_memory: null` with `peak_accelerator_reason: "unavailable_on_cpu"` — never fabricated zero.
22. **Why store `metric_definitions` inside `provenance.json`?** Makes every report self-documenting even if definitions evolve later.
23. **How do you verify deterministic policy repeatability?** Re-running `HeuristicPolicy` on identical `ScenarioSpec`s yields exact `1e-6` match.
24. **Why label smoke runs explicitly?** Prevents dummy 15-step / 3-seed runs from being mistaken for final benchmark evidence.
25. **Why keep `reports/final_benchmark/` untouched?** Preserves the historical baseline commit `f93825e` record.

## Section C — 10 Questions on Statistical Reporting
26. **Why use Wilson 95% CI for `mission_success`?** Normal approximations break near `0%` or `100%` (producing `<0%` or `>100%` bounds); Wilson intervals stay in `[0, 1]`.
27. **How is continuous 95% CI computed?** Deterministic percentile bootstrap (`n_boot=1000`, `seed=12345`) in `bootstrap_ci()`.
28. **Why report `numerator` and `denominator` for binary metrics?** `66.7%` means very different things for `2/3` vs `67/100`.
29. **Why report `std` alongside `mean`?** Shows episode-to-episode variance across scenarios.
30. **When is it invalid to claim statistical significance?** When confidence intervals overlap broadly or sample size/seed count is too small without a formal test.
31. **What happens in `bootstrap_ci` when `n=1`?** Returns `(val, val)` cleanly without error.
32. **Why seed the bootstrap RNG (`seed=12345`)?** So re-running report generation produces identical CI bounds.
33. **Why include `collision_free` as a binary rate alongside mean `total_collisions`?** Distinguishes "rarely collides" from "consistently zero collisions".
34. **What does `return_rate` measure?** Surviving drones within `HOME_RADIUS` at episode end (`drones_at_home / max(1, len(alive))`).
35. **Why are `tasks_completed` and `tasks_failed` both recorded?** Separates partial progress from binary all-or-nothing mission success.

## Section D — 10 Scenario-Based Benchmark Questions
36. **If `Heuristic` gets `100%` success and `18.8` drone collisions, while `SAC` gets `66.7%` success and `6.4` collisions, which is "better"?** Neither dominates—`Heuristic` maximizes coverage at high collision cost, while `SAC` prioritizes safety/energy.
37. **How would `evaluate_ablation.py` report a missing `meta_sac_v1` checkpoint?** `MetaAdapter-SAC (meta_sac_v1): skipped — checkpoint missing`.
38. **What if someone passes an `mlp_sac_v1` checkpoint to `--arch fusion_sac_v1`?** `SACPolicy` raises `ValueError`, and `run_ablation_benchmark` marks `Fusion-SAC` as `skipped` with the mismatch reason.
39. **How do you run a quick smoke check of the evaluator?** `python evaluate_ablation.py --arch all --episodes 3 --horizon 15 --label "Smoke"`.
40. **How do you measure CPU inference latency fairly?** Warm up 5 iterations, then time 50 `policy.act()` calls with `time.perf_counter()` and measure `(256, 6, 20)` batched latency + `tracemalloc` peak KiB.
41. **Why measure `env_steps_per_sec` during evaluation?** Captures total end-to-end simulation + policy throughput.
42. **What if a policy terminates early by completing all targets in 40 steps?** `episode_length` records `40` and `env_steps_per_sec` divides by actual steps taken.
43. **How do plots avoid hiding uncertainty?** Every bar plot includes `yerr` 95% CI error bars and states `n` scenarios in the legend.
44. **What if two training seeds (`42, 43`) exist for `fusion_sac_v1` and `44` is missing?** `policy_statuses` reports `partial (seed 44: ...)`, while `per_seed_results.json` keeps `42` and `43` separate.
45. **How do you open/review a generated Markdown report from CLI?** `Get-Content reports\ablations\<run_id>\benchmark_report.md` (Windows) or `cat ...`.
