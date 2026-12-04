# Interview Q&A — Phase 6: Experiments, Profiling & Architecture Decisions

All answers cite only actually measured results from `DroneOps-AI`.

---

## Section A — 15 Questions on Experiments
1. **Why did you run a 50-episode screening before the full 500-episode matrix?** *Spoken:* Profiling showed the full 15-run matrix takes ~6.5 hours on my CPU laptop, so screening (~21 min total) verified all 5 architectures train stably without NaNs first. *Source:* `docs/EXPERIMENT_RESOURCE_ESTIMATE.md`.
2. **Did all 5 learned architectures train cleanly in screening?** Yes: `critic_loss` settled to `0.0014–0.0021`, `actor_loss` to `-3.59 to -3.77`, and `alpha` to `~0.1445` with zero NaNs. *Source:* `reports/experiments/screening/training_summary.csv`.
3. **Why did you NOT declare `GNN-SAC` the final winner after screening (`90%` vs `60%` MLP-SAC)?** Because screening used only 50 episodes, 1 seed (`42`), and 10 validation scenarios (`500..509`), where Wilson 95% CIs (`[59.6%, 98.2%]` vs `[31.3%, 83.2%]`) overlap strongly.
4. **What is the difference between `validation_seeds` and `held_out_seeds`?** `500..549` are for validation/screening; `2000..2099` are strictly held out for final once-only evaluation.
5. **What checkpoint-selection rule does `Trainer._validate()` use?** Lexicographic tuple: `(val_success, val_coverage, -val_collisions, val_reward, val_energy)`. *Source:* `training/trainer.py`.
6. **Why did `Fusion-SAC` take `375.15 s` for 50 screening episodes while `MLP-SAC` took `188.69 s`?** Batched `(256, 6, 20)` forward+backward through `MetaAdapter + SwarmGNN + MissionTransformer` takes `94.6 ms/update` vs `37.7 ms/update` for `MLP-SAC`.
7. **How do you resume the deferred 500-episode Stage B runs if interrupted?** `scripts/run_experiments.py --stage full` checks `<ckpt_dir>/latest/training_state.pt` and calls `trainer.resume_from(latest_dir)` automatically.
8. **Why didn't you silently shrink Stage B to 50 episodes and call it "complete"?** That would misrepresent screening as full training; Prompt 6 explicitly separates completed screening from deferred 500-ep × 3-seed runs.
9. **What did `Heuristic` show on the 10 screening scenarios?** `100%` success (`10/10`) but `29.0` collisions/ep and `0.862` remaining energy—confirming the safety-vs-coverage trade-off.
10. **What did `MLP-SAC` show on 50-ep screening?** `60%` success (`6/10`), `5.0` collisions/ep (lowest among all 7 policies!), and `0.978` remaining energy.
11. **What did `MetaAdapter-SAC` show on 50-ep screening?** `80%` success (`8/10`), `7.6` collisions/ep, `3.74` reward, and `222.07 s` training time (`~18%` slower than MLP-SAC).
12. **What did `Transformer-SAC` show on 50-ep screening?** `80%` success (`8/10`), `13.9` collisions/ep, `2.14` reward, and `240.16 s` training time.
13. **What did `Fusion-SAC` show on 50-ep screening?** `70%` success (`7/10`), `6.5` collisions/ep (second-lowest after MLP-SAC), `3.45` reward, and `375.15 s` training time.
14. **Are `50`-episode training curves comparable across variants?** Yes—all 5 ran identical `SwarmEnv`, curriculum, `WARMUP_STEPS=1000`, `BATCH=256`, and `seed=42`.
15. **What happens if someone runs `evaluate_ablation.py --arch all` before Stage B finishes?** `Random`, `Heuristic`, and `MLP-SAC` (`final_simple_seed42`) are evaluated; missing Stage B variants are explicitly marked `skipped`.

## Section B — 15 Questions on Model Comparisons
16. **Which architecture currently remains the default in `docs/ARCHITECTURE_DECISION.md`?** Outcome C (`mlp_sac_v1` as current verified default) until Stage B 500-ep × 3-seed evidence justifies upgrading.
17. **Why not pick `GNN-SAC` as default right now?** Because 50-ep single-seed screening is not statistically conclusive (`n=10`, overlapping CIs) and `GNN-SAC` had `13.4` collisions vs `5.0` for `MLP-SAC`.
18. **How many parameters does `Fusion-SAC` have vs `MLP-SAC`?** Training total: `479,086` vs `248,454` (`132,328` in `FusionEncoder`); Inference total: `269,676` vs `104,580`.
19. **Why is `MetaAdapter-SAC` almost as fast as `MLP-SAC` (`222s` vs `189s`)?** `MetaAdapter` only adds `8,104` parameters and one `20→64→64→20` MLP per swarm, avoiding k-NN sorting and multi-head attention.
20. **Why is `Fusion-SAC` slower than `GNN-SAC + Transformer-SAC` combined?** It runs `MetaAdapter` + `SwarmGNN` + `MissionTransformer` + a `148`-D `SACActorNet` and `150`-D `SACCriticNet` in both online and target passes.
21. **How do you compare safety vs. coverage fairly?** Report `mission_success`, `unique_target_coverage`, `total_collisions`, `collision_free`, and `remaining_energy` side-by-side instead of scalar reward alone.
22. **Why did `Random` achieve `70%` success on `500..509`?** In `SwarmEnv`, 6 drones moving randomly over 150 steps can still stumble onto 3 targets (`19.3` collisions/ep and `0.870` energy).
23. **Why did `MLP-SAC` have fewer collisions (`5.0`) than `Random` (`19.3`) and `Heuristic` (`29.0`)?** SAC's collision penalty (`1.5` obstacle, `1.0` drone) trains the policy to brake and steer around obstacles.
24. **What does `alpha = 0.1445` at episode 50 tell us?** Entropy temperature decayed smoothly from `0.200` toward the `0.05` floor, showing healthy policy convergence without premature collapse.
25. **Why are `gnn_sac_v1` and `transformer_sac_v1` both `84`-D?** Both concatenate `[raw_20, branch_64]` so ego kinematics aren't lost.
26. **Does `GNN-SAC` help target coverage in screening?** It had the highest screening coverage (`96.7%`, `9/10` success), making it a strong candidate to watch in Stage B.
27. **Did `Fusion-SAC` balance coverage and collisions in screening?** Yes (`70%` success with `6.5` collisions—much lower collisions than `GNN-SAC`'s `13.4` or `Transformer-SAC`'s `13.9`).
28. **Why not tune `LR_CRITIC` for `Fusion-SAC` yet?** Prompt 6 keeps hyperparameters matched so architecture differences aren't confounded.
29. **What is the storage cost per 500-ep run?** `1.0–1.9 MB` for best checkpoints + `~35–50 MB` for `latest/replay_buffer.pt` (gitignored).
30. **Why is `cuda_available: False` important context for all timings?** Every latency and wall-clock figure is CPU-only (`i5-11320H`); GPU would accelerate batched `256×6` updates substantially.

## Section C — 10 Questions on Performance & Profiling
31. **What was the single biggest bottleneck in `scripts/profile_experiments.py`?** `SAC _update()` (`94.6 ms` for `Fusion-SAC`, `37.7 ms` for `MLP-SAC`), NOT `SwarmEnv.step()` (`~2.0 ms/step`).
32. **Why is `SwarmEnv.step()` ~2 ms across all 5 architectures?** Environment physics (`14` substeps) is independent of the neural network.
33. **How many SAC updates happen in 50 episodes (`7500` steps, `WARMUP=1000`)?** `(7500 - 1000) / 4 * 2 = 3,250` updates.
34. **Why did `profile_experiments.py` move `tracemalloc` outside the episode loop?** Keeping `tracemalloc` active during thousands of PyTorch ops hooks every Python allocation and artificially inflates runtime.
35. **What was `mean_infer_ms` during single-swarm training rollout?** `0.366 ms` (`MLP-SAC`) to `1.871 ms` (`Fusion-SAC`) — well under real-time `20–50 ms` control budgets.
36. **What is `peak_traced_kib` (~141 KiB) measuring?** Python-level heap allocations during one `_update()` call (C++ tensor memory is managed by PyTorch's CPU allocator within 15.79 GB RAM).
37. **Could `Fusion-SAC` inference be sped up without changing math?** Yes, e.g., `torch.inference_mode()` during rollout (already `torch.no_grad()` in `Trainer`, `torch.inference_mode()` in `SACPolicy`).
38. **Why didn't we remove `SwarmGNN` or `MissionTransformer` masks to speed up CPU?** Removing masks would break dead-drone isolation and permutation equivariance.
39. **How fast was `MLP-SAC` env throughput during profiling?** `72.62 steps/s` vs `30.78 steps/s` for `Fusion-SAC` (`2.36×` difference).
40. **Why did `50` screening episodes of `MLP-SAC` take `188.69 s` vs `103 s` linear projection?** Because `Trainer.train()` also runs `VAL_SEEDS` validation at episodes `25` and `50`, plus checkpointing and plot generation.

## Section D — 10 Scenario-Based Questions About Unexpected Results
41. **What if Stage B finishes and `GNN-SAC` beats `Fusion-SAC`?** Outcome B in `ARCHITECTURE_DECISION.md`: drop `MissionTransformer` (or `MetaAdapter`) and keep only the component(s) that earn their compute cost.
42. **What if Stage B shows `MLP-SAC` ties `Fusion-SAC` within 95% CIs?** Outcome C: keep `MLP-SAC` as default because `2.4×` extra training time without a clear gain violates Occam's razor.
43. **Why did `GNN-SAC` have more collisions (`13.4`) than `Fusion-SAC` (`6.5`) at episode 50?** At 50 episodes, policies are still early in Phase 0 (`ep 0–74` has 0 obstacles in training!), so Phase 3 validation (`5` obstacles) exposes under-trained obstacle avoidance.
44. **Wait—Phase 0 (`ep 0–74`) has 0 obstacles in `SwarmEnv`!** Exactly—50-episode screening never even reaches Curriculum Phase 1 (`ep 75+`), which is why 50-ep screening is strictly a stability check, NOT final capability evidence!
45. **Why did `MLP-SAC` (500-ep) get `66.7%` on `2000..2029` while `50`-ep screening got `60%` on `500..509`?** Different episode counts (`500` vs `50`) and different seed sets (`2000..2029` vs `500..509`).
46. **How do you ensure a deferred Stage B run isn't mislabeled as complete?** `training_summary.csv` and `provenance.json` record exact `episodes`, `seed`, and `status: "skipped"` for missing checkpoints.
47. **What if `alpha` stops decaying?** Check `target_entropy = -2.0` and `alpha_opt` state in `latest/training_state.pt`.
48. **What if `training_summary.csv` and `benchmark_report.md` disagree?** Both are generated from the same `run_ablation_benchmark()` call; re-run `evaluate_ablation.py` on saved checkpoints to verify.
49. **Why keep `reports/final_benchmark/` untouched?** It is the immutable historical record from `main` (`f93825e`).
50. **What is the exact next step to finish Stage B?** Run `.\.venv\Scripts\python.exe -u scripts/run_experiments.py --stage full` (~6.5 hours) and inspect `reports/experiments/full/benchmark_report.md`.
