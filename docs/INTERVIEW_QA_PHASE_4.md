# Interview Q&A — Phase 4: Reliability, Debugging & Checkpoints

All answers are grounded directly in `DroneOps-AI`.

---

## Section A — 15 Reliability Questions
1. **How do you guarantee `mlp_sac_v1` wasn't broken by `fusion_sac_v1`?** Both architectures are tested independently, `STATE_DIM=20` is untouched, and all 34 baseline tests continue to pass.
2. **How do you prevent half-written checkpoints on crash?** `_atomic_torch_save` and `_atomic_json_dump` write to a `.tmp.<pid>` file first and call `os.replace()`.
3. **What happens if `metadata.json` is missing or corrupt?** `read_checkpoint_metadata` raises a descriptive `ValueError` instead of crashing with raw `JSONDecodeError`.
4. **What happens if a `.pth` file is truncated?** `load_checkpoints` catches `RuntimeError`/`EOFError`/`UnpicklingError` and raises `ValueError("Corrupt or unreadable checkpoint file...")`.
5. **How do you prevent silent fallback during evaluation?** `evaluate.py` catches `(FileNotFoundError, ValueError)` from `SACPolicy` and records `sac_status = "Skipped — ..."`.
6. **How do you prevent inference from mutating model weights?** `SACPolicy.act()` runs under `torch.inference_mode()` with `.eval()` models; verified by weight-equality tests.
7. **Why does CI run on CPU without GPU?** All unit, integration, and reliability tests are fast on CPU (~1 min) and require no specialized hardware.
8. **Why use a Python `["3.11", "3.13"]` CI matrix?** It matches `requirements.txt` and catches Python-version-specific syntax or wheel issues early.
9. **Why set `timeout-minutes: 15` in CI?** Prevents hung tests or accidental long training runs from wasting runner minutes.
10. **How do you ensure `Trainer._validate()` doesn't leave models in `.eval()` mode?** A `try/finally` block restores `actor.training` and `encoder.training`.
11. **What prevents memory leaks in `Trainer.log_events`?** `log_events` is capped at 100 entries (`pop(0)`).
12. **What prevents unbounded replay memory growth?** `ReplayBuffer` uses `collections.deque(maxlen=200000)`.
13. **Why test `10` consecutive SAC updates instead of just `1`?** Repeated updates catch accumulating gradient/target/alpha drift and `NaN` propagation.
14. **How are train, validation, and test seeds separated?** Train: `42, 43, 44`; Val: `500..504`; Test: `2000..2099` (`docs/EXPERIMENT_PROTOCOL.md`).
15. **How do you verify no large checkpoints or reports leak into Git?** `.gitignore` excludes `checkpoints/` and `reports/`, and `git status` is checked before every commit.

## Section B — 10 Debugging Scenarios
16. **`ValueError: Incompatible checkpoint ... model_arch`** — You pointed a `fusion_sac_v1` loader at an `mlp_sac_v1` directory (or vice versa).
17. **`FileNotFoundError: Checkpoint directory ... not found`** — Directory path doesn't exist; train first with `python main.py`.
18. **`ValueError: Corrupt or unreadable metadata`** — `metadata.json` was truncated or edited into invalid JSON.
19. **`NaN` in `MissionTransformer` on all-dead batch** — Would happen if `src_key_padding_mask` were all `True`; fixed by unmasking token 0 temporarily for all-dead rows.
20. **Wrong `SwarmGNN` neighbors after `MetaAdapter`** — Would happen if k-NN used FiLM-scaled coordinates instead of raw `states[..., 0:2]`.
21. **Encoder weights changing during Actor-only step** — Indicates missing `.detach()` on `s_fused` before `actor.sample()`.
22. **`log_alpha` dropping to `0`** — Check `self.alpha` property clamps `log_alpha.exp()` at `min=0.05`.
23. **`SwarmEnv` mismatch across two runs** — Check `seed` is passed to both `SwarmEnv(seed=...)` and `reset(seed=...)`.
24. **Shape error `(B*6, 20)` in `FusionEncoder`** — Someone called `buf.sample()` instead of `buf.sample_swarm()`.
25. **Leftover `.tmp` files in checkpoint dir** — Indicates a previous process was killed mid-save; safe because target files were not overwritten.

## Section C — 10 Checkpoint & Training-Resume Questions
26. **What files are in a `fusion_sac_v1` best checkpoint?** `actor_trained.pth`, `critic_trained.pth`, `encoder_trained.pth`, `metadata.json`.
27. **What extra files are in `latest/`?** `training_state.pt`, `replay_buffer.pt`, and `metadata.json`.
28. **Which version number identifies `fusion_sac_v1` vs `mlp_sac_v1`?** `version: 5` vs `version: 4`.
29. **What RNG states are saved in `latest/`?** Python `random`, NumPy `np.random`, PyTorch `torch.get_rng_state()`, and `env.rng.bit_generator.state`.
30. **Why save `encoder_target` and `critic_target` in `latest/`?** So Polyak-averaged targets resume seamlessly without resetting to online weights.
31. **Why validate `gnn_config` and `transformer_config` in `metadata.json`?** Changing `k=3` or `num_heads=4` alters tensor shapes or semantics even if `fused_dim=148` stays the same.
32. **Why keep `best` and `latest` separate?** `best` holds the highest validation snapshot; `latest` holds the most recent resumable state.
33. **How does `SACPolicy` know which architecture to instantiate?** `read_checkpoint_metadata(checkpoint_dir)` inspects `model_arch` before building the network.
34. **Can you resume an `mlp_sac_v1` `latest/` checkpoint with `--model-arch fusion_sac_v1`?** No; `load_training_state` raises `ValueError`.
35. **Why `os.replace(tmp, target)` instead of `os.rename`?** `os.replace` atomically overwrites existing files on both Windows and Linux.

## Section D — 10 Masking & Numerical-Stability Questions
36. **How does `MetaAdapter` exclude dead drones?** Multiplies `states * mask_f` before summing and divides by `alive_count.clamp(min=1.0)`.
37. **Why clamp `alive_count` at `1.0`?** Prevents `0 / 0 = NaN` when all 6 drones are dead.
38. **How does `SwarmGNN` handle 1 alive drone?** `nbr_valid` is all `False`, `agg` is `0.0`, and output is masked by `alive_mask`.
39. **Why add `1e-8` inside `sqrt` in `SwarmGNN`?** Prevents infinite gradient `1 / (2 * sqrt(0))` when two drones overlap at the exact same position.
40. **How does `SwarmGNN` break equal-distance ties?** `torch.sort(scores, dim=-1, stable=True)` breaks ties deterministically by neighbor index.
41. **Why clamp `log_std` to `[-5, 2]`?** Prevents Gaussian variance from collapsing to 0 or exploding to infinity.
42. **Why add `1e-6` inside `log(1 - action^2 + 1e-6)`?** Prevents `log(0) = -inf` when `tanh(raw)` saturates at `±1.0`.
43. **Why clip gradient norms at `1.0`?** Bounds worst-case step size from large TD errors.
44. **What does `d = self.env.terminated` mask in Bellman targets?** `(1.0 - d_flat)` zeroes future discounted rewards for terminated drones.
45. **How do we verify dead-drone isolation?** Perturb dead drone inputs with large values (`999.0` / `-77.0`) and assert alive-drone outputs are unchanged within `1e-6`.
