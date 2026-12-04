# Interview Q&A — Phase 3: Fusion-SAC Integration

All answers are grounded directly in the `DroneOps-AI` codebase.

## File Navigation Guide

| Component | Exact File |
|---|---|
| Config & constants | [utils/config.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/utils/config.py) |
| MetaAdapter (FiLM) | [ml/meta/meta_adapter.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/meta/meta_adapter.py) |
| SwarmGNN (k-NN) | [ml/gnn/swarm_gnn.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/gnn/swarm_gnn.py) |
| MissionTransformer | [ml/transformer/mission_transformer.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/transformer/mission_transformer.py) |
| FusionEncoder | [ml/representation/fusion_encoder.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/representation/fusion_encoder.py) |
| Shared Actor | [ml/marl/actor.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/marl/actor.py) |
| Twin Critics | [ml/marl/critic.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/marl/critic.py) |
| ReplayBuffer | [utils/replay_buffer.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/utils/replay_buffer.py) |
| Checkpoints | [utils/checkpoints.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/utils/checkpoints.py) |
| SAC Trainer | [training/trainer.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/training/trainer.py) |
| CLI Entrypoint | [main.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/main.py) |
| Eval Policy Wrapper | [evaluation/policies.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/evaluation/policies.py) |

---

## Section A — 15 Foundational Questions

1. **What problem does `fusion_sac_v1` solve over `mlp_sac_v1`?**
   - *Spoken:* It gives each drone structured awareness of its 3 closest neighbors and the whole swarm before choosing acceleration, instead of relying only on a 20-D local vector.
   - *Technical:* `FusionEncoder` combines FiLM context modulation (`20`), edge-aware k-NN message passing (`64`), and global self-attention (`64`) into a `148`-D permutation-equivariant state representation.
2. **Why do all 6 drones share one Actor network?**
   - *Spoken:* The drones are homogeneous, so sharing one policy gives 6× the training samples per environment step and generalizes across drone slots.
   - *Technical:* `SACActorNet(148, 2)` processes `(B * 6, 148)` identically without per-ID weights.
3. **What does the `148`-D representation consist of?**
   - *Spoken:* 20 adapted ego features, 64 local GNN features, and 64 global Transformer features.
   - *Technical:* Exact concatenation `[adapted_20, gnn_64, transformer_64]` in `FusionEncoder.forward`.
4. **Why does the Critic take 150 inputs while the Actor takes 148?**
   - *Spoken:* The Actor maps state to action, while the Critic scores a state-action pair, so it needs the 2-D action appended.
   - *Technical:* `SACCriticNet.forward` concatenates `state (148)` and `action (2)` along `dim=-1`.
5. **What are the two action outputs?**
   - *Spoken:* Normalized 2D acceleration `(ax, ay)` bounded in `[-1, 1]`.
   - *Technical:* `Drone.step_substep` integrates `ctrl * 0.2 * dt_frac` into velocity clipped to `[-3, 3]`.
6. **Why do we use `tanh` on the Actor output?**
   - *Spoken:* To smoothly squash unbounded Gaussian samples into valid `[-1, 1]` motor commands.
   - *Technical:* `SACActorNet.sample` applies `torch.tanh(raw)` and subtracts `log(1 - action^2 + 1e-6)` from the Gaussian log-prob.
7. **What is the replay buffer storing?**
   - *Spoken:* Full 6-drone transitions `(state, action, reward, next_state, done)` from past steps.
   - *Technical:* `ReplayBuffer(200000)` stores tuples of `(6, 20), (6, 2), (6,), (6, 20), (6,)`.
8. **Why do we have `WARMUP_STEPS = 1000`?**
   - *Spoken:* To fill the replay buffer with diverse random experiences before starting gradient updates.
   - *Technical:* `Trainer._update()` returns `(None, None, None, None)` until `len(self.buf) >= 1000`.
9. **What is `GAMMA = 0.99`?**
   - *Spoken:* The discount factor controlling how much future rewards matter compared to immediate rewards.
   - *Technical:* Scales the bootstrapped target value `GAMMA * (1.0 - d_flat) * q_next`.
10. **What does `d = self.env.terminated` mean in the Bellman target?**
    - *Spoken:* It tells the Critic whether a drone died or finished, so dead drones don't expect future rewards.
    - *Technical:* Per-drone termination `(1.0 - d_flat)` zeroes future bootstrapped Q-values for terminated drones.
11. **Why do we keep `mlp_sac_v1` runnable?**
    - *Spoken:* So we have an untouched, reproducible baseline for fair A/B comparisons.
    - *Technical:* `Trainer(..., model_arch="mlp_sac_v1")` preserves the exact `20`-D pipeline and version-4 checkpoints.
12. **How do you select between baseline and upgraded models from CLI?**
    - *Spoken:* Pass `--model-arch mlp_sac_v1` or `--model-arch fusion_sac_v1` to `main.py`.
    - *Technical:* `main.py` validates against `SUPPORTED_MODEL_ARCHS` and sets default checkpoint dir accordingly.
13. **What does `SACPolicy` do during evaluation?**
    - *Spoken:* It reads `metadata.json`, loads the matching Actor (and FusionEncoder if needed), and outputs deterministic actions.
    - *Technical:* Calls `actor.deterministic(...)` under `torch.inference_mode()` and zeros dead-drone actions.
14. **Why is `REWARD_SCALE = 5.0` used when storing transitions?**
    - *Spoken:* Dividing rewards by 5 keeps Q-values in a well-conditioned numerical range for neural networks.
    - *Technical:* `self.buf.add(s, a, r / REWARD_SCALE, ns, term_arr)` in `Trainer.train()`.
15. **What is `TAU = 0.005`?**
    - *Spoken:* The slow blending rate used to update target networks toward online networks each step.
    - *Technical:* `pt.data.copy_(0.005 * po.data + 0.995 * pt.data)` in `Trainer._soft_update`.

---

## Section B — 15 Advanced SAC Questions

16. **Why does SAC use two Q-networks (`Q1` and `Q2`)?**
    - *Spoken:* Taking the minimum of two independent Critics reduces optimistic overestimation bias in Bellman targets.
    - *Technical:* `torch.min(q1_next, q2_next)` prevents the Actor from exploiting positive Q-approximation noise.
17. **Why does `q1_only` suffice for the Actor loss?**
    - *Spoken:* We only need one differentiable Q-estimate to push the policy toward higher-value actions, cutting compute in half.
    - *Technical:* `SACCriticNet.q1_only(s_fused_det, a_new)` avoids running `q2` during the policy gradient step.
18. **What is the tanh Jacobian correction in `SACActorNet.sample`?**
    - *Spoken:* Because `tanh` squashes the Gaussian tail, we adjust the log-probability so entropy estimates stay mathematically exact.
    - *Technical:* Change-of-variables formula subtracts `sum(log(1 - tanh(raw)^2 + 1e-6))`.
19. **How does automatic entropy tuning (`alpha`) work?**
    - *Spoken:* If the policy becomes too deterministic, `alpha` rises to encourage exploration; if it's too random, `alpha` drops.
    - *Technical:* Optimizes `alpha_loss = (-log_alpha * (logp + target_entropy)).mean()` toward `target_entropy = -2.0`, clamped at `alpha_min = 0.05`.
20. **Why is `alpha_min = 0.05` enforced?**
    - *Spoken:* It prevents exploration from collapsing completely to zero late in training.
    - *Technical:* `self.log_alpha.exp().clamp(min=0.05)` guarantees a non-zero entropy floor.
21. **Why does `critic_opt` train `FusionEncoder` instead of `actor_opt`?**
    - *Spoken:* The Critic sees grounded reward targets, so training the encoder with Critic loss produces stable, value-aligned representations.
    - *Technical:* `critic_opt = Adam(list(critic.parameters()) + list(encoder.parameters()))` while `actor_opt` only updates `actor`.
22. **Why must we freeze `critic.parameters()` during `a_loss.backward()`?**
    - *Spoken:* So PyTorch doesn't waste compute or accumulate policy gradients onto Critic weights.
    - *Technical:* Temporarily setting `requires_grad_(False)` on `self.critic` lets gradients flow *through* `Q1` into `a_new -> actor` without writing `.grad` on `critic`.
23. **Why do we also maintain `encoder_target` alongside `critic_target`?**
    - *Spoken:* If `critic_target` used the fast-changing online encoder, Bellman targets would still jump around every step.
    - *Technical:* `ns_fused = self.encoder_target(ns, ns_mask)` keeps next-state representations synchronized with `critic_target` via `tau=0.005`.
24. **Why is `next_a` sampled from the online `actor` rather than a target actor?**
    - *Spoken:* SAC is stochastic and uses current policy entropy in the target, so it samples `next_a` from the current Actor without gradients.
    - *Technical:* Standard Haarnoja et al. (2018) SAC formulation under `torch.no_grad()`.
25. **Why do we update `2` times every `4` environment steps (`UPDATE_EVERY=4, UPDATES_PER_STEP=2`)?**
    - *Spoken:* It keeps a balanced 0.5 gradient-to-environment-step ratio and reduces CPU overhead.
    - *Technical:* Preserves baseline `trainer.py` update cadence for fair architecture comparison.
26. **Why do we clip gradient norms at `1.0`?**
    - *Spoken:* To prevent occasional large TD-errors from causing exploding updates in the GNN/Transformer/MLP weights.
    - *Technical:* `clip_grad_norm_(..., 1.0)` on both `critic + encoder` and `actor` steps.
27. **Why do we validate on fixed `VAL_SEEDS = [500..504]` at Phase 3 difficulty?**
    - *Spoken:* Training rewards fluctuate with curriculum difficulty, so a fixed validation set lets us reliably save the best model snapshot.
    - *Technical:* `Trainer._validate()` evaluates deterministically on 5 seeds at `curriculum_ep = 225`.
28. **Why is `log_alpha` stored without `requires_grad` in `save_latest` and copied in `resume_from`?**
    - *Spoken:* So loading a checkpoint preserves `log_alpha` as a leaf parameter tracked by `alpha_opt`.
    - *Technical:* `with torch.no_grad(): self.log_alpha.copy_(state["log_alpha"])` preserves the optimizer parameter reference.
29. **Why is `replay_buffer.pt` saved in `latest/` for resume?**
    - *Spoken:* Off-policy SAC depends heavily on its replay buffer; resuming without it would cause a distribution shock.
    - *Technical:* `Trainer.resume_from` restores `buf`, all 4 RNG states, optimizers, and target networks.
30. **Why don't we tune hyperparameters simultaneously with adding `FusionEncoder`?**
    - *Spoken:* Changing two things at once makes it impossible to know whether the new architecture or a tuned learning rate caused any difference.
    - *Technical:* Keeps `lr=3e-4`, `batch=256`, `gamma=0.99`, `tau=0.005` fixed for controlled ablation.

---

## Section C — 10 Tensor-Shape & Gradient-Flow Questions

31. **What shape does `ReplayBuffer.sample_swarm(256)` return?** `(256, 6, 20)` states, `(256, 6, 2)` actions, `(256, 6)` rewards, `(256, 6, 20)` next_states, `(256, 6)` dones.
32. **Why can't we call `ReplayBuffer.sample(256)` for `fusion_sac_v1`?** `sample()` flattens to `(1536, 20)` immediately, losing which 6 drones belong to the same swarm step.
33. **When is the 6-drone axis flattened in `_update_fusion`?** Only *after* `FusionEncoder` outputs `(B, 6, 148)`, via `.reshape(-1, 148)` -> `(B*6, 148)`.
34. **What happens if `s_fused` is NOT detached before `actor.sample(...)`?** `a_loss.backward()` would compute gradients on `encoder` and `actor_opt` doesn't step them (or if it did, it would corrupt Q-features).
35. **How do gradients reach `MetaAdapter` from `c_loss`?** `c_loss -> Q1/Q2 -> s_fused -> [adapted, gnn(adapted), trans(adapted)] -> MetaAdapter`.
36. **Why does `SwarmGNN` receive `positions=states_3d[..., 0:2]` separately from `adapted`?** So k-NN Euclidean distances use true undistorted coordinates rather than FiLM-scaled coordinates.
37. **What shape does `self.critic.q1_only(s_fused_det, a_new)` return?** `(B * 6, 1)` = `(1536, 1)` for `BATCH=256`.
38. **Why do we reshape `r` and `d` to `(-1, 1)`?** To match `(B * 6, 1)` returned by `critic_target` and `next_logp`.
39. **How are dead drones handled during `SACPolicy.act()`?** `actions[~alive] = 0.0` explicitly zeroes dead-drone controls after `actor.deterministic(features)`.
40. **Which optimizers exist in `fusion_sac_v1`?** `actor_opt` (`actor`), `critic_opt` (`critic + encoder`), and `alpha_opt` (`log_alpha`).

---

## Section D — 10 Debugging & Failure Scenario Questions

41. **What happens if you try to load an `mlp_sac_v1` checkpoint into `fusion_sac_v1`?** `_validate_metadata` raises `ValueError` due to `model_arch` and `actor_input_dim` mismatch.
42. **What if a checkpoint has `version=4` metadata without `fused_dim`?** `expected_model_arch="fusion_sac_v1"` catches the missing keys and rejects it cleanly.
43. **What if all 6 drones die in a `next_state` inside a replay batch?** `MissionTransformer` unmasks token 0 temporarily to avoid `softmax(-inf) = NaN` and multiplies output by `0.0`.
44. **What if `c_loss` becomes `NaN` during training?** Check `states` for non-finite inputs (`FusionEncoder` raises `ValueError` on `NaN`/`Inf`), gradient clipping (`1.0`), and `1e-8` inside `SwarmGNN`'s `sqrt`.
45. **What if `alpha` drops to `0`?** `self.log_alpha.exp().clamp(min=0.05)` prevents `alpha` from ever falling below `0.05`.
46. **What if `encoder_target` isn't updated?** `next_a` and `critic_target` evaluate stale next-state embeddings; verify `_soft_update(self.encoder, self.encoder_target)` runs every `_update_fusion()`.
47. **What if `critic_target` accidentally shares memory with `critic`?** Verify `self.critic is not self.critic_target` (we use `copy.deepcopy`).
48. **What if dead drones leak into `MetaAdapter` context?** Masked mean zeroes dead rows before summing and divides by `alive_count.clamp(min=1.0)`.
49. **What if `SwarmEnv.step()` receives actions outside `[-1, 1]`?** `SACActorNet` applies `tanh`, and `SACPolicy.act()` also clips to `[-1.0, 1.0]`.
50. **What if `resume_from` is called with a mismatched `--model-arch`?** `load_training_state(..., expected_model_arch=self.model_arch)` raises `ValueError` before mutating trainer state.
