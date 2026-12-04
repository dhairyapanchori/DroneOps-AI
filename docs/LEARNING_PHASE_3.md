# Learning Phase 3 — How FusionEncoder Integrates with Shared SAC

This guide explains the complete `fusion_sac_v1` reinforcement learning system in plain, beginner-friendly language.

---

## 1. What Changed from Prompt 2

In Prompt 2, `MetaAdapter`, `SwarmGNN`, `MissionTransformer`, and `FusionEncoder` were standalone PyTorch modules tested on dummy tensors and single environment steps. In Prompt 3:
- `FusionEncoder` is wired directly into `Trainer` (`training/trainer.py`) as `model_arch="fusion_sac_v1"`.
- Both `mlp_sac_v1` (20-D baseline) and `fusion_sac_v1` (148-D representation-SAC) are selectable via `--model-arch`.
- Version-5 checkpoints (`utils/checkpoints.py`) save and restore `actor`, `critic`, `encoder`, target networks, optimizers, `log_alpha`, RNG states, and `replay_buffer`.
- `SACPolicy` (`evaluation/policies.py`) auto-detects `fusion_sac_v1` vs `mlp_sac_v1` checkpoints for evaluation.

---

## 2. Core Concepts Explained Simply

1. **Why the Actor receives 148 dimensions:** Instead of acting on only its own 20-D local sensor vector, each drone receives `[20 adapted ego + 64 local GNN + 64 global Transformer] = 148` numbers summarizing itself, its 3 nearest teammates, and the whole swarm.
2. **Why the Critic receives 150 inputs:** A Q-function evaluates *(state, action)* pairs: `148` state representation features + `2` continuous acceleration actions `(ax, ay)` = `150` inputs.
3. **What a shared policy means:** All 6 drones use the exact same `SACActorNet` weights (`148 → 256 → 256 → 128 → 2`). Sharing parameters gives 6× more experience per step and keeps the swarm homogeneous.
4. **How the Actor produces acceleration:** The Actor outputs a Gaussian mean and clamped `log_std` (`[-5, 2]`), samples via the reparameterization trick (`mean + std * eps`), and applies `tanh` so actions always lie in `[-1, 1]`.
5. **How twin Critics estimate value:** Two independent Q-networks (`Q1` and `Q2`) predict expected discounted return. Taking `min(Q1_target, Q2_target)` prevents optimistic overestimation bias.
6. **What the replay buffer stores:** Each entry stores one full swarm transition `(s, a, r, ns, done)` with shapes `(6, 20)`, `(6, 2)`, `(6,)`, `(6, 20)`, `(6,)`. `sample_swarm(256)` returns `(256, 6, ...)` so the GNN and Transformer still see all 6 drones together before flattening.
7. **How the Bellman target works:** `y = r + gamma * (1 - done) * (min(Q1_target, Q2_target) - alpha * log_pi)`. Dead/terminated drones have `done = 1`, so their future value term is `0`.
8. **What entropy `alpha` does:** `alpha` balances exploration (randomness) vs. exploitation (high Q-value). It is automatically tuned toward `target_entropy = -2.0` and clamped at `alpha_min = 0.05`.
9. **What target networks do:** `encoder_target` and `critic_target` are slow-moving copies (`requires_grad=False`) used only to compute stable Bellman targets `y`.
10. **What Polyak averaging means:** After each update, target weights move slightly toward online weights: `target = 0.005 * online + 0.995 * target`.
11. **How Critic loss trains the 3 representation modules:** `critic_opt` owns both `self.critic.parameters()` and `self.encoder.parameters()`. When `c_loss.backward()` runs, gradients flow from `Q1/Q2` back through the 148-D representation into `MetaAdapter`, `SwarmGNN`, and `MissionTransformer`.
12. **Why Actor features are detached:** In the Actor step, we pass `s_fused.detach()`. If Actor gradients also updated `FusionEncoder`, the Critic's input features would shift for policy-only reasons and destabilize Q-learning.
13. **What a gradient is in this project:** A vector of partial derivatives telling each weight how to nudge itself to reduce `c_loss`, `a_loss`, or `alpha_loss`.
14. **What happens during one SAC update:** (a) Sample `(256, 6, ...)`; (b) Compute `q_target` using `encoder_target`, `actor`, `critic_target`; (c) Update `critic + encoder` via `c_loss`; (d) Detach `s_fused`, freeze `critic`, update `actor` via `a_loss`; (e) Update `log_alpha`; (f) Polyak-update `critic_target` and `encoder_target`.
15. **How checkpointing and resuming work:** `save_checkpoints` writes `actor_trained.pth`, `critic_trained.pth`, `encoder_trained.pth`, and `metadata.json` (`version=5`). `save_training_state` writes `latest/training_state.pt` (all models, targets, optimizers, `log_alpha`, RNGs) and `latest/replay_buffer.pt` for exact resumption.

---

## 3. Detailed Tensor Shape Walkthrough (`B = 256, N = 6`)

| Stage | Tensor | Shape | Notes |
|---|---|---|---|
| Replay sample | `s, ns` | `(256, 6, 20)` | Preserves 6-drone swarm grouping |
| Replay sample | `a` | `(256, 6, 2)` | Per-drone `(ax, ay)` |
| Replay sample | `r, d` | `(256, 6)` | Scaled reward & termination |
| Alive mask | `s_mask, ns_mask` | `(256, 6)` | `states[..., 5] > 0.5` |
| MetaAdapter | `adapted` | `(256, 6, 20)` | FiLM-modulated, dead zeroed |
| SwarmGNN (parallel) | `gnn` | `(256, 6, 64)` | Uses `s[..., 0:2]` for k-NN |
| MissionTransformer (parallel) | `trans` | `(256, 6, 64)` | Padding-masked self-attention |
| FusionEncoder | `s_fused` (before flatten) | `(256, 6, 148)` | `[adapted, gnn, trans]` |
| Flatten for SAC | `s_fused_flat` | `(1536, 148)` | `256 * 6 = 1536` drone samples |
| Actor output | `a_new, logp_new` | `(1536, 2)`, `(1536, 1)` | Bounded `[-1, 1]` |
| Critic input | `[s_fused_flat, a_flat]` | `(1536, 150)` | `148 + 2 = 150` |
| Critic output | `q1, q2` | `(1536, 1)` | Scalar Q-value per drone |
