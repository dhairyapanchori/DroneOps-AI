# Learning Phase 2 — Understanding MetaAdapter, SwarmGNN, MissionTransformer & FusionEncoder

This guide explains the new swarm representation stack in plain, interview-ready language without unnecessary jargon.

---

## 1. The Big Picture: Why 3 Modules?

Think of a 6-drone rescue team:
1. **MetaAdapter** checks the overall mood/condition of the surviving team (e.g., "most drones are low on battery" or "half the team is down") and adjusts how each drone reads its own sensors.
2. **SwarmGNN** looks at each drone's **3 closest neighbors** and shares exact relative `(dx, dy, distance)` geometry so nearby drones don't collide.
3. **MissionTransformer** acts like a **team radio channel** where every alive drone can listen to every other alive drone across the whole map, even far away.
4. **FusionEncoder** glues all three views together into a **148-number summary** (`20 + 64 + 64`) for each drone.

---

## 2. Module-by-Module Guide

### 2.1 `MetaAdapter` (Swarm-Context FiLM)
- **Real-world analogy:** A team briefing before a play — depending on how tired the whole squad is, every player dials up or dials down how much they care about speed vs. caution.
- **Input → Output:** `(B, 6, 20)` + `alive_mask (B, 6)` → `(B, 6, 20)`.
- **What happens inside:**
  1. Average the 20-D sensor vectors of **only the alive drones** (`context`, 20 numbers).
  2. Pass `context` through a small MLP (`20 → 64 → 64`).
  3. Predict a `scale` (bounded between `0.5` and `1.5` via `sigmoid + 0.5`) and a `shift`.
  4. Modulate each drone: `adapted = state * scale + shift`, then zero out dead drones.
- **Why it is useful:** The same local sensor reading means something different when all 6 drones are healthy vs. when 3 drones have failed.
- **Small numerical example:** If a drone's normalized battery is `0.8`, `scale = 1.2`, and `shift = -0.1`, then `adapted = 0.8 * 1.2 - 0.1 = 0.86`. If that drone is dead, output is `0.0`.
- **Interview questions:**
  - *Why bound `scale` to `(0.5, 1.5)`?* So the adapter can amplify or dampen features smoothly without flipping signs or exploding activations early in training.
  - *Tricky follow-up: Is this MAML (Model-Agnostic Meta-Learning)?* No! There is no inner-loop gradient step or few-shot task adaptation. It is **FiLM** (Feature-wise Linear Modulation) conditioned on the current swarm mean.
- **Common mistake:** Averaging over all 6 slots instead of masking out dead drones — dead drones' zeros (or stale values) would dilute the team context.

### 2.2 `SwarmGNN` (Edge-Aware k-NN Graph Neural Network)
- **Real-world analogy:** Looking out the window at the 3 closest cars next to you on a highway — you care most about their exact relative `(dx, dy)` and distance, not a car 5 miles away.
- **Input → Output:** `(B, 6, 20)` + `alive_mask (B, 6)` (+ raw positions) → `(B, 6, 64)`.
- **What happens inside:**
  1. For each alive drone, find up to its `k = 3` nearest **alive** neighbors (no self-loops, no dead drones).
  2. Compute 3 edge features per neighbor: normalized `rel_x`, `rel_y`, and Euclidean `rel_dist`.
  3. Run 2 rounds of message passing: combine `[my_embedding, neighbor_embedding, edge_features]`, run through an MLP, average over valid neighbors, and add a residual update + `LayerNorm`.
- **Why it is useful:** Gives every drone explicit spatial awareness of nearby teammates for collision avoidance and local spacing.
- **Small numerical example:** Drone 0 is at `(0.0, 0.0)` and alive Drone 1 is at `(0.4, 0.0)` (normalized). Their scaled edge is `rel_x = 0.2, rel_y = 0.0, rel_dist = 0.2`. Dead Drone 2 at `(0.1, 0.0)` is skipped completely.
- **Interview questions:**
  - *Why use k-NN instead of a fully connected graph?* Every drone only needs local geometric messages from its closest neighbors; keeping `k=3` focuses capacity on collision-relevant teammates and scales cleanly.
  - *Tricky follow-up: Why pass raw positions to k-NN instead of MetaAdapter's output?* Because FiLM applies a different scale to `x` and `y`, which would stretch distances unevenly along X vs. Y.
- **Common mistake:** Dividing by `k=3` even when only 1 neighbor is alive — we divide by the actual count of valid neighbors (`clamp(min=1.0)`).

### 2.3 `MissionTransformer` (Global Self-Attention)
- **Real-world analogy:** A group huddle where every player listens to everyone else's status and decides who has relevant information right now, regardless of where they stand on the field.
- **Input → Output:** `(B, 6, 20)` + `alive_mask (B, 6)` → `(B, 6, 64)`.
- **What happens inside:**
  1. Project each drone from `20 → 64` (1 token per drone, **no** index positional encoding).
  2. Run 2 Transformer encoder layers (`4` heads, `ff_dim=128`) with `src_key_padding_mask = ~alive_mask` so dead drones get zero attention.
  3. Project `64 → 64` and zero out dead drones.
- **Why it is useful:** Captures long-range coordination (e.g., which distant drone is already heading toward a target).
- **Small numerical example:** If Drones 0 and 5 are alive and Drones 1–4 are dead, the attention matrix for Drone 0 puts weight only on `{0, 5}` and exact `0.0` weight on `{1, 2, 3, 4}`.
- **Interview questions:**
  - *Why NO positional encoding?* Drones are interchangeable teammates; adding index encodings (`drone_0`, `drone_1`, ...) would break permutation equivariance.
  - *Tricky follow-up: What happens in PyTorch if all 6 drones are dead?* `softmax` over all `-inf` masked keys produces `NaN`! We guard this by temporarily unmasking token 0 for all-dead rows and multiplying the final output by `alive_mask = 0`.
- **Common mistake:** Forgetting that PyTorch's `src_key_padding_mask` expects `True` for **ignored** (dead) tokens and `False` for **valid** (alive) tokens.

### 2.4 `FusionEncoder` (Parallel Fusion)
- **Real-world analogy:** Combining your own dashboard gauges (`20`), your proximity radar (`64`), and your team radio (`64`) into one `148`-number decision briefing.
- **Input → Output:** `(B, 6, 20)` + `alive_mask (B, 6)` → `(B, 6, 148)`.
- **Why parallel?** `SwarmGNN` and `MissionTransformer` both read the `MetaAdapter` output independently so local geometry and global attention complement each other instead of one bottlenecking the other.

---

## 3. Five Comprehension Questions & Answers

1. **Q: Why do we keep the 20-D adapted features in the final 148-D vector instead of only using the 64+64=128 outputs?**  
   **A:** Message passing and self-attention mix information across drones. Keeping the 20-D ego features guarantees each drone still has direct, unblurred access to its own velocity, obstacle direction, and assigned target.

2. **Q: What does "permutation equivariant" mean here, and why does it matter?**  
   **A:** If you swap Drone 1 and Drone 4 in the input array (and swap their alive flags), the output rows for Drone 1 and Drone 4 swap identically without changing their values. This prevents the policy from overfitting to arbitrary drone IDs.

3. **Q: Why can't we flatten `(B, 6, 20)` into `(B, 120)` before the GNN/Transformer?**  
   **A:** Both `SwarmGNN` and `MissionTransformer` operate on per-drone nodes/tokens. Flattening early would destroy the 6-drone structure and break permutation equivariance.

4. **Q: How does `SwarmGNN` handle a drone that has only 1 alive teammate when `k=3`?**  
   **A:** `nbr_valid` is `[True, False, False]`, so the two missing slots are masked to zero and the mean aggregation divides by `1`, not `3`.

5. **Q: Are the existing MLP-SAC checkpoints (`checkpoints/final_simple_seed42`) broken by this code?**  
   **A:** No. All new modules live in separate packages (`ml/meta`, `ml/gnn`, `ml/transformer`, `ml/representation`) and `STATE_DIM=20` / `MODEL_ARCH="mlp_sac_v1"` are unchanged.
