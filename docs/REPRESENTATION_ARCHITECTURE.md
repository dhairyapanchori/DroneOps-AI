# DroneOps AI — Swarm Representation Architecture

**Branch:** `feature/representation-fusion`  
**Phase:** Prompt 2 (Representation Stack — Pre-SAC Integration)  
**Target Output:** `(B, 6, 148)` per-drone fused representation

---

## 1. Why We Added These Three Modules

In the baseline `mlp_sac_v1` architecture, each drone acts using only its own 20-dimensional local observation vector (`pos`, `vel`, `energy`, `alive`, 5 sorted neighbor distances, nearest neighbor direction, nearest obstacle distance/direction, assigned target distance/direction/validity). An MLP acting on a single 20-D vector has no structured mechanism to:
- adapt feature scaling to the current global swarm state (e.g., low-energy or high-attrition phases),
- exchange vector messages with its nearest physical neighbors using explicit relative geometry, or
- attend globally across all surviving teammates regardless of distance.

Adding `MetaAdapter`, `SwarmGNN`, and `MissionTransformer` builds a **permutation-equivariant, alive-masked 148-D representation** for every drone before the Actor and Critic make decisions (to be integrated into SAC in Prompt 3).

---

## 2. Pipeline & Exact Tensor Shapes

```
raw_states: (B, 6, 20) + alive_mask: (B, 6)
    │
    ▼
MetaAdapter (FiLM) ──────────────────────────► adapted: (B, 6, 20)
    │
    ├──────────────────► SwarmGNN (k=3, 2 layers) ──────► gnn: (B, 6, 64)
    │                    (uses raw pos[..., 0:2] for k-NN)
    │
    └──────────────────► MissionTransformer (2 layers) ─► trans: (B, 6, 64)
                         (parallel, no pos encoding)
    │
    ▼
Concatenate [adapted_20, gnn_64, trans_64] ──► fused: (B, 6, 148)
```

- **Number of drones:** `6` (preserved throughout; never flattened before representation fusion completes)
- **Future SAC Actor input:** `148`
- **Future SAC Critic input:** `148 + 2 = 150`

---

## 3. Module Breakdown

### 3.1 `MetaAdapter` (`ml/meta/meta_adapter.py`)
- **What it does:** Adapts each drone's 20-D features conditioned on the current alive swarm summary.
- **What FiLM means:** *Feature-wise Linear Modulation* — a conditioning network predicts a per-feature scale $\gamma$ and shift $\beta$ from context, and modulates features as $x' = x \odot \gamma + \beta$.
- **How it works:**
  1. Masks out dead drones and computes the masked mean over alive drone observations: `(B, 20)`. (If all drones are dead, the mean is `0.0`.)
  2. Passes the context through a `20 → 64 → 64` MLP with ReLU activations.
  3. Predicts `scale = sigmoid(scale_head) + 0.5` (bounded in `(0.5, 1.5)`) and `shift = shift_head` (`64 → 20` each).
  4. Applies `adapted = (states * scale + shift) * alive_mask`.
- **Important note:** This is a swarm-context-conditioned FiLM adapter, **not** MAML or few-shot meta-learning.

### 3.2 `SwarmGNN` (`ml/gnn/swarm_gnn.py`)
- **What a graph node and edge represent:**
  - **Node:** Each alive drone $i \in \{0, \dots, 5\}$, initialized from its 20-D adapted features projected to `64` dims (`Linear(20, 64) + LayerNorm + ReLU`).
  - **Edge $(i \leftarrow j)$:** Directed connection from up to $k=3$ nearest alive teammates $j \neq i$ (determined from raw normalized positions `states[..., 0:2]` with deterministic `stable=True` sorting).
  - **Edge features (`3` dims):** `[rel_x, rel_y, rel_dist]`, where `rel_xy = (pos_j - pos_i) * 0.5` (normalized by `2 * WORLD_BOUND`) and `rel_dist = sqrt(rel_x^2 + rel_y^2 + 1e-8)`.
- **How messages are passed and aggregated:**
  1. For each of `2` rounds, gather neighbor embeddings $h_j$ and form `[h_i, h_j, edge_ij]` (`131` dims).
  2. Pass through an edge-aware message MLP (`131 → 64 → 64`).
  3. Zero invalid/dead edges and compute alive-masked mean aggregation over valid neighbors.
  4. Apply a residual MLP update (`128 → 64 → 64`) with `LayerNorm(h_i + delta)` and multiply by `alive_mask`.

### 3.3 `MissionTransformer` (`ml/transformer/mission_transformer.py`)
- **What self-attention does:** Treats each drone as one token (`20 → 64`) and lets every alive drone attend to every other alive drone across the entire swarm in 2 Transformer encoder layers (`4` heads, `ff_dim=128`, `dropout=0.0`).
- **What Query, Key, and Value mean:**
  - **Query ($Q$):** What information a drone is looking for from teammates.
  - **Key ($K$):** What summary/role a teammate advertises to match against Queries.
  - **Value ($V$):** The actual feature payload transferred when attention weight $\text{softmax}(QK^T / \sqrt{d_k})$ is high.
- **Masking & equivariance:** Uses `src_key_padding_mask = ~alive_mask` so dead drones receive zero attention weight, guards all-dead batches against softmax `NaN`s by unmasking token 0 temporarily and zeroing all dead outputs at the end, and omits index-tied positional encodings to remain permutation-equivariant.

### 3.4 Parallel Branches, Raw/Adapted Retention, and `148` Dimensions
- **Why GNN and Transformer run in parallel:** `SwarmGNN` captures *local metric geometry* (k-NN spatial neighbors and relative vectors), whereas `MissionTransformer` captures *global all-to-all coordination* regardless of distance. Running them in parallel from `MetaAdapter` prevents either inductive bias from bottlenecking the other.
- **Why the 20-D adapted features are retained:** Direct skip access to ego kinematics, obstacle distance/direction, and assigned target vector avoids over-smoothing local control signals through message passing or attention.
- **Why `148` dimensions:** `20 (adapted ego) + 64 (SwarmGNN) + 64 (MissionTransformer) = 148`.

---

## 4. Important Source Files & Reference Measurements

| File | Role |
|---|---|
| [utils/config.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/utils/config.py) | Representation dimension constants (`FUSION_DIM=148`, `GNN_TOP_K=3`, etc.); baseline constants untouched |
| [ml/meta/meta_adapter.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/meta/meta_adapter.py) | `MetaAdapter` (masked swarm FiLM adapter) |
| [ml/gnn/swarm_gnn.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/gnn/swarm_gnn.py) | `SwarmGNN` & `EdgeMessageLayer` (dynamic k-NN + edge features) |
| [ml/transformer/mission_transformer.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/transformer/mission_transformer.py) | `MissionTransformer` (masked 2-layer 4-head self-attention) |
| [ml/representation/fusion_encoder.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/ml/representation/fusion_encoder.py) | `FusionEncoder` unified `148`-D interface |
| [tests/test_representation_modules.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/tests/test_representation_modules.py) | 30 unit + integration tests |
| [scripts/measure_representation.py](file:///c:/Users/Lenovo/Desktop/drone-swarm/scripts/measure_representation.py) | Parameter count, latency, and CPU memory benchmark |

**Measured Engineering Reference (CPU, `float32`):**
- `MetaAdapter`: `8,104` params
- `SwarmGNN`: `51,776` params
- `MissionTransformer`: `72,448` params
- **Total `FusionEncoder`:** `132,328` params
- Single-swarm `(6, 20)` forward latency: `6.014 ms/call`
- Batched `(256, 6, 20)` forward latency: `26.016 ms/call`

---

## 5. Known Limitations

1. **Not yet integrated into SAC:** In Prompt 2, `FusionEncoder` is standalone and tested; Actor/Critic (`148`/`150` dims) and training happen in Prompt 3.
2. **Equal-distance tie-breaking:** Deterministic by drone array index (`stable=True` sort), so exact equidistant ties depend on drone ordering.
3. **Fixed `num_drones=6` default:** Matches `SwarmEnv`; variable swarm sizes require instantiating modules with a matching `num_drones`.
4. **CPU overhead:** `26.0 ms` per `256`-batch forward pass adds compute compared to the `20`-D MLP baseline.
