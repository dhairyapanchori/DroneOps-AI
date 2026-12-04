"""Central hyperparameter and physics configuration."""

# ── Core dimensions ───────────────────────────────────────────────────
NUM_DRONES = 6
STATE_DIM  = 20
ACTION_DIM = 2
MODEL_ARCH = "mlp_sac_v1"
META_MODEL_ARCH = "meta_sac_v1"
GNN_MODEL_ARCH = "gnn_sac_v1"
TRANSFORMER_MODEL_ARCH = "transformer_sac_v1"
FUSION_MODEL_ARCH = "fusion_sac_v1"
LEARNED_MODEL_ARCHS = (
    MODEL_ARCH,
    META_MODEL_ARCH,
    GNN_MODEL_ARCH,
    TRANSFORMER_MODEL_ARCH,
    FUSION_MODEL_ARCH,
)
SUPPORTED_MODEL_ARCHS = LEARNED_MODEL_ARCHS
OBS_SCHEMA_VERSION    = "goal_conditioned_v1"
MISSION_PLANNING_MODE = "goal_conditioned_task_engine"

# ── SAC hyperparameters ───────────────────────────────────────────────
LR_ACTOR  = 3e-4
LR_CRITIC = 3e-4
LR_ALPHA  = 1e-4
GAMMA     = 0.99
TAU       = 0.005

BUFFER_SIZE  = 200000
BATCH        = 256
WARMUP_STEPS = 1000

TARGET_ENTROPY = -float(ACTION_DIM)
REWARD_SCALE   = 5.0

MAX_EPISODES = 500
MAX_STEPS    = 150

# ── Drone failure simulation ──────────────────────────────────────────
FAILURE_PROB = 0.03
MAX_FAILURES = 1

# ── Hierarchical mission planner & task allocation ────────────────────
PLANNER_ZONE_GRID     = 2
PLANNER_ENGAGE_RADIUS = 3.0
PLANNER_RETURN_ENERGY = 0.25

TASK_ALLOC_W_DIST = 1.0
TASK_ALLOC_W_BATT = 0.5
TASK_ALLOC_W_LOAD = 0.3
TASK_LOW_BATTERY  = 0.20

# ── Physics & collision geometry ──────────────────────────────────────
WORLD_BOUND             = 12.0
DRONE_RADIUS            = 0.35
OBSTACLE_RADIUS         = 2.0
OBSTACLE_BODY_RADIUS    = 1.0
COLLISION_SAFETY_MARGIN = 0.01
COLLISION_RESTITUTION   = 0.5
COLLISION_PENALTY       = 1.5
DRONE_COLLISION_PENALTY = 1.0
PHYSICS_SUBSTEPS        = 14
HOME_RADIUS             = 2.0
PHYSICS_VERSION         = "collision_v2_substeps"

# ── Checkpointing & validation ────────────────────────────────────────
SAVE_EVERY = 25
EVAL_EVERY = 25
VAL_SEEDS  = [500, 501, 502, 503, 504]

# ── Demo mode ─────────────────────────────────────────────────────────
DEMO_FAST_CURRICULUM = False

# ── Representation fusion architecture (Prompt 2) ─────────────────────
META_ADAPTER_HIDDEN_DIM = 64
META_ADAPTER_OUT_DIM = STATE_DIM  # 20

GNN_HIDDEN_DIM = 64
GNN_OUT_DIM = 64
GNN_TOP_K = 3
GNN_NUM_LAYERS = 2
GNN_EDGE_DIM = 3

TRANSFORMER_MODEL_DIM = 64
TRANSFORMER_NUM_HEADS = 4
TRANSFORMER_NUM_LAYERS = 2
TRANSFORMER_FF_DIM = 128
TRANSFORMER_DROPOUT = 0.0
TRANSFORMER_OUT_DIM = 64

FUSION_DIM = META_ADAPTER_OUT_DIM + GNN_OUT_DIM + TRANSFORMER_OUT_DIM  # 148
FUSION_ACTOR_INPUT_DIM = FUSION_DIM                                     # 148
FUSION_CRITIC_INPUT_DIM = FUSION_DIM + ACTION_DIM                       # 150

META_SAC_DIM = META_ADAPTER_OUT_DIM                                     # 20
GNN_SAC_DIM = STATE_DIM + GNN_OUT_DIM                                   # 84
TRANSFORMER_SAC_DIM = STATE_DIM + TRANSFORMER_OUT_DIM                   # 84
