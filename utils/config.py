"""Central hyperparameter and physics configuration."""

# ── Core dimensions ───────────────────────────────────────────────────
NUM_DRONES = 6
STATE_DIM  = 20
COLLISION_AWARE_STATE_DIM = 22
ACTION_DIM = 2
MODEL_ARCH = "mlp_sac_v1"
COLLISION_AWARE_MODEL_ARCH = "mlp_sac_collision_aware_v2"
SUPPORTED_MODEL_ARCHS = (MODEL_ARCH, COLLISION_AWARE_MODEL_ARCH)
OBS_SCHEMA_VERSION    = "goal_conditioned_v1"
OBS_SCHEMA_COLLISION_V2 = "goal_conditioned_collision_v2"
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
SPAWN_RANGE             = 8.0
SPAWN_SAFETY_MARGIN     = 0.20
SPAWN_MAX_ATTEMPTS      = 500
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

# ── Mission-success improvement options (baseline defaults preserved) ─
REWARD_MODE_BASELINE = "baseline_proximity_v1"
REWARD_MODE_PROGRESS = "progress_potential_v1"
PROGRESS_SHAPING_WEIGHT = 4.0
TEAM_COMPLETION_BONUS = 1.5
TERMINAL_UNFINISHED_PENALTY = 0.5

ALLOCATOR_MODE_GREEDY = "greedy_v1"
ALLOCATOR_MODE_OPTIMAL = "optimal_v1"

STAGNATION_WINDOW = 20
STAGNATION_MIN_PROGRESS = 0.5
STAGNATION_COOLDOWN = 15
UNASSIGNED_STANDBY_DAMPING = 0.5

# ── Predictive collision-risk shaping (Phase 2) ───────────────────────
CPA_HORIZON = 2.0
CPA_WARNING_DIST = 1.6
CPA_RISK_WEIGHT = 0.35
CPA_RISK_MAX = 0.8

OBS_CPA_HORIZON = 2.0
OBS_CPA_SAFE_CLEARANCE = 0.90
OBS_CPA_WARNING_DIST = DRONE_RADIUS + OBSTACLE_BODY_RADIUS + OBS_CPA_SAFE_CLEARANCE
OBS_CPA_RISK_WEIGHT = 0.45
OBS_CPA_RISK_MAX = 0.80
