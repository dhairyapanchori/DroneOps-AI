"""
Cooperative swarm environment with curriculum-scaled difficulty.

Reward design (per drone, per step — see `_reward`)
---------------------------------------------------
1. Proximity shaping   : sum over targets of 1/(1+dist). Dense signal so
                         gradient learning works long before any target is
                         actually reached.
2. First-touch bonus   : +TARGET_REWARD the first time a given (drone, target)
                         pair comes within TARGET_RADIUS. One-time, so drones
                         can't farm the same target repeatedly.
3. Coordination bonus  : +COORD_BONUS for each target this drone is currently
                         closest to. This is the term that pushes the swarm to
                         *split* across targets instead of clustering — being
                         second-closest earns nothing.
4. Obstacle penalty    : linear penalty growing toward the obstacle centre.
                         Obstacles are soft penalty zones, not solid bodies —
                         drones can fly through, it just hurts.
5. Energy bonus        : small +energy term so, all else equal, efficient
                         flight is preferred.
The total is clipped to [-3, 8] to keep replay rewards (and therefore
Q-targets) in a stable, bounded range.

Curriculum (see `_curriculum_phase`)
------------------------------------
The trainer writes `curriculum_ep` before each reset; the environment maps it
to a phase that controls obstacle count (0→5), target count (2→3), target
spread, and drone failure rate (0→FAILURE_PROB). Starting easy lets SAC learn
basic navigation before coordination and robustness pressures are added.
"""

import math
import numpy as np
from core.drone import DIST_SCALE, Drone, _unit_vec
from ml.planner.allocation_engine import MultiCriteriaAllocator, OptimalOneToOneAllocator
from ml.planner.coordination_engine import TaskCoordinationEngine
from ml.planner.mission_planner import MissionPlanner
from ml.planner.mission_state import MissionPhase
from utils.config import *

TARGET_RADIUS = 1.5
OBSTACLE_PENALTY = 0.4
TARGET_REWARD = 2.0
ENERGY_PENALTY_WEIGHT = 0.05
HOME_POS      = np.array([0.0, 0.0], dtype=np.float32)


def compute_cpa(pos_a, vel_a, pos_b, vel_b, horizon: float = 2.0) -> tuple[float, float]:
    """Constant-velocity Closest Point of Approach (CPA) approximation.

    Returns ``(t_cpa, d_cpa)`` clamped to ``[0, horizon]``.
    Note: constant-velocity CPA is a predictive approximation, not a formal
    collision guarantee.
    """
    r = np.asarray(pos_b, dtype=np.float64) - np.asarray(pos_a, dtype=np.float64)
    v = np.asarray(vel_b, dtype=np.float64) - np.asarray(vel_a, dtype=np.float64)
    v_sq = float(np.dot(v, v))
    if v_sq < 1e-8:
        return 0.0, float(np.linalg.norm(r))
    t_cpa = float(np.clip(-np.dot(r, v) / (v_sq + 1e-8), 0.0, float(horizon)))
    d_cpa = float(np.linalg.norm(r + t_cpa * v))
    return t_cpa, d_cpa


def validate_spawn_geometry(
    drone_positions: np.ndarray,
    obstacles: np.ndarray,
    safety_margin: float = SPAWN_SAFETY_MARGIN,
) -> tuple[bool, str]:
    """Validate that initial drone and obstacle placements have no overlaps and stay in bounds."""
    drone_limit = WORLD_BOUND - DRONE_RADIUS
    obs_limit = WORLD_BOUND - OBSTACLE_BODY_RADIUS
    min_drone_dist = 2.0 * DRONE_RADIUS + float(safety_margin)
    min_obs_dist = DRONE_RADIUS + OBSTACLE_BODY_RADIUS + float(safety_margin)
    min_obs_obs_dist = 2.0 * OBSTACLE_BODY_RADIUS + float(safety_margin)

    dpos = np.asarray(drone_positions, dtype=np.float64)
    if dpos.ndim != 2 or dpos.shape[1] != 2:
        return False, "invalid_drone_shape"
    if np.any(np.abs(dpos) > drone_limit):
        return False, "drone_out_of_bounds"

    for i in range(len(dpos)):
        for j in range(i + 1, len(dpos)):
            if float(np.linalg.norm(dpos[i] - dpos[j])) < min_drone_dist:
                return False, "drone_drone_overlap"

    obs = np.asarray(obstacles, dtype=np.float64)
    if len(obs) > 0:
        if obs.ndim != 2 or obs.shape[1] != 2:
            return False, "invalid_obstacle_shape"
        if np.any(np.abs(obs) > obs_limit):
            return False, "obstacle_out_of_bounds"
        for i in range(len(obs)):
            for j in range(i + 1, len(obs)):
                if float(np.linalg.norm(obs[i] - obs[j])) < min_obs_obs_dist:
                    return False, "obstacle_obstacle_overlap"
        for i in range(len(dpos)):
            for j in range(len(obs)):
                if float(np.linalg.norm(dpos[i] - obs[j])) < min_obs_dist:
                    return False, "drone_obstacle_overlap"

    return True, "ok"


class SwarmEnv:
    """Cooperative 2D swarm environment with curriculum-scaled difficulty.

    NUM_DRONES drones must reach static targets while avoiding obstacle
    penalty zones, conserving energy, and tolerating random pre-episode
    drone failures. Difficulty (obstacle count, target spread, failure
    rate) is derived from `curriculum_ep`, set externally by the trainer.
    """

    def __init__(
        self,
        seed=None,
        reward_mode: str = REWARD_MODE_BASELINE,
        allocator_mode: str = ALLOCATOR_MODE_GREEDY,
        stagnation_reassign: bool = False,
        team_completion_bonus: float = TEAM_COMPLETION_BONUS,
        terminal_unfinished_penalty: float = TERMINAL_UNFINISHED_PENALTY,
        progress_shaping_weight: float = PROGRESS_SHAPING_WEIGHT,
        include_rel_vel: bool = False,
        cpa_risk_weight: float = 0.0,
        cpa_warning_dist: float = CPA_WARNING_DIST,
        cpa_horizon: float = CPA_HORIZON,
        cpa_risk_max: float = CPA_RISK_MAX,
        obs_cpa_risk_weight: float = 0.0,
        obs_cpa_warning_dist: float = OBS_CPA_WARNING_DIST,
        obs_cpa_horizon: float = OBS_CPA_HORIZON,
        obs_cpa_risk_max: float = OBS_CPA_RISK_MAX,
        spawn_safety_margin: float = SPAWN_SAFETY_MARGIN,
        spawn_max_attempts: int = SPAWN_MAX_ATTEMPTS,
    ):
        self.rng                    = np.random.default_rng(seed)
        self.reward_mode            = reward_mode
        self.allocator_mode         = allocator_mode
        self.stagnation_reassign    = bool(stagnation_reassign)
        self.team_completion_bonus  = float(team_completion_bonus)
        self.terminal_unfinished_penalty = float(terminal_unfinished_penalty)
        self.progress_shaping_weight = float(progress_shaping_weight)
        self.include_rel_vel        = bool(include_rel_vel)
        self.cpa_risk_weight        = float(cpa_risk_weight)
        self.cpa_warning_dist       = float(cpa_warning_dist)
        self.cpa_horizon            = float(cpa_horizon)
        self.cpa_risk_max           = float(cpa_risk_max)
        self.obs_cpa_risk_weight    = float(obs_cpa_risk_weight)
        self.obs_cpa_warning_dist   = float(obs_cpa_warning_dist)
        self.obs_cpa_horizon        = float(obs_cpa_horizon)
        self.obs_cpa_risk_max       = float(obs_cpa_risk_max)
        self.spawn_safety_margin    = float(spawn_safety_margin)
        self.spawn_max_attempts     = int(spawn_max_attempts)
        self.last_spawn_attempts    = 0
        self.last_spawn_rejections  = 0
        self.total_spawn_attempts   = 0
        self.total_spawn_rejections = 0
        self.drones                 = [Drone(i) for i in range(NUM_DRONES)]
        self.t                      = 0
        self.curriculum_ep          = 0   # set externally by trainer
        self.obstacles              = np.zeros((0, 2))
        self.targets                = np.zeros((3, 2))
        self.targets_reached        = set()
        self.global_targets_reached = set()
        self.duplicate_visits       = 0
        self.near_obstacle_steps    = 0
        self.obstacle_collisions    = 0
        self.drone_collisions       = 0
        self.cpa_risk_events        = 0
        self.obs_cpa_risk_events    = 0
        self.collision_penalties    = 0.0
        self.collision_affected_drones = set()
        self._active_obs_contacts   = set()
        self._active_drone_contacts = set()
        self._step_collision_penalties = np.zeros(NUM_DRONES, dtype=np.float32)
        self._step_obs_penalties    = np.zeros(NUM_DRONES, dtype=np.float32)
        self._step_drone_penalties  = np.zeros(NUM_DRONES, dtype=np.float32)
        self._step_drone_cpa_risks  = np.zeros(NUM_DRONES, dtype=np.float32)
        self._step_obs_cpa_risks    = np.zeros(NUM_DRONES, dtype=np.float32)
        self._step_target_bonuses   = np.zeros(NUM_DRONES, dtype=np.float32)
        self._team_bonus_awarded    = False
        self.reward_components      = self._empty_reward_components()
        self.returned_ids           = set()
        self.mission_aborted        = False
        self.failed_ids             = set()
        self.terminated             = np.zeros(NUM_DRONES, dtype=bool)
        self.truncated              = False
        allocator = (
            OptimalOneToOneAllocator(
                w_dist=TASK_ALLOC_W_DIST,
                w_batt=TASK_ALLOC_W_BATT,
                w_load=TASK_ALLOC_W_LOAD,
            )
            if self.allocator_mode == ALLOCATOR_MODE_OPTIMAL
            else MultiCriteriaAllocator(
                w_dist=TASK_ALLOC_W_DIST,
                w_batt=TASK_ALLOC_W_BATT,
                w_load=TASK_ALLOC_W_LOAD,
            )
        )
        engine = TaskCoordinationEngine(
            allocator=allocator,
            stagnation_reassign=self.stagnation_reassign,
        )
        self.planner                = MissionPlanner(task_engine=engine)

    @staticmethod
    def _empty_reward_components():
        return {
            "goal_progress": 0.0,
            "target_completion": 0.0,
            "team_completion": 0.0,
            "obstacle_proximity": 0.0,
            "obstacle_collision": 0.0,
            "drone_collision": 0.0,
            "predictive_drone_risk": 0.0,
            "predictive_obs_risk": 0.0,
            "energy_usage": 0.0,
            "terminal_unfinished": 0.0,
        }

    # ── Curriculum helpers ────────────────────────────────────────────

    def _curriculum_phase(self):
        """
        Phase 0 (ep   0–74):  No obstacles, no failures, tight targets
        Phase 1 (ep  75–149): Add 2 obstacles, occasional failure
        Phase 2 (ep 150–224): 4 obstacles, wider targets, normal failures
        Phase 3 (ep 225+):    Full difficulty — 5 obstacles, 3 targets
        """
        ep = self.curriculum_ep
        import utils.config as cfg
        if getattr(cfg, "DEMO_FAST_CURRICULUM", False):
            if ep < 10: return 0
            if ep < 20: return 1
            if ep < 30: return 2
            return 3
            
        if ep < 75:   return 0
        if ep < 150:  return 1
        if ep < 225:  return 2
        return 3

    def _n_obstacles(self):
        return [0, 2, 4, 5][self._curriculum_phase()]

    def _target_range(self):
        return [4, 5, 6, 7][self._curriculum_phase()]

    def _failure_prob(self):
        return [0.0, 0.01, 0.02, FAILURE_PROB][self._curriculum_phase()]

    def _max_failures(self):
        return [0, 1, 1, MAX_FAILURES][self._curriculum_phase()]

    def _n_targets(self):
        return [2, 2, 3, 3][self._curriculum_phase()]

    # ── Placement ─────────────────────────────────────────────────────

    def _place_obstacles(self):
        """Rejection-sample obstacle centres away from origin and each other."""
        n = self._n_obstacles()
        if n == 0:
            return np.zeros((0, 2))
        obs, attempts = [], 0
        while len(obs) < n and attempts < 300:
            attempts += 1
            c = self.rng.uniform(-SPAWN_RANGE, SPAWN_RANGE, 2)
            if np.linalg.norm(c) < 4.0:
                continue
            if any(np.linalg.norm(c - o) < 3.5 for o in obs):
                continue
            obs.append(c)
        if len(obs) < n:
            return None
        return np.array(obs, dtype=np.float64)

    def _generate_initial_scenario(self):
        """Bounded rejection sampling of complete initial drone + obstacle geometry."""
        for attempt in range(1, self.spawn_max_attempts + 1):
            obstacles = self._place_obstacles()
            if obstacles is None:
                continue
            drone_positions = self.rng.uniform(-SPAWN_RANGE, SPAWN_RANGE, size=(NUM_DRONES, 2))
            ok, _ = validate_spawn_geometry(
                drone_positions,
                obstacles,
                safety_margin=self.spawn_safety_margin,
            )
            if ok:
                self.last_spawn_attempts = attempt
                self.last_spawn_rejections = attempt - 1
                self.total_spawn_attempts += attempt
                self.total_spawn_rejections += attempt - 1
                return drone_positions, obstacles
        raise RuntimeError(
            f"Failed to generate a valid initial scenario within {self.spawn_max_attempts} attempts"
        )

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        drone_positions, obstacles = self._generate_initial_scenario()
        for d in self.drones:
            d.reset(rng=None)
            d.pos = drone_positions[d.id].copy()
        self.t                      = 0
        self.obstacles              = obstacles
        r                           = self._target_range()
        self.targets                = self.rng.uniform(-r, r, (self._n_targets(), 2))
        self.targets_reached        = set()
        self.global_targets_reached = set()
        self.duplicate_visits       = 0
        self.near_obstacle_steps    = 0
        self.obstacle_collisions    = 0
        self.drone_collisions       = 0
        self.cpa_risk_events        = 0
        self.obs_cpa_risk_events    = 0
        self.collision_penalties    = 0.0
        self.collision_affected_drones = set()
        self._active_obs_contacts   = set()
        self._active_drone_contacts = set()
        self._step_collision_penalties = np.zeros(NUM_DRONES, dtype=np.float32)
        self._step_obs_penalties    = np.zeros(NUM_DRONES, dtype=np.float32)
        self._step_drone_penalties  = np.zeros(NUM_DRONES, dtype=np.float32)
        self._step_drone_cpa_risks  = np.zeros(NUM_DRONES, dtype=np.float32)
        self._step_obs_cpa_risks    = np.zeros(NUM_DRONES, dtype=np.float32)
        self._step_target_bonuses   = np.zeros(NUM_DRONES, dtype=np.float32)
        self._team_bonus_awarded    = False
        self.reward_components      = self._empty_reward_components()
        self.returned_ids           = set()
        self.mission_aborted        = False
        self.failed_ids             = set()
        self.terminated             = np.zeros(NUM_DRONES, dtype=bool)
        self.truncated              = False

        fp = self._failure_prob()
        mf = self._max_failures()
        if fp > 0:
            n_fail = min(int(self.rng.binomial(NUM_DRONES, fp)), mf)
            if n_fail > 0:
                for fid in self.rng.choice(NUM_DRONES, n_fail, replace=False):
                    self.drones[int(fid)].alive = False
                    self.failed_ids.add(int(fid))
                    self.terminated[int(fid)] = True

        self.planner.begin_mission(self)
        return self.states()

    def alive_mask(self):
        """Boolean mask of shape (NUM_DRONES,) indicating alive drones."""
        return np.array([d.alive for d in self.drones], dtype=bool)

    def active_drones(self):
        """All drones that are still alive."""
        return [d for d in self.drones if d.alive]

    def neighbors(self, d):
        """All other drones (alive or not) from drone `d`'s perspective."""
        return [x for x in self.drones if x.id != d.id]

    def assigned_target_id(self, drone_id: int):
        """Return the active objective/target id assigned to `drone_id`, or None."""
        cs = self.planner.state.coordination
        if cs is None:
            return None
        return cs.drone_assignments.get(drone_id)

    def _assigned_target_pos(self, drone_id: int):
        if not self.drones[drone_id].alive:
            return None
        if self.planner.state.phase is MissionPhase.RETURN:
            return HOME_POS
        if self.planner.state.phase is MissionPhase.IDLE:
            return None
        tid = self.assigned_target_id(drone_id)
        if tid is None or tid < 0 or tid >= len(self.targets):
            return None
        return self.targets[tid]

    def states(self):
        """Stacked per-drone goal-conditioned observations, shape (NUM_DRONES, STATE_DIM)."""
        return np.array([
            d.state(
                self.neighbors(d),
                self.obstacles,
                self.targets,
                assigned_target=self._assigned_target_pos(d.id),
                include_rel_vel=self.include_rel_vel,
            )
            for d in self.drones
        ])

    def _process_target_completions(self):
        """Award global first-touch target bonuses fairly (closest alive drone wins,
        deterministic tie-break by drone.id) without drone-ID iteration bias.
        """
        self._step_target_bonuses.fill(0.0)
        alive = self.active_drones()
        for ti, target in enumerate(self.targets):
            candidates = []
            for d in alive:
                dist = float(np.linalg.norm(d.pos - target))
                if dist < TARGET_RADIUS:
                    candidates.append((dist, d.id))
            if not candidates:
                continue

            if ti not in self.global_targets_reached:
                _, winner_id = min(candidates, key=lambda item: (item[0], item[1]))
                self._step_target_bonuses[winner_id] += TARGET_REWARD
                self.global_targets_reached.add(ti)
                self.targets_reached.add((winner_id, ti))

            for _, did in candidates:
                key = (did, ti)
                if key not in self.targets_reached:
                    self.duplicate_visits += 1
                    self.targets_reached.add(key)

    def _reward(
        self,
        drone,
        step_energy_used: float = 0.0,
        pre_goal_pos=None,
        pre_goal_dist: float | None = None,
        team_bonus: float = 0.0,
        terminal_penalty: float = 0.0,
    ):
        """Per-drone reward with component diagnostics, clipped to [-3, 8]."""
        if not drone.alive:
            return 0.0
        target_bonus = float(self._step_target_bonuses[drone.id])
        r = target_bonus
        self.reward_components["target_completion"] += target_bonus

        # 1. Goal shaping (baseline proximity OR potential-based distance progress)
        progress_term = 0.0
        if self.reward_mode == REWARD_MODE_PROGRESS:
            if pre_goal_pos is not None and pre_goal_dist is not None:
                post_goal_dist = float(np.linalg.norm(drone.pos - pre_goal_pos))
                phi_prev = -pre_goal_dist / DIST_SCALE
                phi_next = -post_goal_dist / DIST_SCALE
                progress_term = self.progress_shaping_weight * (GAMMA * phi_next - phi_prev)
            if self.planner.state.phase is MissionPhase.RETURN:
                dist_home = float(np.linalg.norm(drone.pos - HOME_POS))
                if dist_home < HOME_RADIUS and drone.id not in self.returned_ids:
                    self.returned_ids.add(drone.id)
                    progress_term += 1.0
        else:
            if self.planner.state.phase is MissionPhase.RETURN:
                dist_home = float(np.linalg.norm(drone.pos - HOME_POS))
                progress_term += 0.3 / (1.0 + dist_home)
                if dist_home < HOME_RADIUS and drone.id not in self.returned_ids:
                    self.returned_ids.add(drone.id)
                    progress_term += 1.0
            else:
                goal_pos = self._assigned_target_pos(drone.id)
                if goal_pos is not None:
                    dist_goal = float(np.linalg.norm(drone.pos - goal_pos))
                    progress_term += 0.3 / (1.0 + dist_goal)
        r += progress_term
        self.reward_components["goal_progress"] += progress_term

        if team_bonus > 0.0:
            r += team_bonus
            self.reward_components["team_completion"] += team_bonus

        # 2. Soft obstacle proximity penalty (near-obstacle steps != physical collision)
        # When predictive obstacle CPA shaping is enabled (Safe-v2), avoid stacking a
        # second proximity penalty or penalizing drones moving away from obstacles.
        obs_prox_pen = 0.0
        for obs in self.obstacles:
            dist = float(np.linalg.norm(drone.pos - obs))
            if dist < OBSTACLE_RADIUS:
                self.near_obstacle_steps += 1
                if self.obs_cpa_risk_weight <= 0.0:
                    obs_prox_pen += OBSTACLE_PENALTY * (1.0 - dist / OBSTACLE_RADIUS)
        r -= obs_prox_pen
        self.reward_components["obstacle_proximity"] -= obs_prox_pen

        # 3. Discrete collision penalty + predictive CPA risk shaping
        obs_col_pen = float(self._step_obs_penalties[drone.id])
        drone_col_pen = float(self._step_drone_penalties[drone.id])
        drone_cpa_pen = float(self._step_drone_cpa_risks[drone.id])
        obs_cpa_pen = float(self._step_obs_cpa_risks[drone.id])
        r -= (obs_col_pen + drone_col_pen + drone_cpa_pen + obs_cpa_pen)
        self.reward_components["obstacle_collision"] -= obs_col_pen
        self.reward_components["drone_collision"] -= drone_col_pen
        self.reward_components["predictive_drone_risk"] -= drone_cpa_pen
        self.reward_components["predictive_obs_risk"] -= obs_cpa_pen

        # 4. Energy consumption penalty (discourages unnecessary thrashing)
        eng_pen = ENERGY_PENALTY_WEIGHT * step_energy_used
        r -= eng_pen
        self.reward_components["energy_usage"] -= eng_pen

        if terminal_penalty > 0.0:
            r -= terminal_penalty
            self.reward_components["terminal_unfinished"] -= terminal_penalty

        return float(np.clip(r, -3.0, 8.0))

    def _resolve_collisions_substep(self, step_obs_contacts, step_drone_contacts):
        """Resolve overlaps and velocity impulses for a single physics substep."""
        obs_min_dist = DRONE_RADIUS + OBSTACLE_BODY_RADIUS
        drone_min_dist = 2.0 * DRONE_RADIUS

        if len(self.obstacles) > 0:
            for d in self.drones:
                if not d.alive:
                    continue
                for oi, obs in enumerate(self.obstacles):
                    delta = d.pos - obs
                    dist = float(np.linalg.norm(delta))
                    if dist < obs_min_dist:
                        if dist < 1e-8:
                            n = -_unit_vec(d.vel)
                            if np.linalg.norm(n) < 1e-8:
                                n = np.array([1.0, 0.0], dtype=np.float32)
                        else:
                            n = (delta / dist).astype(np.float32)
                        d.pos = obs + n * (obs_min_dist + COLLISION_SAFETY_MARGIN)
                        vn = float(np.dot(d.vel, n))
                        if vn < 0.0:
                            d.vel = d.vel - (1.0 + COLLISION_RESTITUTION) * vn * n
                        d.clamp_to_bounds()
                        step_obs_contacts.add((d.id, oi))

        alive = [d for d in self.drones if d.alive]
        for idx_i in range(len(alive)):
            for idx_j in range(idx_i + 1, len(alive)):
                di, dj = alive[idx_i], alive[idx_j]
                delta = dj.pos - di.pos
                dist = float(np.linalg.norm(delta))
                if dist < drone_min_dist:
                    if dist < 1e-8:
                        angle = ((di.id * 7 + dj.id * 13) % 360) * (math.pi / 180.0)
                        n = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
                    else:
                        n = (delta / dist).astype(np.float32)
                    half_sep = 0.5 * ((drone_min_dist - dist) + COLLISION_SAFETY_MARGIN)
                    di.pos = di.pos - n * half_sep
                    dj.pos = dj.pos + n * half_sep
                    di.clamp_to_bounds()
                    dj.clamp_to_bounds()

                    rel_vel = dj.vel - di.vel
                    vn = float(np.dot(rel_vel, n))
                    if vn < 0.0:
                        imp = 0.5 * (1.0 + COLLISION_RESTITUTION) * vn * n
                        di.vel = di.vel + imp
                        dj.vel = dj.vel - imp

                    pair = (min(di.id, dj.id), max(di.id, dj.id))
                    step_drone_contacts.add(pair)

    def _finalize_step_contacts(self, step_obs_contacts, step_drone_contacts):
        """Deduplicate sustained contacts across steps and charge discrete penalties."""
        self._step_collision_penalties.fill(0.0)
        self._step_obs_penalties.fill(0.0)
        self._step_drone_penalties.fill(0.0)

        fresh_obs = step_obs_contacts - self._active_obs_contacts
        for did, _ in fresh_obs:
            self.obstacle_collisions += 1
            self.collision_affected_drones.add(did)
            self._step_collision_penalties[did] += COLLISION_PENALTY
            self._step_obs_penalties[did] += COLLISION_PENALTY
            self.collision_penalties += COLLISION_PENALTY

        fresh_drones = step_drone_contacts - self._active_drone_contacts
        for id_a, id_b in fresh_drones:
            self.drone_collisions += 1
            self.collision_affected_drones.add(id_a)
            self.collision_affected_drones.add(id_b)
            self._step_collision_penalties[id_a] += DRONE_COLLISION_PENALTY
            self._step_collision_penalties[id_b] += DRONE_COLLISION_PENALTY
            self._step_drone_penalties[id_a] += DRONE_COLLISION_PENALTY
            self._step_drone_penalties[id_b] += DRONE_COLLISION_PENALTY
            self.collision_penalties += 2.0 * DRONE_COLLISION_PENALTY

        self._active_obs_contacts = step_obs_contacts
        self._active_drone_contacts = step_drone_contacts

    def _compute_predictive_risks(self):
        """Compute bounded symmetric drone-drone and obstacle CPA risk penalties."""
        self._step_drone_cpa_risks.fill(0.0)
        self._step_obs_cpa_risks.fill(0.0)
        alive = self.active_drones()

        if self.cpa_risk_weight > 0.0 and len(alive) >= 2:
            for idx_i in range(len(alive)):
                for idx_j in range(idx_i + 1, len(alive)):
                    di, dj = alive[idx_i], alive[idx_j]
                    r = dj.pos - di.pos
                    v = dj.vel - di.vel
                    cur_dist = float(np.linalg.norm(r))
                    closing = float(np.dot(r, v)) < 0.0
                    if not closing and cur_dist >= (2.0 * DRONE_RADIUS + 0.2):
                        continue
                    _, d_cpa = compute_cpa(di.pos, di.vel, dj.pos, dj.vel, self.cpa_horizon)
                    if d_cpa < self.cpa_warning_dist:
                        sev = (self.cpa_warning_dist - d_cpa) / self.cpa_warning_dist
                        risk = self.cpa_risk_weight * sev
                        self._step_drone_cpa_risks[di.id] += risk
                        self._step_drone_cpa_risks[dj.id] += risk
                        self.cpa_risk_events += 1
            np.clip(self._step_drone_cpa_risks, 0.0, self.cpa_risk_max, out=self._step_drone_cpa_risks)

        if self.obs_cpa_risk_weight > 0.0 and len(self.obstacles) > 0:
            zero_vel = np.zeros(2, dtype=np.float64)
            obs_min_dist = DRONE_RADIUS + OBSTACLE_BODY_RADIUS
            safe_clearance = max(self.obs_cpa_warning_dist - obs_min_dist, 1e-3)
            for d in alive:
                for obs in self.obstacles:
                    r_to_obs = obs - d.pos
                    cur_dist = float(np.linalg.norm(r_to_obs))
                    if cur_dist < 1e-8:
                        self._step_obs_cpa_risks[d.id] += self.obs_cpa_risk_weight
                        self.obs_cpa_risk_events += 1
                        continue
                    approach_speed = float(np.dot(r_to_obs / cur_dist, d.vel))
                    if approach_speed <= 0.0:
                        # Moving away or purely tangential: do not penalize escape/parallel flight.
                        continue
                    _, d_cpa = compute_cpa(d.pos, d.vel, obs, zero_vel, self.obs_cpa_horizon)
                    clearance_cpa = d_cpa - obs_min_dist
                    if clearance_cpa < safe_clearance:
                        sev = float(np.clip((safe_clearance - clearance_cpa) / safe_clearance, 0.0, 1.0))
                        speed_factor = float(np.clip(0.5 + 0.5 * (approach_speed / 3.0), 0.5, 1.0))
                        self._step_obs_cpa_risks[d.id] += self.obs_cpa_risk_weight * sev * speed_factor
                        self.obs_cpa_risk_events += 1
            np.clip(self._step_obs_cpa_risks, 0.0, self.obs_cpa_risk_max, out=self._step_obs_cpa_risks)

    def step(self, actions):
        """Advance one environment timestep using PHYSICS_SUBSTEPS substeps.

        Substepping prevents high-speed tunnelling through obstacles and other
        drones while advancing `self.t` once per `step()` call.
        """
        dt_frac = 1.0 / PHYSICS_SUBSTEPS
        step_obs_contacts = set()
        step_drone_contacts = set()
        prev_energies = [d.energy for d in self.drones]
        pre_goal_positions = [self._assigned_target_pos(d.id) for d in self.drones]
        pre_goal_dists = [
            float(np.linalg.norm(d.pos - gp)) if (d.alive and gp is not None) else None
            for d, gp in zip(self.drones, pre_goal_positions)
        ]

        for _ in range(PHYSICS_SUBSTEPS):
            for d, a in zip(self.drones, actions):
                d.step_substep(a, dt_frac=dt_frac)
                if not d.alive and d.id not in self.failed_ids:
                    self.failed_ids.add(d.id)
            self._resolve_collisions_substep(step_obs_contacts, step_drone_contacts)

        self._finalize_step_contacts(step_obs_contacts, step_drone_contacts)
        self._compute_predictive_risks()
        self._process_target_completions()

        self.t += 1
        self.terminated = np.array([not d.alive for d in self.drones], dtype=bool)
        self.truncated  = self.t >= MAX_STEPS
        all_dead        = bool(np.all(self.terminated))
        done            = bool(all_dead or self.truncated)

        all_obj_done = len(self.global_targets_reached) == len(self.targets) and len(self.targets) > 0
        team_bonus_each = 0.0
        if (
            self.reward_mode == REWARD_MODE_PROGRESS
            and all_obj_done
            and not self._team_bonus_awarded
            and self.team_completion_bonus > 0.0
        ):
            self._team_bonus_awarded = True
            team_bonus_each = self.team_completion_bonus

        terminal_pen_each = 0.0
        if (
            self.reward_mode == REWARD_MODE_PROGRESS
            and done
            and not all_obj_done
            and self.terminal_unfinished_penalty > 0.0
            and len(self.targets) > 0
        ):
            unfinished_frac = (len(self.targets) - len(self.global_targets_reached)) / len(self.targets)
            terminal_pen_each = self.terminal_unfinished_penalty * unfinished_frac

        rewards = np.array(
            [
                self._reward(
                    d,
                    max(0.0, pe - d.energy),
                    pre_goal_pos=gp,
                    pre_goal_dist=gd,
                    team_bonus=team_bonus_each,
                    terminal_penalty=terminal_pen_each,
                )
                for d, pe, gp, gd in zip(
                    self.drones, prev_energies, pre_goal_positions, pre_goal_dists
                )
            ],
            dtype=np.float32,
        )
        self.planner.update(self)

        if all_dead or (self.planner.state.phase is MissionPhase.RETURN and not all_obj_done):
            self.mission_aborted = True

        return self.states(), rewards, done

    def episode_metrics(self):
        """Return structured per-episode metrics for logging and dashboards."""
        n_targets = max(1, len(self.targets))
        unique_cov = len(self.global_targets_reached) / n_targets
        total_col = self.obstacle_collisions + self.drone_collisions
        alive = self.active_drones()
        drones_at_home = sum(
            1 for d in alive if float(np.linalg.norm(d.pos - HOME_POS)) < HOME_RADIUS
        )
        all_obj_done = len(self.global_targets_reached) == len(self.targets) and len(self.targets) > 0
        return {
            "unique_target_coverage": unique_cov,
            "target_completion_rate": unique_cov,
            "all_objectives_completed": all_obj_done,
            "drones_returned": drones_at_home,
            "return_rate": drones_at_home / max(1, len(alive)),
            "mission_abort": self.mission_aborted,
            "duplicate_visits": self.duplicate_visits,
            "near_obstacle_steps": self.near_obstacle_steps,
            "obstacle_encounters": self.near_obstacle_steps,
            "obstacle_collisions": self.obstacle_collisions,
            "drone_collisions": self.drone_collisions,
            "total_collisions": total_col,
            "collision_penalties": self.collision_penalties,
            "collision_affected_drones": len(self.collision_affected_drones),
            "collision_free": total_col == 0,
            "mean_energy": float(np.mean([d.energy for d in self.drones])),
            "drones_failed": len(self.failed_ids),
            "mission_success": all_obj_done,
            "coordination": unique_cov,
            "reward_components": dict(self.reward_components),
        }