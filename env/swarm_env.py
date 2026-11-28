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

import numpy as np
from core.drone import Drone
from utils.config import *

OBSTACLE_RADIUS  = 2.0
TARGET_RADIUS    = 1.5
OBSTACLE_PENALTY = 0.4
TARGET_REWARD    = 2.0
ENERGY_WEIGHT    = 0.01
COORD_BONUS      = 0.15


class SwarmEnv:
    """Cooperative 2D swarm environment with curriculum-scaled difficulty.

    NUM_DRONES drones must reach static targets while avoiding obstacle
    penalty zones, conserving energy, and tolerating random pre-episode
    drone failures. Difficulty (obstacle count, target spread, failure
    rate) is derived from `curriculum_ep`, set externally by the trainer.
    """

    def __init__(self):
        self.drones                 = [Drone(i) for i in range(NUM_DRONES)]
        self.t                      = 0
        self.curriculum_ep          = 0   # set externally by trainer
        self.obstacles              = np.zeros((0, 2))
        self.targets                = np.zeros((3, 2))
        self.targets_reached        = set()
        self.global_targets_reached = set()
        self.duplicate_visits       = 0
        self.obstacle_encounters    = 0
        self.failed_ids             = set()
        self.terminated             = np.zeros(NUM_DRONES, dtype=bool)
        self.truncated              = False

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
        """Rejection-sample obstacle centres away from spawn area and each other."""
        n = self._n_obstacles()
        if n == 0:
            return np.zeros((0, 2))
        obs, attempts = [], 0
        while len(obs) < n and attempts < 300:
            attempts += 1
            c = np.random.uniform(-8, 8, 2)
            if np.linalg.norm(c) < 4.0:
                continue
            if any(np.linalg.norm(c - o) < 3.5 for o in obs):
                continue
            obs.append(c)
        while len(obs) < n:
            obs.append(np.random.uniform(-8, 8, 2))
        return np.array(obs)

    def reset(self):
        for d in self.drones:
            d.reset()
        self.t                      = 0
        self.obstacles              = self._place_obstacles()
        r                           = self._target_range()
        self.targets                = np.random.uniform(-r, r, (self._n_targets(), 2))
        self.targets_reached        = set()
        self.global_targets_reached = set()
        self.duplicate_visits       = 0
        self.obstacle_encounters    = 0
        self.failed_ids             = set()
        self.terminated             = np.zeros(NUM_DRONES, dtype=bool)
        self.truncated              = False

        fp = self._failure_prob()
        mf = self._max_failures()
        if fp > 0:
            n_fail = min(np.random.binomial(NUM_DRONES, fp), mf)
            if n_fail > 0:
                for fid in np.random.choice(NUM_DRONES, n_fail, replace=False):
                    self.drones[int(fid)].alive = False
                    self.failed_ids.add(int(fid))
                    self.terminated[int(fid)] = True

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

    def states(self):
        """Stacked per-drone observations, shape (NUM_DRONES, STATE_DIM)."""
        return np.array([
            d.state(self.neighbors(d), self.obstacles, self.targets)
            for d in self.drones
        ])

    def _reward(self, drone):
        """Per-drone reward: uncovered-target shaping + global first-touch +
        coordination + obstacle penalty + energy efficiency.

        Clipped to [-3, 8] so downstream Q-values stay in a stable range.
        """
        if not drone.alive:
            return 0.0
        r = 0.0

        # 1. Proximity shaping (uncovered targets) + global first-touch bonus
        for ti, target in enumerate(self.targets):
            dist = float(np.linalg.norm(drone.pos - target))
            if ti not in self.global_targets_reached:
                r += 1.0 / (1.0 + dist)
            if dist < TARGET_RADIUS:
                key = (drone.id, ti)
                if ti not in self.global_targets_reached:
                    r += TARGET_REWARD
                    self.global_targets_reached.add(ti)
                    self.targets_reached.add(key)
                elif key not in self.targets_reached:
                    self.duplicate_visits += 1
                    self.targets_reached.add(key)

        # 2. Coordination bonus (spread across uncovered targets)
        alive = self.active_drones()
        for ti, target in enumerate(self.targets):
            if ti in self.global_targets_reached:
                continue
            my_dist = float(np.linalg.norm(drone.pos - target))
            others  = [float(np.linalg.norm(d.pos - target))
                       for d in alive if d.id != drone.id]
            if not others or my_dist < min(others):
                r += COORD_BONUS

        # 3. Obstacle avoidance
        for obs in self.obstacles:
            dist = float(np.linalg.norm(drone.pos - obs))
            if dist < OBSTACLE_RADIUS:
                self.obstacle_encounters += 1
                r -= OBSTACLE_PENALTY * (1.0 - dist / OBSTACLE_RADIUS)

        # 4. Energy
        r += drone.energy * ENERGY_WEIGHT

        return float(np.clip(r, -3.0, 8.0))

    def step(self, actions):
        """Advance one timestep. Returns (states, rewards, done).

        Sets `self.terminated` (per-drone boolean mask for dead drones) and
        `self.truncated` (True when time limit `t >= MAX_STEPS` is reached).
        """
        for d, a in zip(self.drones, actions):
            d.step(a)
            if not d.alive and d.id not in self.failed_ids:
                self.failed_ids.add(d.id)

        rewards = np.array([self._reward(d) for d in self.drones], dtype=np.float32)
        self.t += 1
        self.terminated = np.array([not d.alive for d in self.drones], dtype=bool)
        self.truncated  = self.t >= MAX_STEPS
        all_dead        = bool(np.all(self.terminated))
        done            = bool(all_dead or self.truncated)
        return self.states(), rewards, done

    def episode_metrics(self):
        """Return structured per-episode metrics for logging and dashboards."""
        n_targets = max(1, len(self.targets))
        unique_cov = len(self.global_targets_reached) / n_targets
        return {
            "unique_target_coverage": unique_cov,
            "target_completion_rate": unique_cov,
            "duplicate_visits": self.duplicate_visits,
            "obstacle_encounters": self.obstacle_encounters,
            "mean_energy": float(np.mean([d.energy for d in self.drones])),
            "drones_failed": len(self.failed_ids),
            "mission_success": len(self.global_targets_reached) == len(self.targets) and len(self.targets) > 0,
            "coordination": unique_cov,
        }