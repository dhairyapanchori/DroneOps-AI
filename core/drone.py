"""
Single-drone model: point-mass kinematics, energy budget, and local sensing.

Design notes
------------
- The drone is a 2D point mass: action[:2] is acceleration, integrated into
  velocity then position each step. There is no drag or dt constant — the
  velocity clip (±2) is what bounds top speed.
- Energy drains in proportion to the *full* action norm each step and never
  recovers; a drone at zero energy is permanently dead. This is what makes
  wasteful control costly and enables the "energy crisis" failure mode.
- Observations are deliberately local and normalised to roughly [-1, 1]:
  a drone senses only its own kinematics/energy, distances to up to 5
  neighbours, and the distance + coarse direction (sign only) of the single
  nearest obstacle and target. The swarm-level picture is provided later by
  the GNN/Transformer fusion pipeline, not by the raw observation.
"""

import numpy as np
from utils.config import WORLD_BOUND, DRONE_RADIUS, COLLISION_RESTITUTION

POS_SCALE   = WORLD_BOUND
VEL_SCALE   = 3.0    # matches velocity clip [-3.0, 3.0]
DIST_SCALE  = WORLD_BOUND * 2


def _unit_vec(delta):
    """Return unit direction vector for `delta`, or zeros if norm is negligible."""
    norm = float(np.linalg.norm(delta))
    if norm < 1e-8:
        return np.zeros(2, dtype=np.float32)
    return (delta / norm).astype(np.float32)


class Drone:
    """A single drone: 2D point-mass kinematics, energy budget, local sensing."""

    def __init__(self, i):
        self.id = i
        self.reset()

    def reset(self, rng=None):
        """Respawn at a random position with zero velocity and full energy."""
        gen = rng if rng is not None else np.random
        self.pos    = gen.uniform(-8, 8, 2)
        self.vel    = np.zeros(2)
        self.energy = 1.0
        self.alive  = True

    def clamp_to_bounds(self):
        """Enforce radius-adjusted hard boundary walls with damped bounce."""
        limit = WORLD_BOUND - DRONE_RADIUS
        for axis in range(2):
            if self.pos[axis] > limit:
                self.pos[axis] = limit
                if self.vel[axis] > 0:
                    self.vel[axis] = -abs(self.vel[axis]) * COLLISION_RESTITUTION
            elif self.pos[axis] < -limit:
                self.pos[axis] = -limit
                if self.vel[axis] < 0:
                    self.vel[axis] = abs(self.vel[axis]) * COLLISION_RESTITUTION

    def step(self, action):
        """Apply one control step: accelerate, move, bounce off walls, drain energy.

        Uses 2D acceleration control action[:2]; energy drain is proportional
        to the actual 2D control norm. A drone whose energy reaches zero dies
        permanently.
        """
        if not self.alive:
            return

        ctrl = np.asarray(action, dtype=np.float32)[:2]

        # Update velocity and position
        self.vel = np.clip(self.vel + ctrl * 0.2, -3.0, 3.0)
        self.pos = self.pos + self.vel

        # ── Hard boundary walls — radius-adjusted bounce and clamp ──
        self.clamp_to_bounds()

        self.energy = max(0.0, self.energy - float(np.linalg.norm(ctrl)) * 0.001)
        if self.energy <= 0.0:
            self.alive = False

    def state(self, neighbors, obstacles=None, targets=None):
        """Build the 19-dim normalised observation vector.

        Layout: [pos(2), vel(2), energy(1), alive(1), neighbor dists(5),
                 nearest neighbor dir(2), nearest obstacle dist(1),
                 nearest target dist(1), target dir(2), obstacle dir(2)].
        Dead drones observe all zeros (with alive=0.0).
        Missing/dead neighbour distances are padded with 1.0 (max range).
        """
        if not self.alive:
            return np.zeros(19, dtype=np.float32)

        alive_neighbors = [n for n in neighbors if n.alive]
        if alive_neighbors:
            n_pairs = sorted(
                ((float(np.linalg.norm(self.pos - n.pos)), n.id, n.pos) for n in alive_neighbors),
                key=lambda item: (item[0], item[1]),
            )
            n_dist = [min(d / DIST_SCALE, 1.0) for d, _, _ in n_pairs[:5]]
            nearest_n_dir = _unit_vec(n_pairs[0][2] - self.pos)
        else:
            n_dist = []
            nearest_n_dir = np.zeros(2, dtype=np.float32)

        while len(n_dist) < 5:
            n_dist.append(1.0)

        if obstacles is not None and len(obstacles) > 0:
            obs_dists       = [float(np.linalg.norm(self.pos - o)) for o in obstacles]
            nearest_obs_idx = int(np.argmin(obs_dists))
            nearest_obs     = min(obs_dists[nearest_obs_idx] / DIST_SCALE, 1.0)
            obs_dir         = _unit_vec(obstacles[nearest_obs_idx] - self.pos)
        else:
            nearest_obs = 1.0
            obs_dir     = np.zeros(2, dtype=np.float32)

        if targets is not None and len(targets) > 0:
            tgt_dists       = [float(np.linalg.norm(self.pos - t)) for t in targets]
            nearest_tgt_idx = int(np.argmin(tgt_dists))
            nearest_tgt     = min(tgt_dists[nearest_tgt_idx] / DIST_SCALE, 1.0)
            tgt_dir         = _unit_vec(targets[nearest_tgt_idx] - self.pos)
        else:
            nearest_tgt = 1.0
            tgt_dir     = np.zeros(2, dtype=np.float32)

        return np.array([
            self.pos[0] / POS_SCALE,
            self.pos[1] / POS_SCALE,
            self.vel[0] / VEL_SCALE,
            self.vel[1] / VEL_SCALE,
            self.energy,
            1.0,
            *n_dist[:5],
            *nearest_n_dir,
            nearest_obs,
            nearest_tgt,
            *tgt_dir,
            *obs_dir,
        ], dtype=np.float32)