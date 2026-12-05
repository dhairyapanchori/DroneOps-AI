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

    def step_substep(self, action, dt_frac: float = 1.0):
        """Advance one physics substep of fraction `dt_frac` of a full step."""
        if not self.alive:
            return

        ctrl = np.asarray(action, dtype=np.float32)[:2]
        self.vel = np.clip(self.vel + ctrl * (0.2 * dt_frac), -3.0, 3.0)
        self.pos = self.pos + self.vel * dt_frac
        self.clamp_to_bounds()

        self.energy = max(0.0, self.energy - float(np.linalg.norm(ctrl)) * (0.001 * dt_frac))
        if self.energy <= 0.0:
            self.alive = False

    def step(self, action):
        """Apply one full control step (equivalent to step_substep with dt_frac=1.0)."""
        self.step_substep(action, dt_frac=1.0)

    def state(self, neighbors, obstacles=None, targets=None, assigned_target=None, include_rel_vel: bool = False):
        """Build the 20-dim (or 22-dim collision-aware) normalised goal-conditioned observation.

        20-dim layout: [pos(2), vel(2), energy(1), alive(1), neighbor dists(5),
                        nearest neighbor dir(2), nearest obstacle dist(1),
                        assigned target dist(1), assigned target dir(2),
                        obstacle dir(2), assignment_valid(1)].
        22-dim layout (`include_rel_vel=True`): appends [rel_vx, rel_vy] of the
        same nearest alive neighbour (`(nearest_vel - own_vel) / VEL_SCALE`), or
        [0.0, 0.0] if no alive neighbours exist.
        Dead drones observe all zeros.
        """
        obs_dim = 22 if include_rel_vel else 20
        if not self.alive:
            return np.zeros(obs_dim, dtype=np.float32)

        alive_neighbors = [n for n in neighbors if n.alive]
        if alive_neighbors:
            n_pairs = sorted(
                ((float(np.linalg.norm(self.pos - n.pos)), n.id, n.pos, n.vel) for n in alive_neighbors),
                key=lambda item: (item[0], item[1]),
            )
            n_dist = [min(d / DIST_SCALE, 1.0) for d, _, _, _ in n_pairs[:5]]
            nearest_n_dir = _unit_vec(n_pairs[0][2] - self.pos)
            nearest_rel_vel = ((n_pairs[0][3] - self.vel) / VEL_SCALE).astype(np.float32)
        else:
            n_dist = []
            nearest_n_dir = np.zeros(2, dtype=np.float32)
            nearest_rel_vel = np.zeros(2, dtype=np.float32)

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

        if assigned_target is not None:
            tgt_dist = min(float(np.linalg.norm(assigned_target - self.pos)) / DIST_SCALE, 1.0)
            tgt_dir  = _unit_vec(assigned_target - self.pos)
            assign_valid = 1.0
        else:
            tgt_dist = 1.0
            tgt_dir  = np.zeros(2, dtype=np.float32)
            assign_valid = 0.0

        base = [
            self.pos[0] / POS_SCALE,
            self.pos[1] / POS_SCALE,
            self.vel[0] / VEL_SCALE,
            self.vel[1] / VEL_SCALE,
            self.energy,
            1.0,
            *n_dist[:5],
            *nearest_n_dir,
            nearest_obs,
            tgt_dist,
            *tgt_dir,
            *obs_dir,
            assign_valid,
        ]
        if include_rel_vel:
            base.extend([float(nearest_rel_vel[0]), float(nearest_rel_vel[1])])
        return np.array(base, dtype=np.float32)