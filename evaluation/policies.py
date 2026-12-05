"""Benchmark policies: Random, Heuristic, and Trained MLP-SAC."""

from dataclasses import dataclass
import numpy as np
import torch

from core.drone import DIST_SCALE
from ml.marl.actor import SACActorNet
from utils.checkpoints import DEFAULT_CHECKPOINT_DIR, load_checkpoints, read_checkpoint_metadata
from utils.config import (
    ACTION_DIM,
    COLLISION_AWARE_MODEL_ARCH,
    COLLISION_AWARE_STATE_DIM,
    MODEL_ARCH,
    NUM_DRONES,
    STATE_DIM,
    UNASSIGNED_STANDBY_DAMPING,
)


class ObsIdx:
    """Named slices/indices matching Drone.state() 20-dim goal-conditioned layout."""
    POS               = slice(0, 2)
    VEL               = slice(2, 4)
    ENERGY            = 4
    ALIVE             = 5
    NEIGHBOR_DISTS    = slice(6, 11)
    NEAREST_N_DIR     = slice(11, 13)
    NEAREST_OBS_DIST  = 13
    GOAL_DISTANCE     = 14
    GOAL_DIRECTION    = slice(15, 17)
    OBS_DIR           = slice(17, 19)
    GOAL_VALID        = 19
    # Backward-compatible aliases
    ASSIGNED_TGT_DIST = GOAL_DISTANCE
    ASSIGNED_TGT_DIR  = GOAL_DIRECTION
    ASSIGNMENT_VALID  = GOAL_VALID


@dataclass
class HeuristicConfig:
    w_target: float = 1.0
    w_obstacle: float = 1.4
    w_neighbor: float = 1.1
    w_damping: float = 0.25
    obs_trigger_dist: float = 4.0
    nbr_trigger_dist: float = 2.0


class RandomPolicy:
    """Uniform random continuous acceleration baseline within [-1, 1]^2."""

    name = "Random"

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def act(self, states: np.ndarray) -> np.ndarray:
        actions = self.rng.uniform(-1.0, 1.0, size=(NUM_DRONES, ACTION_DIM)).astype(np.float32)
        alive = states[:, ObsIdx.ALIVE] > 0.5
        actions[~alive] = 0.0
        return actions


class HeuristicPolicy:
    """Goal-conditioned potential-field heuristic using 20-dim local observations."""

    name = "Heuristic"

    def __init__(self, config: HeuristicConfig | None = None):
        self.cfg = config or HeuristicConfig()

    def reset(self, seed: int | None = None):
        pass

    def act(self, states: np.ndarray) -> np.ndarray:
        n = states.shape[0]
        actions = np.zeros((n, ACTION_DIM), dtype=np.float32)
        for i in range(n):
            if states[i, ObsIdx.ALIVE] <= 0.5:
                continue

            vel = states[i, ObsIdx.VEL]
            tgt_valid = states[i, ObsIdx.ASSIGNMENT_VALID] > 0.5
            tgt_dir = states[i, ObsIdx.ASSIGNED_TGT_DIR]
            tgt_term = self.cfg.w_target * tgt_dir if tgt_valid else np.zeros(2, dtype=np.float32)

            obs_dist = float(states[i, ObsIdx.NEAREST_OBS_DIST]) * DIST_SCALE
            obs_dir = states[i, ObsIdx.OBS_DIR]
            obs_w = max(0.0, (self.cfg.obs_trigger_dist - obs_dist) / self.cfg.obs_trigger_dist)

            nbr_dist = float(states[i, ObsIdx.NEIGHBOR_DISTS][0]) * DIST_SCALE
            nbr_dir = states[i, ObsIdx.NEAREST_N_DIR]
            nbr_w = max(0.0, (self.cfg.nbr_trigger_dist - nbr_dist) / self.cfg.nbr_trigger_dist)

            desired = (
                tgt_term
                - self.cfg.w_obstacle * obs_w * obs_dir
                - self.cfg.w_neighbor * nbr_w * nbr_dir
                - self.cfg.w_damping * vel
            )

            norm = float(np.linalg.norm(desired))
            if norm > 1.0:
                desired = desired / norm
            actions[i] = np.clip(desired, -1.0, 1.0).astype(np.float32)

        return actions


class SACPolicy:
    """Deterministic evaluation wrapper for a trained MLP-SAC checkpoint."""

    name = "SAC"

    def __init__(
        self,
        checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR,
        allow_legacy_physics: bool = False,
        unassigned_standby: bool | None = None,
        expected_model_arch: str | None = None,
    ):
        saved_meta = read_checkpoint_metadata(checkpoint_dir)
        self.model_arch = saved_meta.get("model_arch", MODEL_ARCH)
        if expected_model_arch is not None and self.model_arch != expected_model_arch:
            raise ValueError(
                f"Expected model_arch '{expected_model_arch}', got '{self.model_arch}' in '{checkpoint_dir}'."
            )
        self.state_dim = (
            COLLISION_AWARE_STATE_DIM
            if self.model_arch == COLLISION_AWARE_MODEL_ARCH
            else STATE_DIM
        )
        self.actor = SACActorNet(self.state_dim, ACTION_DIM)
        info = load_checkpoints(
            checkpoint_dir,
            actor=self.actor,
            allow_legacy_physics=allow_legacy_physics,
            expected_model_arch=self.model_arch,
        )
        self.metadata = info["metadata"]
        self.is_legacy_physics = info["is_legacy_physics"]
        self.unassigned_standby = (
            bool(self.metadata.get("unassigned_standby", False))
            if unassigned_standby is None
            else bool(unassigned_standby)
        )
        self.actor.eval()

    def reset(self, seed: int | None = None):
        pass

    def act(self, states: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            s_t = torch.from_numpy(np.asarray(states, dtype=np.float32))
            actions = self.actor.deterministic(s_t).cpu().numpy().astype(np.float32)
        alive = states[:, ObsIdx.ALIVE] > 0.5
        actions[~alive] = 0.0
        if self.unassigned_standby:
            unassigned = alive & (states[:, ObsIdx.GOAL_VALID] < 0.5)
            if np.any(unassigned):
                actions[unassigned] = np.clip(
                    -UNASSIGNED_STANDBY_DAMPING * states[unassigned, ObsIdx.VEL],
                    -1.0,
                    1.0,
                ).astype(np.float32)
        return np.clip(actions, -1.0, 1.0)
