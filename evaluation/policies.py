"""Benchmark policies: Random, Heuristic, and Trained SAC."""

from dataclasses import dataclass
import numpy as np
import torch

from core.drone import DIST_SCALE
from ml.gnn.swarm_gnn import SwarmGNN
from ml.marl.actor import SACActorNet
from ml.meta.meta_adapter import MetaAdapter
from ml.transformer.mission_transformer import MissionTransformer
from utils.checkpoints import DEFAULT_CHECKPOINT_DIR, load_checkpoints
from utils.config import ACTION_DIM, FUSED_DIM, STATE_DIM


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
    """Tunable gains for the goal-conditioned rule-based HeuristicPolicy."""
    w_target: float = 1.1
    w_obstacle: float = 2.0
    w_neighbor: float = 1.8
    w_damping: float = 0.60
    obstacle_trigger_dist: float = 4.2
    neighbor_trigger_dist: float = 3.0


class RandomPolicy:
    """Uniform random continuous baseline in [-1, 1]^ACTION_DIM."""

    name = "Random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def act(self, states: np.ndarray) -> np.ndarray:
        actions = self.rng.uniform(-1.0, 1.0, (states.shape[0], ACTION_DIM)).astype(np.float32)
        alive = states[:, ObsIdx.ALIVE] > 0.5
        actions[~alive] = 0.0
        return actions


class HeuristicPolicy:
    """Rule-based baseline using local drone observations only.

    Computes:
        desired = w_target * tgt_dir - w_obstacle * obs_repulsion
                  - w_neighbor * nbr_repulsion - w_damping * vel
    """

    name = "Heuristic"

    def __init__(self, config: HeuristicConfig | None = None):
        self.cfg = config or HeuristicConfig()

    def reset(self, seed: int | None = None):
        pass

    def act(self, states: np.ndarray) -> np.ndarray:
        n_drones = states.shape[0]
        actions = np.zeros((n_drones, ACTION_DIM), dtype=np.float32)

        for i in range(n_drones):
            obs = states[i]
            if obs[ObsIdx.ALIVE] < 0.5:
                continue

            tgt_dir      = obs[ObsIdx.ASSIGNED_TGT_DIR]
            assign_valid = obs[ObsIdx.ASSIGNMENT_VALID] > 0.5
            obs_dir      = obs[ObsIdx.OBS_DIR]
            nbr_dir      = obs[ObsIdx.NEAREST_N_DIR]
            vel          = obs[ObsIdx.VEL]

            obs_dist_world = float(obs[ObsIdx.NEAREST_OBS_DIST]) * DIST_SCALE
            nbr_dist_world = float(obs[ObsIdx.NEIGHBOR_DISTS][0]) * DIST_SCALE

            obs_w = max(0.0, 1.0 - obs_dist_world / self.cfg.obstacle_trigger_dist)
            nbr_w = max(0.0, 1.0 - nbr_dist_world / self.cfg.neighbor_trigger_dist)

            tgt_term = (self.cfg.w_target * tgt_dir) if assign_valid else np.zeros(2, dtype=np.float32)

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
    """Deterministic evaluation wrapper for a trained SAC + representation checkpoint."""

    name = "SAC"

    def __init__(
        self,
        checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR,
        allow_legacy_physics: bool = False,
    ):
        import json
        import os
        meta_path = os.path.join(checkpoint_dir, "metadata.json")
        use_rep = True
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                use_rep = bool(json.load(f).get("use_representation", True))

        self.use_representation = use_rep
        in_dim = FUSED_DIM if use_rep else STATE_DIM
        self.actor = SACActorNet(in_dim, ACTION_DIM)
        self.gnn   = SwarmGNN(STATE_DIM) if use_rep else None
        self.trans = MissionTransformer(STATE_DIM) if use_rep else None
        self.meta  = MetaAdapter(STATE_DIM) if use_rep else None

        info = load_checkpoints(
            checkpoint_dir,
            actor=self.actor,
            gnn=self.gnn,
            trans=self.trans,
            meta=self.meta,
            allow_legacy_physics=allow_legacy_physics,
        )
        self.metadata = info["metadata"]
        self.is_legacy_physics = info["is_legacy_physics"]

        for net in (self.actor, self.gnn, self.trans, self.meta):
            if net is not None:
                net.eval()

    def reset(self, seed: int | None = None):
        pass

    def _fuse(self, s_t: torch.Tensor) -> torch.Tensor:
        if not self.use_representation:
            return s_t
        mask = s_t[..., ObsIdx.ALIVE] > 0.5
        adapted = self.meta(s_t, mask=mask)
        gnn_ctx = self.gnn(adapted, mask=mask)
        mission = self.trans(adapted, mask=mask)
        return torch.cat([adapted, gnn_ctx, mission], dim=-1)

    def act(self, states: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            s_t = torch.from_numpy(np.asarray(states, dtype=np.float32))
            fused = self._fuse(s_t)
            actions = self.actor.deterministic(fused).cpu().numpy().astype(np.float32)
        alive = states[:, ObsIdx.ALIVE] > 0.5
        actions[~alive] = 0.0
        return np.clip(actions, -1.0, 1.0)
