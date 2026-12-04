"""Deterministic scenario specification and replay for fair policy evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from env.swarm_env import SwarmEnv
from utils.config import MAX_STEPS, NUM_DRONES


@dataclass(frozen=True)
class ScenarioSpec:
    """Immutable snapshot of an evaluation scenario's initial conditions."""

    scenario_id: str
    seed: int
    curriculum_ep: int
    curriculum_phase: int
    drone_positions: np.ndarray
    targets: np.ndarray
    obstacles: np.ndarray
    pre_failed_ids: tuple[int, ...]
    horizon: int

    def to_dict(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "seed": int(self.seed),
            "curriculum_ep": int(self.curriculum_ep),
            "curriculum_phase": int(self.curriculum_phase),
            "num_drones": int(self.drone_positions.shape[0]),
            "num_targets": int(self.targets.shape[0]),
            "num_obstacles": int(self.obstacles.shape[0]),
            "pre_failed_ids": list(self.pre_failed_ids),
            "horizon": int(self.horizon),
            "drone_positions": np.round(self.drone_positions, 6).tolist(),
            "targets": np.round(self.targets, 6).tolist(),
            "obstacles": np.round(self.obstacles, 6).tolist(),
        }


def capture_scenario(
    seed: int,
    curriculum_ep: int = 225,
    horizon: int = MAX_STEPS,
    pre_failed_ids: Iterable[int] = (),
) -> ScenarioSpec:
    """Create and snapshot a deterministic scenario for `seed`."""
    env = SwarmEnv(seed=seed)
    env.curriculum_ep = int(curriculum_ep)
    env.reset(seed=seed)

    pre_failed = set(int(i) for i in env.failed_ids)
    pre_failed.update(int(i) for i in pre_failed_ids)
    for d in env.drones:
        if d.id in pre_failed:
            d.alive = False
            d.energy = 0.0
            env.failed_ids.add(d.id)
    pre_failed_tuple = tuple(sorted(pre_failed))

    positions = np.array([d.pos.copy() for d in env.drones], dtype=np.float64)
    return ScenarioSpec(
        scenario_id=f"scn_{seed}",
        seed=int(seed),
        curriculum_ep=int(curriculum_ep),
        curriculum_phase=int(env._curriculum_phase()),
        drone_positions=positions,
        targets=np.array(env.targets, dtype=np.float64).copy(),
        obstacles=np.array(env.obstacles, dtype=np.float64).copy(),
        pre_failed_ids=pre_failed_tuple,
        horizon=int(horizon),
    )


def build_scenario_suite(
    seeds: Iterable[int],
    curriculum_ep: int = 225,
    horizon: int = MAX_STEPS,
) -> list[ScenarioSpec]:
    """Capture deterministic ScenarioSpec objects for all `seeds`."""
    return [
        capture_scenario(seed=int(s), curriculum_ep=curriculum_ep, horizon=horizon)
        for s in seeds
    ]


def apply_scenario(env: SwarmEnv, spec: ScenarioSpec) -> np.ndarray:
    """Restore `env` to the exact initial conditions recorded in `spec`."""
    env.curriculum_ep = int(spec.curriculum_ep)
    env.reset(seed=spec.seed)
    env.targets = spec.targets.copy()
    env.obstacles = spec.obstacles.copy()
    env.failed_ids = set(spec.pre_failed_ids)
    for idx, d in enumerate(env.drones):
        d.pos = spec.drone_positions[idx].copy()
        d.vel = np.zeros(2, dtype=np.float64)
        if d.id in env.failed_ids:
            d.alive = False
            d.energy = 0.0
        else:
            d.alive = True
            d.energy = 1.0
    env.terminated = np.array([not d.alive for d in env.drones], dtype=bool)
    env.t = 0
    env.targets_reached = set()
    env.global_targets_reached = set()
    env.returned_ids = set()
    env.mission_aborted = False
    env.planner.begin_mission(env)
    assert len(env.drones) == NUM_DRONES
    return env.states()
