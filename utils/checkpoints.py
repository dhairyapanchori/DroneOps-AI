"""Checkpoint saving, loading, and compatibility validation.

All current checkpoints live in `checkpoints/` alongside `metadata.json`
recording the network dimensions (`STATE_DIM`, `ACTION_DIM`, `FUSED_DIM`,
`NUM_DRONES`). Legacy root-level `*_trained.pth` files (16-dim state,
4-dim action, 144-dim fused) are preserved untouched and explicitly
rejected as incompatible rather than silently loaded or overwritten.
"""

import json
import os
import torch

from utils.config import (
    ACTION_DIM,
    DRONE_RADIUS,
    FUSED_DIM,
    MAX_EPISODES,
    MAX_STEPS,
    MISSION_PLANNING_MODE,
    NUM_DRONES,
    OBS_SCHEMA_VERSION,
    OBSTACLE_BODY_RADIUS,
    OBSTACLE_RADIUS,
    PHYSICS_VERSION,
    STATE_DIM,
)

DEFAULT_CHECKPOINT_DIR = "checkpoints"
METADATA_FILENAME = "metadata.json"

CHECKPOINT_FILES = {
    "actor": "actor_trained.pth",
    "critic": "critic_trained.pth",
    "gnn": "gnn_trained.pth",
    "trans": "trans_trained.pth",
    "meta": "meta_trained.pth",
}


def current_metadata(
    training_seed: int | None = None,
    training_episodes: int | None = None,
    use_representation: bool = True,
) -> dict:
    """Return architecture, physics, and provenance metadata for the current configuration."""
    return {
        "version": 3,
        "obs_schema_version": OBS_SCHEMA_VERSION,
        "mission_planning_mode": MISSION_PLANNING_MODE,
        "physics_version": PHYSICS_VERSION,
        "use_representation": use_representation,
        "num_drones": NUM_DRONES,
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "fused_dim": FUSED_DIM if use_representation else STATE_DIM,
        "training_seed": training_seed,
        "training_episodes": training_episodes if training_episodes is not None else MAX_EPISODES,
        "env_config": {
            "max_steps": MAX_STEPS,
            "drone_radius": DRONE_RADIUS,
            "obstacle_radius": OBSTACLE_RADIUS,
            "obstacle_body_radius": OBSTACLE_BODY_RADIUS,
        },
    }


def save_checkpoints(
    checkpoint_dir: str,
    actor,
    critic,
    gnn,
    trans,
    meta,
    training_seed: int | None = None,
    training_episodes: int | None = None,
    use_representation: bool = True,
) -> str:
    """Save model state dicts and architecture/provenance metadata."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    nets = {
        "actor": actor,
        "critic": critic,
        "gnn": gnn,
        "trans": trans,
        "meta": meta,
    }
    for key, net in nets.items():
        if net is not None:
            torch.save(net.state_dict(), os.path.join(checkpoint_dir, CHECKPOINT_FILES[key]))

    meta_path = os.path.join(checkpoint_dir, METADATA_FILENAME)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            current_metadata(
                training_seed=training_seed,
                training_episodes=training_episodes,
                use_representation=use_representation,
            ),
            f,
            indent=2,
        )
    return checkpoint_dir


def save_training_state(
    latest_dir: str,
    state: dict,
    replay_buffer_items: list,
    training_seed: int | None = None,
    training_episodes: int | None = None,
    use_representation: bool = True,
) -> str:
    """Save full resumable training state (models, targets, optimizers, RNG, replay buffer)."""
    os.makedirs(latest_dir, exist_ok=True)
    torch.save(state, os.path.join(latest_dir, "training_state.pt"))
    torch.save(replay_buffer_items, os.path.join(latest_dir, "replay_buffer.pt"))
    meta_path = os.path.join(latest_dir, METADATA_FILENAME)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            current_metadata(
                training_seed=training_seed,
                training_episodes=training_episodes,
                use_representation=use_representation,
            ),
            f,
            indent=2,
        )
    return latest_dir


def load_training_state(latest_dir: str, allow_legacy_physics: bool = False) -> tuple[dict, list, dict]:
    """Validate metadata and load resumable training state + replay buffer."""
    if not os.path.isdir(latest_dir):
        raise FileNotFoundError(f"Resume checkpoint directory '{latest_dir}' not found.")
    meta_info = _validate_metadata(latest_dir, allow_legacy_physics=allow_legacy_physics)
    state_path = os.path.join(latest_dir, "training_state.pt")
    buf_path = os.path.join(latest_dir, "replay_buffer.pt")
    if not os.path.exists(state_path) or not os.path.exists(buf_path):
        raise FileNotFoundError(
            f"Incomplete resumable checkpoint in '{latest_dir}' "
            "(missing training_state.pt or replay_buffer.pt)."
        )
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    buf_items = torch.load(buf_path, map_location="cpu", weights_only=False)
    return state, buf_items, meta_info["saved"]


def _validate_metadata(checkpoint_dir: str, allow_legacy_physics: bool = False) -> dict:
    meta_path = os.path.join(checkpoint_dir, METADATA_FILENAME)
    if not os.path.exists(meta_path):
        raise ValueError(
            f"Checkpoint directory '{checkpoint_dir}' is missing '{METADATA_FILENAME}'. "
            "Legacy or unversioned checkpoints cannot be loaded safely. "
            "Please retrain with `python main.py`."
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        saved = json.load(f)

    expected = current_metadata(use_representation=bool(saved.get("use_representation", True)))
    mismatches = [
        f"{k}: saved={saved.get(k)} vs expected={expected[k]}"
        for k in (
            "num_drones",
            "state_dim",
            "action_dim",
            "fused_dim",
            "obs_schema_version",
            "mission_planning_mode",
        )
        if saved.get(k) != expected[k]
    ]
    if mismatches:
        raise ValueError(
            f"Incompatible checkpoint dimensions in '{checkpoint_dir}' "
            f"({', '.join(mismatches)}). Retrain with `python main.py`."
        )

    saved_phys = saved.get("physics_version", "pre_collision_legacy")
    is_legacy_physics = saved_phys != PHYSICS_VERSION
    if is_legacy_physics and not allow_legacy_physics:
        raise ValueError(
            f"Checkpoint in '{checkpoint_dir}' was trained under '{saved_phys}' "
            f"(current environment uses '{PHYSICS_VERSION}'). "
            "Retrain with `python main.py` or pass allow_legacy_physics=True for transfer evaluation."
        )
    return {"saved": saved, "is_legacy_physics": is_legacy_physics}


def load_checkpoints(
    checkpoint_dir: str,
    actor,
    gnn,
    trans,
    meta,
    critic=None,
    allow_legacy_physics: bool = False,
) -> dict:
    """Validate metadata and load checkpoints into the provided networks.

    Raises FileNotFoundError if any required checkpoint is missing, or
    ValueError if checkpoint metadata/shapes do not match the current config.
    """
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(
            f"Checkpoint directory '{checkpoint_dir}' not found. "
            "Run `python main.py` to train and save checkpoints first."
        )

    meta_info = _validate_metadata(checkpoint_dir, allow_legacy_physics=allow_legacy_physics)

    targets = {"actor": actor}
    for key, net in (("gnn", gnn), ("trans", trans), ("meta", meta), ("critic", critic)):
        if net is not None:
            targets[key] = net

    loaded = {"is_legacy_physics": meta_info["is_legacy_physics"], "metadata": meta_info["saved"]}
    for key, net in targets.items():
        path = os.path.join(checkpoint_dir, CHECKPOINT_FILES[key])
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing checkpoint file '{path}'. Run `python main.py` to retrain."
            )
        state = torch.load(path, map_location="cpu", weights_only=True)
        try:
            net.load_state_dict(state)
        except RuntimeError as exc:
            raise ValueError(
                f"Incompatible tensor shapes in '{path}': {exc}. "
                "Please retrain with `python main.py`."
            ) from exc
        net.eval()
        loaded[key] = path
    return loaded
