"""Atomic checkpoint saving, loading, and compatibility validation for MLP-SAC."""

import json
import os
import pickle
import torch

from utils.config import (
    ACTION_DIM,
    ALLOCATOR_MODE_GREEDY,
    COLLISION_AWARE_MODEL_ARCH,
    COLLISION_AWARE_STATE_DIM,
    CPA_HORIZON,
    CPA_RISK_WEIGHT,
    CPA_WARNING_DIST,
    DRONE_RADIUS,
    MAX_EPISODES,
    MAX_STEPS,
    MISSION_PLANNING_MODE,
    MODEL_ARCH,
    NUM_DRONES,
    OBS_SCHEMA_COLLISION_V2,
    OBS_SCHEMA_VERSION,
    OBSTACLE_BODY_RADIUS,
    OBSTACLE_RADIUS,
    OBS_CPA_RISK_WEIGHT,
    PHYSICS_VERSION,
    REWARD_MODE_BASELINE,
    STATE_DIM,
    SUPPORTED_MODEL_ARCHS,
)

DEFAULT_CHECKPOINT_DIR = "checkpoints"
METADATA_FILENAME = "metadata.json"

CHECKPOINT_FILES = {
    "actor": "actor_trained.pth",
    "critic": "critic_trained.pth",
}


def current_metadata(
    training_seed: int | None = None,
    training_episodes: int | None = None,
    reward_mode: str = REWARD_MODE_BASELINE,
    allocator_mode: str = ALLOCATOR_MODE_GREEDY,
    stagnation_reassign: bool = False,
    unassigned_standby: bool = False,
    model_arch: str = MODEL_ARCH,
    cpa_risk_weight: float = 0.0,
    obs_cpa_risk_weight: float = 0.0,
) -> dict:
    """Return architecture, physics, reward/allocator, and provenance metadata."""
    if model_arch not in SUPPORTED_MODEL_ARCHS:
        raise ValueError(f"Unsupported model_arch '{model_arch}'. Expected {SUPPORTED_MODEL_ARCHS}.")
    is_col_aware = model_arch == COLLISION_AWARE_MODEL_ARCH
    meta = {
        "version": 5 if is_col_aware else 4,
        "model_arch": model_arch,
        "obs_schema_version": OBS_SCHEMA_COLLISION_V2 if is_col_aware else OBS_SCHEMA_VERSION,
        "mission_planning_mode": MISSION_PLANNING_MODE,
        "physics_version": PHYSICS_VERSION,
        "reward_mode": reward_mode,
        "allocator_mode": allocator_mode,
        "stagnation_reassign": bool(stagnation_reassign),
        "unassigned_standby": bool(unassigned_standby),
        "num_drones": NUM_DRONES,
        "state_dim": COLLISION_AWARE_STATE_DIM if is_col_aware else STATE_DIM,
        "action_dim": ACTION_DIM,
        "training_seed": training_seed,
        "training_episodes": training_episodes if training_episodes is not None else MAX_EPISODES,
        "env_config": {
            "max_steps": MAX_STEPS,
            "drone_radius": DRONE_RADIUS,
            "obstacle_radius": OBSTACLE_RADIUS,
            "obstacle_body_radius": OBSTACLE_BODY_RADIUS,
        },
    }
    if is_col_aware:
        meta["collision_risk_config"] = {
            "cpa_horizon": CPA_HORIZON,
            "cpa_warning_dist": CPA_WARNING_DIST,
            "cpa_risk_weight": float(cpa_risk_weight if cpa_risk_weight else CPA_RISK_WEIGHT),
            "obs_cpa_risk_weight": float(obs_cpa_risk_weight if obs_cpa_risk_weight else OBS_CPA_RISK_WEIGHT),
        }
    return meta


def _atomic_torch_save(obj, target_path: str) -> None:
    """Write a PyTorch artifact to a temporary file and atomically replace target_path."""
    tmp_path = f"{target_path}.tmp.{os.getpid()}"
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, target_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _atomic_json_dump(data: dict, target_path: str) -> None:
    """Write JSON to a temporary file, flush, and atomically replace target_path."""
    tmp_path = f"{target_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def save_checkpoints(
    checkpoint_dir: str,
    actor,
    critic=None,
    training_seed: int | None = None,
    training_episodes: int | None = None,
    reward_mode: str = REWARD_MODE_BASELINE,
    allocator_mode: str = ALLOCATOR_MODE_GREEDY,
    stagnation_reassign: bool = False,
    unassigned_standby: bool = False,
    model_arch: str = MODEL_ARCH,
    cpa_risk_weight: float = 0.0,
    obs_cpa_risk_weight: float = 0.0,
) -> str:
    """Save Actor (and optional Critic) state dicts plus metadata.json atomically."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    _atomic_torch_save(
        actor.state_dict(), os.path.join(checkpoint_dir, CHECKPOINT_FILES["actor"])
    )
    if critic is not None:
        _atomic_torch_save(
            critic.state_dict(), os.path.join(checkpoint_dir, CHECKPOINT_FILES["critic"])
        )

    _atomic_json_dump(
        current_metadata(
            training_seed=training_seed,
            training_episodes=training_episodes,
            reward_mode=reward_mode,
            allocator_mode=allocator_mode,
            stagnation_reassign=stagnation_reassign,
            unassigned_standby=unassigned_standby,
            model_arch=model_arch,
            cpa_risk_weight=cpa_risk_weight,
            obs_cpa_risk_weight=obs_cpa_risk_weight,
        ),
        os.path.join(checkpoint_dir, METADATA_FILENAME),
    )
    return checkpoint_dir


def read_checkpoint_metadata(checkpoint_dir: str) -> dict:
    """Read and return raw metadata.json from a checkpoint directory."""
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(
            f"Checkpoint directory '{checkpoint_dir}' not found. "
            "Run `python main.py` to train and save checkpoints first."
        )
    meta_path = os.path.join(checkpoint_dir, METADATA_FILENAME)
    if not os.path.exists(meta_path):
        raise ValueError(
            f"Checkpoint directory '{checkpoint_dir}' is missing '{METADATA_FILENAME}'. "
            "Legacy or unversioned checkpoints cannot be loaded safely. "
            "Please retrain with `python main.py`."
        )
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Corrupt or unreadable metadata file '{meta_path}': {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Invalid metadata format in '{meta_path}': expected JSON object.")
    return data


def _validate_metadata(
    checkpoint_dir: str,
    allow_legacy_physics: bool = False,
    expected_model_arch: str | None = MODEL_ARCH,
) -> dict:
    saved = read_checkpoint_metadata(checkpoint_dir)
    target_arch = expected_model_arch or saved.get("model_arch", MODEL_ARCH)
    expected = current_metadata(model_arch=target_arch)
    mismatches = [
        f"{k}: saved={saved.get(k)} vs expected={expected[k]}"
        for k in (
            "model_arch",
            "num_drones",
            "state_dim",
            "action_dim",
            "obs_schema_version",
            "mission_planning_mode",
        )
        if saved.get(k) != expected[k]
    ]
    if mismatches:
        raise ValueError(
            f"Incompatible checkpoint in '{checkpoint_dir}' "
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
    critic=None,
    allow_legacy_physics: bool = False,
    expected_model_arch: str | None = MODEL_ARCH,
) -> dict:
    """Validate metadata and load Actor (and optional Critic) checkpoints."""
    meta_info = _validate_metadata(
        checkpoint_dir,
        allow_legacy_physics=allow_legacy_physics,
        expected_model_arch=expected_model_arch,
    )

    targets = {"actor": actor}
    if critic is not None:
        targets["critic"] = critic

    loaded = {"is_legacy_physics": meta_info["is_legacy_physics"], "metadata": meta_info["saved"]}
    for key, net in targets.items():
        path = os.path.join(checkpoint_dir, CHECKPOINT_FILES[key])
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing checkpoint file '{path}'. Run `python main.py` to retrain."
            )
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except (RuntimeError, EOFError, pickle.UnpicklingError, OSError, ValueError) as exc:
            raise ValueError(f"Corrupt or unreadable checkpoint file '{path}': {exc}") from exc
        try:
            net.load_state_dict(state)
        except (RuntimeError, TypeError, AttributeError) as exc:
            raise ValueError(
                f"Incompatible tensor shapes in '{path}': {exc}. "
                "Please retrain with `python main.py`."
            ) from exc
        net.eval()
        loaded[key] = path
    return loaded


def save_training_state(
    latest_dir: str,
    state: dict,
    replay_buffer_items: list,
    training_seed: int | None = None,
    training_episodes: int | None = None,
    reward_mode: str = REWARD_MODE_BASELINE,
    allocator_mode: str = ALLOCATOR_MODE_GREEDY,
    stagnation_reassign: bool = False,
    unassigned_standby: bool = False,
    model_arch: str = MODEL_ARCH,
    cpa_risk_weight: float = 0.0,
    obs_cpa_risk_weight: float = 0.0,
) -> str:
    """Save full resumable training state atomically (models, targets, optimizers, RNG, replay buffer)."""
    os.makedirs(latest_dir, exist_ok=True)
    _atomic_torch_save(state, os.path.join(latest_dir, "training_state.pt"))
    _atomic_torch_save(replay_buffer_items, os.path.join(latest_dir, "replay_buffer.pt"))
    _atomic_json_dump(
        current_metadata(
            training_seed=training_seed,
            training_episodes=training_episodes,
            reward_mode=reward_mode,
            allocator_mode=allocator_mode,
            stagnation_reassign=stagnation_reassign,
            unassigned_standby=unassigned_standby,
            model_arch=model_arch,
            cpa_risk_weight=cpa_risk_weight,
            obs_cpa_risk_weight=obs_cpa_risk_weight,
        ),
        os.path.join(latest_dir, METADATA_FILENAME),
    )
    return latest_dir


def load_training_state(
    latest_dir: str,
    allow_legacy_physics: bool = False,
    expected_model_arch: str | None = MODEL_ARCH,
) -> tuple[dict, list, dict]:
    """Validate metadata and load resumable training state + replay buffer."""
    if not os.path.isdir(latest_dir):
        raise FileNotFoundError(f"Resume checkpoint directory '{latest_dir}' not found.")
    meta_info = _validate_metadata(
        latest_dir,
        allow_legacy_physics=allow_legacy_physics,
        expected_model_arch=expected_model_arch,
    )
    state_path = os.path.join(latest_dir, "training_state.pt")
    buf_path = os.path.join(latest_dir, "replay_buffer.pt")
    if not os.path.exists(state_path) or not os.path.exists(buf_path):
        raise FileNotFoundError(
            f"Incomplete resumable checkpoint in '{latest_dir}' "
            "(missing training_state.pt or replay_buffer.pt)."
        )
    try:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        buf_items = torch.load(buf_path, map_location="cpu", weights_only=False)
    except (RuntimeError, EOFError, pickle.UnpicklingError, OSError, ValueError) as exc:
        raise ValueError(f"Corrupt resumable checkpoint in '{latest_dir}': {exc}") from exc
    return state, buf_items, meta_info["saved"]
