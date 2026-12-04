"""Checkpoint saving, loading, and compatibility validation for MLP-SAC and Fusion-SAC."""

import json
import os
import pickle
import torch

from utils.config import (
    ACTION_DIM,
    BATCH,
    BUFFER_SIZE,
    DRONE_RADIUS,
    FUSION_MODEL_ARCH,
    GAMMA,
    GNN_EDGE_DIM,
    GNN_HIDDEN_DIM,
    GNN_MODEL_ARCH,
    GNN_NUM_LAYERS,
    GNN_OUT_DIM,
    GNN_TOP_K,
    LEARNED_MODEL_ARCHS,
    LR_ACTOR,
    LR_ALPHA,
    LR_CRITIC,
    MAX_EPISODES,
    MAX_STEPS,
    META_ADAPTER_HIDDEN_DIM,
    META_ADAPTER_OUT_DIM,
    META_MODEL_ARCH,
    MISSION_PLANNING_MODE,
    MODEL_ARCH,
    NUM_DRONES,
    OBS_SCHEMA_VERSION,
    OBSTACLE_BODY_RADIUS,
    OBSTACLE_RADIUS,
    PHYSICS_VERSION,
    REWARD_SCALE,
    STATE_DIM,
    SUPPORTED_MODEL_ARCHS,
    TARGET_ENTROPY,
    TAU,
    TRANSFORMER_DROPOUT,
    TRANSFORMER_FF_DIM,
    TRANSFORMER_MODEL_ARCH,
    TRANSFORMER_MODEL_DIM,
    TRANSFORMER_NUM_HEADS,
    TRANSFORMER_NUM_LAYERS,
    TRANSFORMER_OUT_DIM,
    WARMUP_STEPS,
)

DEFAULT_CHECKPOINT_DIR = "checkpoints"
METADATA_FILENAME = "metadata.json"

CHECKPOINT_FILES = {
    "actor": "actor_trained.pth",
    "critic": "critic_trained.pth",
    "encoder": "encoder_trained.pth",
}


def current_metadata(
    training_seed: int | None = None,
    training_episodes: int | None = None,
    model_arch: str = MODEL_ARCH,
) -> dict:
    """Return architecture, physics, and provenance metadata."""
    if model_arch not in SUPPORTED_MODEL_ARCHS:
        raise ValueError(
            f"Unsupported model_arch '{model_arch}'. Expected one of {SUPPORTED_MODEL_ARCHS}."
        )

    base = {
        "version": 4 if model_arch == MODEL_ARCH else 5,
        "model_arch": model_arch,
        "obs_schema_version": OBS_SCHEMA_VERSION,
        "mission_planning_mode": MISSION_PLANNING_MODE,
        "physics_version": PHYSICS_VERSION,
        "num_drones": NUM_DRONES,
        "state_dim": STATE_DIM,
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

    if model_arch != MODEL_ARCH:
        from evaluation.registry import get_policy_spec

        spec = get_policy_spec(model_arch)
        base.update(
            {
                "fused_dim": spec.feature_dim,
                "actor_input_dim": spec.actor_input_dim,
                "critic_input_dim": spec.critic_input_dim,
                "actor_config": {"in_dim": spec.actor_input_dim, "action_dim": ACTION_DIM},
                "critic_config": {"in_dim": spec.critic_input_dim, "action_dim": ACTION_DIM},
                "training_config": {
                    "lr_actor": LR_ACTOR,
                    "lr_critic": LR_CRITIC,
                    "lr_alpha": LR_ALPHA,
                    "gamma": GAMMA,
                    "tau": TAU,
                    "batch_size": BATCH,
                    "buffer_size": BUFFER_SIZE,
                    "warmup_steps": WARMUP_STEPS,
                    "target_entropy": TARGET_ENTROPY,
                    "reward_scale": REWARD_SCALE,
                },
            }
        )
        if model_arch in (META_MODEL_ARCH, FUSION_MODEL_ARCH):
            base["meta_adapter_config"] = {
                "state_dim": STATE_DIM,
                "hidden_dim": META_ADAPTER_HIDDEN_DIM,
                "out_dim": META_ADAPTER_OUT_DIM,
                "scale_range": [0.5, 1.5],
            }
        if model_arch in (GNN_MODEL_ARCH, FUSION_MODEL_ARCH):
            base["gnn_config"] = {
                "in_dim": STATE_DIM,
                "hidden_dim": GNN_HIDDEN_DIM,
                "out_dim": GNN_OUT_DIM,
                "k": GNN_TOP_K,
                "num_layers": GNN_NUM_LAYERS,
                "edge_dim": GNN_EDGE_DIM,
            }
        if model_arch in (TRANSFORMER_MODEL_ARCH, FUSION_MODEL_ARCH):
            base["transformer_config"] = {
                "in_dim": STATE_DIM,
                "model_dim": TRANSFORMER_MODEL_DIM,
                "num_heads": TRANSFORMER_NUM_HEADS,
                "num_layers": TRANSFORMER_NUM_LAYERS,
                "ff_dim": TRANSFORMER_FF_DIM,
                "dropout": TRANSFORMER_DROPOUT,
                "out_dim": TRANSFORMER_OUT_DIM,
            }

    return base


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
    encoder=None,
    model_arch: str = MODEL_ARCH,
) -> str:
    """Save Actor, optional Critic, optional encoder, plus metadata.json atomically."""
    if model_arch in LEARNED_MODEL_ARCHS and model_arch != MODEL_ARCH and encoder is None:
        raise ValueError(f"Saving a '{model_arch}' checkpoint requires an encoder module.")

    os.makedirs(checkpoint_dir, exist_ok=True)
    _atomic_torch_save(
        actor.state_dict(), os.path.join(checkpoint_dir, CHECKPOINT_FILES["actor"])
    )
    if critic is not None:
        _atomic_torch_save(
            critic.state_dict(), os.path.join(checkpoint_dir, CHECKPOINT_FILES["critic"])
        )
    if encoder is not None:
        _atomic_torch_save(
            encoder.state_dict(), os.path.join(checkpoint_dir, CHECKPOINT_FILES["encoder"])
        )

    meta_path = os.path.join(checkpoint_dir, METADATA_FILENAME)
    _atomic_json_dump(
        current_metadata(
            training_seed=training_seed,
            training_episodes=training_episodes,
            model_arch=model_arch,
        ),
        meta_path,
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
    if target_arch not in SUPPORTED_MODEL_ARCHS:
        raise ValueError(
            f"Unsupported checkpoint model_arch '{target_arch}' in '{checkpoint_dir}'."
        )

    expected = current_metadata(model_arch=target_arch)
    check_keys = [
        "model_arch",
        "num_drones",
        "state_dim",
        "action_dim",
        "obs_schema_version",
        "mission_planning_mode",
    ]
    if target_arch != MODEL_ARCH:
        check_keys.extend(["fused_dim", "actor_input_dim", "critic_input_dim"])
    if target_arch in (META_MODEL_ARCH, FUSION_MODEL_ARCH):
        check_keys.append("meta_adapter_config")
    if target_arch in (GNN_MODEL_ARCH, FUSION_MODEL_ARCH):
        check_keys.append("gnn_config")
    if target_arch in (TRANSFORMER_MODEL_ARCH, FUSION_MODEL_ARCH):
        check_keys.append("transformer_config")

    mismatches = [
        f"{k}: saved={saved.get(k)} vs expected={expected[k]}"
        for k in check_keys
        if saved.get(k) != expected[k]
    ]
    if mismatches:
        raise ValueError(
            f"Incompatible checkpoint in '{checkpoint_dir}' "
            f"({', '.join(mismatches)}). Retrain with `python main.py --model-arch {target_arch}`."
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
    encoder=None,
    expected_model_arch: str | None = MODEL_ARCH,
) -> dict:
    """Validate metadata and load Actor (and optional Critic / FusionEncoder) checkpoints."""
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(
            f"Checkpoint directory '{checkpoint_dir}' not found. "
            "Run `python main.py` to train and save checkpoints first."
        )

    meta_info = _validate_metadata(
        checkpoint_dir,
        allow_legacy_physics=allow_legacy_physics,
        expected_model_arch=expected_model_arch,
    )
    saved_arch = meta_info["saved"].get("model_arch", MODEL_ARCH)
    uses_encoder = saved_arch != MODEL_ARCH
    if uses_encoder and encoder is None:
        raise ValueError(
            f"Checkpoint in '{checkpoint_dir}' uses '{saved_arch}', "
            "which requires passing an encoder instance to load_checkpoints()."
        )
    if not uses_encoder and encoder is not None:
        raise ValueError(
            f"Checkpoint in '{checkpoint_dir}' uses '{MODEL_ARCH}' (20-D MLP), "
            "which cannot be loaded with an encoder."
        )

    targets = {"actor": actor}
    if critic is not None:
        targets["critic"] = critic
    if encoder is not None:
        targets["encoder"] = encoder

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
    model_arch: str = MODEL_ARCH,
) -> str:
    """Save full resumable training state atomically (models, targets, optimizers, RNG, replay buffer)."""
    os.makedirs(latest_dir, exist_ok=True)
    _atomic_torch_save(state, os.path.join(latest_dir, "training_state.pt"))
    _atomic_torch_save(replay_buffer_items, os.path.join(latest_dir, "replay_buffer.pt"))
    meta_path = os.path.join(latest_dir, METADATA_FILENAME)
    _atomic_json_dump(
        current_metadata(
            training_seed=training_seed,
            training_episodes=training_episodes,
            model_arch=model_arch,
        ),
        meta_path,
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
