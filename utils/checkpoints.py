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

from utils.config import ACTION_DIM, FUSED_DIM, NUM_DRONES, STATE_DIM

DEFAULT_CHECKPOINT_DIR = "checkpoints"
METADATA_FILENAME = "metadata.json"

CHECKPOINT_FILES = {
    "actor": "actor_trained.pth",
    "critic": "critic_trained.pth",
    "gnn": "gnn_trained.pth",
    "trans": "trans_trained.pth",
    "meta": "meta_trained.pth",
}


def current_metadata() -> dict:
    """Return architecture metadata for the current configuration."""
    return {
        "version": 2,
        "num_drones": NUM_DRONES,
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "fused_dim": FUSED_DIM,
    }


def save_checkpoints(
    checkpoint_dir: str,
    actor,
    critic,
    gnn,
    trans,
    meta,
) -> str:
    """Save all five model state dicts and architecture metadata."""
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
        json.dump(current_metadata(), f, indent=2)
    return checkpoint_dir


def _validate_metadata(checkpoint_dir: str) -> None:
    meta_path = os.path.join(checkpoint_dir, METADATA_FILENAME)
    if not os.path.exists(meta_path):
        raise ValueError(
            f"Checkpoint directory '{checkpoint_dir}' is missing '{METADATA_FILENAME}'. "
            "Legacy or unversioned checkpoints cannot be loaded safely. "
            "Please retrain with `python main.py`."
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        saved = json.load(f)

    expected = current_metadata()
    mismatches = [
        f"{k}: saved={saved.get(k)} vs expected={expected[k]}"
        for k in ("num_drones", "state_dim", "action_dim", "fused_dim")
        if saved.get(k) != expected[k]
    ]
    if mismatches:
        raise ValueError(
            f"Incompatible checkpoint dimensions in '{checkpoint_dir}' "
            f"({', '.join(mismatches)}). Retrain with `python main.py`."
        )


def load_checkpoints(
    checkpoint_dir: str,
    actor,
    gnn,
    trans,
    meta,
    critic=None,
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

    _validate_metadata(checkpoint_dir)

    targets = {"actor": actor, "gnn": gnn, "trans": trans, "meta": meta}
    if critic is not None:
        targets["critic"] = critic

    loaded = {}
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
