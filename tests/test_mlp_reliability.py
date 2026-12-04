"""Production reliability tests for MLP-SAC: atomic checkpoints, corruption handling, and seeded env."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from env.swarm_env import SwarmEnv
from ml.marl.actor import SACActorNet
from ml.marl.critic import SACCriticNet
from utils.checkpoints import (
    CHECKPOINT_FILES,
    METADATA_FILENAME,
    current_metadata,
    load_checkpoints,
    load_training_state,
    save_checkpoints,
)


def test_atomic_checkpoint_and_corruption_rejection(tmp_path):
    actor = SACActorNet(20, 2)
    critic = SACCriticNet(20, 2)
    ckpt_dir = tmp_path / "mlp_ckpt"
    save_checkpoints(str(ckpt_dir), actor, critic, training_seed=42, training_episodes=1)

    # Atomic save leaves no temporary files behind.
    assert not any(".tmp." in f for f in os.listdir(ckpt_dir))

    # Corrupt JSON metadata.
    bad_json_dir = tmp_path / "bad_json"
    bad_json_dir.mkdir()
    (bad_json_dir / METADATA_FILENAME).write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or unreadable metadata"):
        load_checkpoints(str(bad_json_dir), actor=actor)

    # Corrupt .pth weights.
    corrupt_pth_dir = tmp_path / "corrupt_pth"
    corrupt_pth_dir.mkdir()
    (corrupt_pth_dir / METADATA_FILENAME).write_text(json.dumps(current_metadata()), encoding="utf-8")
    (corrupt_pth_dir / CHECKPOINT_FILES["actor"]).write_bytes(b"corrupted bytes")
    with pytest.raises(ValueError, match="Corrupt or unreadable checkpoint"):
        load_checkpoints(str(corrupt_pth_dir), actor=actor)

    # Incompatible schema rejection.
    bad_meta_dir = tmp_path / "bad_schema"
    bad_meta_dir.mkdir()
    meta = current_metadata()
    meta["state_dim"] = 19
    (bad_meta_dir / METADATA_FILENAME).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        load_checkpoints(str(bad_meta_dir), actor=actor)

    # Corrupt resumable training_state.pt.
    bad_latest = tmp_path / "bad_latest"
    bad_latest.mkdir()
    (bad_latest / METADATA_FILENAME).write_text(json.dumps(current_metadata()), encoding="utf-8")
    (bad_latest / "training_state.pt").write_bytes(b"bad")
    (bad_latest / "replay_buffer.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt resumable checkpoint"):
        load_training_state(str(bad_latest))


def test_seeded_env_reproducibility_and_tanh_saturation_stability():
    env1 = SwarmEnv(seed=500)
    env2 = SwarmEnv(seed=500)
    env1.curriculum_ep = 225
    env2.curriculum_ep = 225

    obs1 = env1.reset(seed=500)
    obs2 = env2.reset(seed=500)
    assert np.allclose(obs1, obs2)

    actions = np.ones((6, 2), dtype=np.float32) * 0.25
    for step in range(10):
        if step == 4:
            env1.drones[2].alive = False
            env1.drones[2].energy = 0.0
            env2.drones[2].alive = False
            env2.drones[2].energy = 0.0
        o1, r1, d1 = env1.step(actions)
        o2, r2, d2 = env2.step(actions)
        assert np.allclose(o1, o2)
        assert np.allclose(r1, r2)
        assert d1 == d2
        if step >= 4:
            assert np.all(o1[2] == 0.0)

    # Tanh saturation log-prob stability.
    actor = SACActorNet(20, 2)
    extreme = torch.full((4, 20), 25.0)
    action, logp = actor.sample(extreme)
    assert torch.all(action >= -1.0) and torch.all(action <= 1.0)
    assert torch.isfinite(logp).all()
