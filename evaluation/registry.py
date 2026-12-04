"""Centralized policy & architecture registry for DroneOps-AI ablations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch.nn as nn

from ml.marl.actor import SACActorNet
from ml.marl.critic import SACCriticNet
from ml.representation.ablation_encoders import (
    GNNOnlyEncoder,
    MetaOnlyEncoder,
    TransformerOnlyEncoder,
)
from ml.representation.fusion_encoder import FusionEncoder
from utils.config import (
    ACTION_DIM,
    FUSION_ACTOR_INPUT_DIM,
    FUSION_CRITIC_INPUT_DIM,
    FUSION_DIM,
    FUSION_MODEL_ARCH,
    GNN_MODEL_ARCH,
    GNN_SAC_DIM,
    META_MODEL_ARCH,
    META_SAC_DIM,
    MODEL_ARCH,
    STATE_DIM,
    TRANSFORMER_MODEL_ARCH,
    TRANSFORMER_SAC_DIM,
)

RANDOM_ARCH_ID = "random_v1"
HEURISTIC_ARCH_ID = "heuristic_v1"


@dataclass(frozen=True)
class PolicySpec:
    """Immutable specification of a registered policy or SAC architecture."""

    arch_id: str
    display_name: str
    kind: str  # "baseline" | "sac"
    feature_dim: int
    actor_input_dim: int
    critic_input_dim: int
    uses_encoder: bool
    metadata_version: Optional[int]
    encoder_factory: Optional[Callable[[], nn.Module]]
    description: str


POLICY_REGISTRY: dict[str, PolicySpec] = {
    RANDOM_ARCH_ID: PolicySpec(
        arch_id=RANDOM_ARCH_ID,
        display_name="Random",
        kind="baseline",
        feature_dim=STATE_DIM,
        actor_input_dim=STATE_DIM,
        critic_input_dim=0,
        uses_encoder=False,
        metadata_version=None,
        encoder_factory=None,
        description="Uniform random continuous acceleration baseline.",
    ),
    HEURISTIC_ARCH_ID: PolicySpec(
        arch_id=HEURISTIC_ARCH_ID,
        display_name="Heuristic",
        kind="baseline",
        feature_dim=STATE_DIM,
        actor_input_dim=STATE_DIM,
        critic_input_dim=0,
        uses_encoder=False,
        metadata_version=None,
        encoder_factory=None,
        description="Goal-conditioned potential-field heuristic baseline.",
    ),
    MODEL_ARCH: PolicySpec(
        arch_id=MODEL_ARCH,
        display_name="MLP-SAC",
        kind="sac",
        feature_dim=STATE_DIM,
        actor_input_dim=STATE_DIM,
        critic_input_dim=STATE_DIM + ACTION_DIM,
        uses_encoder=False,
        metadata_version=4,
        encoder_factory=None,
        description="Original 20-D shared-policy MLP-SAC baseline.",
    ),
    META_MODEL_ARCH: PolicySpec(
        arch_id=META_MODEL_ARCH,
        display_name="MetaAdapter-SAC",
        kind="sac",
        feature_dim=META_SAC_DIM,
        actor_input_dim=META_SAC_DIM,
        critic_input_dim=META_SAC_DIM + ACTION_DIM,
        uses_encoder=True,
        metadata_version=5,
        encoder_factory=MetaOnlyEncoder,
        description="MetaAdapter-only (FiLM 20 -> 20) ablation with shared SAC.",
    ),
    GNN_MODEL_ARCH: PolicySpec(
        arch_id=GNN_MODEL_ARCH,
        display_name="GNN-SAC",
        kind="sac",
        feature_dim=GNN_SAC_DIM,
        actor_input_dim=GNN_SAC_DIM,
        critic_input_dim=GNN_SAC_DIM + ACTION_DIM,
        uses_encoder=True,
        metadata_version=5,
        encoder_factory=GNNOnlyEncoder,
        description="SwarmGNN-only (raw 20 + kNN GNN 64 = 84) ablation with shared SAC.",
    ),
    TRANSFORMER_MODEL_ARCH: PolicySpec(
        arch_id=TRANSFORMER_MODEL_ARCH,
        display_name="Transformer-SAC",
        kind="sac",
        feature_dim=TRANSFORMER_SAC_DIM,
        actor_input_dim=TRANSFORMER_SAC_DIM,
        critic_input_dim=TRANSFORMER_SAC_DIM + ACTION_DIM,
        uses_encoder=True,
        metadata_version=5,
        encoder_factory=TransformerOnlyEncoder,
        description="MissionTransformer-only (raw 20 + Transformer 64 = 84) ablation with shared SAC.",
    ),
    FUSION_MODEL_ARCH: PolicySpec(
        arch_id=FUSION_MODEL_ARCH,
        display_name="Fusion-SAC",
        kind="sac",
        feature_dim=FUSION_DIM,
        actor_input_dim=FUSION_ACTOR_INPUT_DIM,
        critic_input_dim=FUSION_CRITIC_INPUT_DIM,
        uses_encoder=True,
        metadata_version=5,
        encoder_factory=FusionEncoder,
        description="Full MetaAdapter + parallel SwarmGNN + MissionTransformer (148-D) SAC.",
    ),
}

ALL_ARCH_IDS = tuple(POLICY_REGISTRY.keys())
LEARNED_ARCH_IDS = tuple(k for k, v in POLICY_REGISTRY.items() if v.kind == "sac")


def get_policy_spec(arch_id: str) -> PolicySpec:
    """Return PolicySpec for `arch_id` or raise ValueError if unknown."""
    if arch_id not in POLICY_REGISTRY:
        raise ValueError(
            f"Unknown policy/architecture '{arch_id}'. Registered: {ALL_ARCH_IDS}."
        )
    return POLICY_REGISTRY[arch_id]


def build_encoder(arch_id: str) -> Optional[nn.Module]:
    """Instantiate the representation encoder for `arch_id`, or None for MLP/baselines."""
    spec = get_policy_spec(arch_id)
    if not spec.uses_encoder or spec.encoder_factory is None:
        return None
    return spec.encoder_factory()


def build_actor_critic(arch_id: str) -> tuple[SACActorNet, SACCriticNet]:
    """Instantiate shared SAC Actor and Twin Critics matching `arch_id` dimensions."""
    spec = get_policy_spec(arch_id)
    if spec.kind != "sac":
        raise ValueError(f"'{arch_id}' is a non-learned baseline and has no Actor/Critic.")
    actor = SACActorNet(spec.actor_input_dim, ACTION_DIM)
    critic = SACCriticNet(spec.feature_dim, ACTION_DIM)
    return actor, critic


def load_registered_policy(
    arch_id: str,
    checkpoint_dir: Optional[str] = None,
    seed: int = 2000,
    allow_legacy_physics: bool = False,
    display_name: Optional[str] = None,
):
    """Load an inference policy for `arch_id` with strict metadata validation."""
    from evaluation.policies import HeuristicPolicy, RandomPolicy, SACPolicy

    spec = get_policy_spec(arch_id)
    if arch_id == RANDOM_ARCH_ID:
        pol = RandomPolicy(seed=seed)
    elif arch_id == HEURISTIC_ARCH_ID:
        pol = HeuristicPolicy()
    else:
        if not checkpoint_dir:
            raise FileNotFoundError(
                f"No checkpoint_dir provided for learned policy '{arch_id}'."
            )
        pol = SACPolicy(
            checkpoint_dir=checkpoint_dir,
            allow_legacy_physics=allow_legacy_physics,
            expected_model_arch=arch_id,
        )
    if display_name is not None:
        pol.name = display_name
    else:
        pol.name = spec.display_name
    return pol
