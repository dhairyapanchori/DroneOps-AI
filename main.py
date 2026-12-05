"""Training entry point — runs the shared-policy Goal-Conditioned MLP-SAC pipeline.

Saves actor_trained.pth, critic_trained.pth, metadata.json, training curves,
and resumable `latest/` state to `checkpoints/` (or `--checkpoint-dir`).
"""

import argparse
import threading

from training.trainer import Trainer
from utils.checkpoints import DEFAULT_CHECKPOINT_DIR
from utils.config import (
    ALLOCATOR_MODE_GREEDY,
    ALLOCATOR_MODE_OPTIMAL,
    MAX_EPISODES,
    MODEL_ARCH,
    REWARD_MODE_BASELINE,
    REWARD_MODE_PROGRESS,
    SUPPORTED_MODEL_ARCHS,
)


def main():
    parser = argparse.ArgumentParser(description="Train Goal-Conditioned MLP-SAC Drone Swarm.")
    parser.add_argument("--episodes", type=int, default=MAX_EPISODES, help="Number of training episodes")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument(
        "--model-arch",
        type=str,
        default=MODEL_ARCH,
        choices=list(SUPPORTED_MODEL_ARCHS),
        help="Model architecture (20-D baseline or 22-D collision-aware)",
    )
    parser.add_argument("--checkpoint-dir", type=str, default=DEFAULT_CHECKPOINT_DIR, help="Checkpoint output directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume training from a `latest` checkpoint directory")
    parser.add_argument(
        "--reward-mode",
        type=str,
        default=REWARD_MODE_BASELINE,
        choices=[REWARD_MODE_BASELINE, REWARD_MODE_PROGRESS],
        help="Reward shaping mode",
    )
    parser.add_argument(
        "--allocator-mode",
        type=str,
        default=ALLOCATOR_MODE_GREEDY,
        choices=[ALLOCATOR_MODE_GREEDY, ALLOCATOR_MODE_OPTIMAL],
        help="Task allocation strategy",
    )
    parser.add_argument("--stagnation-reassign", action="store_true", help="Enable progress-stagnation task reassignment")
    parser.add_argument("--unassigned-standby", action="store_true", help="Apply damped standby control to unassigned live drones")
    parser.add_argument("--cpa-risk-weight", type=float, default=None, help="Override predictive drone CPA risk weight")
    parser.add_argument("--obs-cpa-risk-weight", type=float, default=None, help="Override predictive obstacle CPA risk weight")
    parser.add_argument("--no-dashboard", action="store_true", help="Run headless training without Qt dashboard")
    args = parser.parse_args()

    trainer = Trainer(
        seed=args.seed,
        max_episodes=args.episodes,
        checkpoint_dir=args.checkpoint_dir,
        reward_mode=args.reward_mode,
        allocator_mode=args.allocator_mode,
        stagnation_reassign=args.stagnation_reassign,
        unassigned_standby=args.unassigned_standby,
        model_arch=args.model_arch,
        cpa_risk_weight=args.cpa_risk_weight,
        obs_cpa_risk_weight=args.obs_cpa_risk_weight,
    )
    if args.resume:
        resumed_ep = trainer.resume_from(args.resume)
        print(f"[Main] Resumed training from '{args.resume}' at episode {resumed_ep}")

    if args.no_dashboard:
        trainer.train()
        return

    from visualization.training_dashboard import TrainingDashboard
    dashboard = TrainingDashboard(trainer)
    train_thread = threading.Thread(target=trainer.train, daemon=True)
    train_thread.start()
    dashboard.run()


if __name__ == "__main__":
    main()
