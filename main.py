"""Training entry point — runs the full SAC + curriculum + evolution pipeline.

Saves five checkpoints + metadata.json to `checkpoints/` (or `--checkpoint-dir`).
"""

import argparse
import os
import threading
from training.trainer import Trainer
from utils.checkpoints import DEFAULT_CHECKPOINT_DIR
from utils.config import MAX_EPISODES, MODEL_ARCH, SUPPORTED_MODEL_ARCHS


def main():
    parser = argparse.ArgumentParser(description="Train Goal-Conditioned SAC Drone Swarm.")
    parser.add_argument("--episodes", type=int, default=MAX_EPISODES, help="Number of training episodes")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument(
        "--model-arch",
        type=str,
        default=MODEL_ARCH,
        choices=list(SUPPORTED_MODEL_ARCHS),
        help="Model architecture: 'mlp_sac_v1' (baseline) or 'fusion_sac_v1' (MetaAdapter+GNN+Transformer)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Checkpoint output directory (defaults to 'checkpoints' for mlp_sac_v1 or 'checkpoints/fusion_sac_v1' for fusion_sac_v1)",
    )
    parser.add_argument("--resume", type=str, default=None, help="Resume training from a `latest` checkpoint directory")
    parser.add_argument("--no-dashboard", action="store_true", help="Run headless training without Qt dashboard")
    args = parser.parse_args()

    ckpt_dir = args.checkpoint_dir
    if ckpt_dir is None:
        ckpt_dir = (
            DEFAULT_CHECKPOINT_DIR
            if args.model_arch == MODEL_ARCH
            else os.path.join(DEFAULT_CHECKPOINT_DIR, args.model_arch)
        )

    trainer = Trainer(
        seed=args.seed,
        max_episodes=args.episodes,
        checkpoint_dir=ckpt_dir,
        model_arch=args.model_arch,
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
