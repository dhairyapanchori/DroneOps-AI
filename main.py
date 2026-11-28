"""Training entry point — runs the full SAC + curriculum + evolution pipeline.

Saves five checkpoints + metadata.json to `checkpoints/` (or `--checkpoint-dir`).
"""

import argparse
import threading
from training.trainer import Trainer
from utils.checkpoints import DEFAULT_CHECKPOINT_DIR
from utils.config import MAX_EPISODES


def main():
    parser = argparse.ArgumentParser(description="Train Goal-Conditioned SAC Drone Swarm.")
    parser.add_argument("--episodes", type=int, default=MAX_EPISODES, help="Number of training episodes")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--checkpoint-dir", type=str, default=DEFAULT_CHECKPOINT_DIR, help="Checkpoint output directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume training from a `latest` checkpoint directory")
    parser.add_argument("--ablate-no-rep", action="store_true", help="Ablation: disable MetaAdapter/GNN/Transformer")
    parser.add_argument("--no-dashboard", action="store_true", help="Run headless training without Qt dashboard")
    args = parser.parse_args()

    trainer = Trainer(
        seed=args.seed,
        max_episodes=args.episodes,
        checkpoint_dir=args.checkpoint_dir,
        use_representation=not args.ablate_no_rep,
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
