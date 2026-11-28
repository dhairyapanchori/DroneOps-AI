"""Launch Mission Control Center on a trained checkpoint."""

import argparse
import os
import sys

sys.path.append(os.path.dirname(__file__))
from utils.checkpoints import DEFAULT_CHECKPOINT_DIR
from visualization.swarm_dashboard import SwarmDashboard


def main():
    parser = argparse.ArgumentParser(description="Run DroneOps AI Mission Control Center.")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Directory containing validated trained checkpoints",
    )
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes to display")
    parser.add_argument("--pause", type=float, default=0.04, help="Seconds per frame")
    args = parser.parse_args()

    SwarmDashboard(checkpoint_dir=args.checkpoint_dir).run(
        num_episodes=args.episodes,
        pause=args.pause,
    )


if __name__ == "__main__":
    main()
