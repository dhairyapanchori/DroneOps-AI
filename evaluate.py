"""CLI entry point for fair multi-policy benchmarking (Random vs Heuristic vs SAC)."""

import argparse
from evaluation.benchmark import run_benchmark
from evaluation.policies import HeuristicPolicy, RandomPolicy, SACPolicy
from utils.checkpoints import DEFAULT_CHECKPOINT_DIR


def main():
    parser = argparse.ArgumentParser(description="Benchmark Random, Heuristic, and SAC policies.")
    parser.add_argument("--episodes", type=int, default=30, help="Episodes per policy (default: 30)")
    parser.add_argument("--seed-start", type=int, default=1000, help="Starting scenario seed (default: 1000)")
    parser.add_argument("--checkpoint-dir", type=str, default=DEFAULT_CHECKPOINT_DIR, help="SAC checkpoint directory")
    parser.add_argument("--output-dir", type=str, default="reports/benchmarks", help="Output report directory")
    parser.add_argument("--allow-legacy-physics", action="store_true", help="Allow evaluating pre-collision v2 checkpoints (transfer mode)")
    args = parser.parse_args()

    policies = [
        RandomPolicy(seed=args.seed_start),
        HeuristicPolicy(),
    ]

    sac_status = "Evaluated (trained on current collision physics)"
    try:
        sac = SACPolicy(
            checkpoint_dir=args.checkpoint_dir,
            allow_legacy_physics=args.allow_legacy_physics,
        )
        if sac.is_legacy_physics:
            sac_status = "Transfer evaluation (checkpoint trained on pre-collision physics)"
        policies.append(sac)
    except (FileNotFoundError, ValueError) as exc:
        sac_status = f"Skipped — {exc}"
        print(f"[Benchmark] SAC policy unavailable: {exc}")
        print("[Benchmark] Continuing with Random and Heuristic baselines. Run `python main.py` to train SAC.")

    res = run_benchmark(
        policies=policies,
        episodes=args.episodes,
        seed_start=args.seed_start,
        output_dir=args.output_dir,
        sac_status=sac_status,
    )
    print(f"[Benchmark] Saved report to {res['md_path']}")
    print(f"[Benchmark] Saved CSV to {res['csv_path']} and JSON to {res['json_path']}")


if __name__ == "__main__":
    main()
