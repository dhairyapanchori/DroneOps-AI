"""CLI entry point for reproducible multi-architecture ablation benchmarking."""

from __future__ import annotations

import argparse
from datetime import datetime
import os

from evaluation.ablation import AblationTarget, default_ablation_targets, run_ablation_benchmark
from evaluation.registry import ALL_ARCH_IDS, get_policy_spec
import utils.config as cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run fair scenario-locked ablation evaluation across DroneOps-AI policies."
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="all",
        choices=["all", *ALL_ARCH_IDS],
        help="Evaluate 'all' registered policies or a single specific variant.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Optional checkpoint directory when evaluating a single learned --arch.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=30,
        help="Number of scenario seeds starting at --seed-start (default: 30).",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=2000,
        help="Starting held-out scenario seed (default: 2000).",
    )
    parser.add_argument(
        "--curriculum-ep",
        type=int,
        default=225,
        help="Curriculum episode difficulty (default: 225 = Phase 3).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=cfg.MAX_STEPS,
        help="Evaluation horizon steps per episode (default: 150).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (defaults to reports/ablations/run_<timestamp>).",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="Ablation Benchmark",
        help="Report title/label (e.g. 'Smoke Evaluation — Not Final Performance Evidence').",
    )
    args = parser.parse_args()

    out_dir = args.output_dir or os.path.join(
        "reports", "ablations", f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    seeds = [args.seed_start + i for i in range(args.episodes)]

    if args.arch == "all":
        targets = default_ablation_targets()
    else:
        spec = get_policy_spec(args.arch)
        ckpts = {42: args.checkpoint_dir} if (spec.kind == "sac" and args.checkpoint_dir) else None
        targets = [AblationTarget(args.arch, checkpoints_by_seed=ckpts)]

    res = run_ablation_benchmark(
        targets=targets,
        seeds=seeds,
        curriculum_ep=args.curriculum_ep,
        horizon=args.horizon,
        output_dir=out_dir,
        label=args.label,
    )
    print(f"[Ablation] Report written to {res['md_path']}")
    for pname, st in res["policy_statuses"].items():
        print(f"  - {pname}: {st['status']} ({st['reason']})")


if __name__ == "__main__":
    main()
