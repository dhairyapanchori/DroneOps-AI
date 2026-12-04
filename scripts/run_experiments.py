"""Resumable multi-architecture training & evaluation runner for Prompt 6."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.ablation import AblationTarget, run_ablation_benchmark
from evaluation.registry import HEURISTIC_ARCH_ID, LEARNED_ARCH_IDS, RANDOM_ARCH_ID
from training.trainer import Trainer


def run_training_stage(
    archs: tuple[str, ...],
    seeds: list[int],
    episodes: int,
    ckpt_root: str,
    report_dir: str,
    val_seeds: list[int],
    label: str,
) -> dict:
    os.makedirs(ckpt_root, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    training_rows: list[dict] = []
    targets_by_arch: dict[str, dict[int | str, str]] = {a: {} for a in archs}

    for arch_id in archs:
        for seed in seeds:
            cdir = os.path.join(ckpt_root, arch_id, f"seed_{seed}")
            latest_dir = os.path.join(cdir, "latest")
            t0 = time.perf_counter()
            tr = Trainer(
                seed=seed,
                max_episodes=episodes,
                checkpoint_dir=cdir,
                model_arch=arch_id,
            )
            if os.path.exists(os.path.join(latest_dir, "training_state.pt")):
                resumed_ep = tr.resume_from(latest_dir)
                print(f"[Experiment] Resumed {arch_id} seed={seed} from ep {resumed_ep}")
            if tr.start_ep < episodes:
                tr.train()
            wall_s = time.perf_counter() - t0
            targets_by_arch[arch_id][seed] = cdir

            last_rec = tr.training_records[-1] if tr.training_records else {}
            training_rows.append(
                {
                    "arch_id": arch_id,
                    "seed": seed,
                    "episodes": episodes,
                    "wall_time_s": round(wall_s, 2),
                    "total_steps": tr.total_steps,
                    "best_val_success": round(float(tr.best_val_score[0]), 4),
                    "best_val_coverage": round(float(tr.best_val_score[1]), 4),
                    "best_val_collisions": round(float(-tr.best_val_score[2]), 2),
                    "final_ep_reward": last_rec.get("reward", 0.0),
                    "final_critic_loss": last_rec.get("critic_loss", 0.0),
                    "final_actor_loss": last_rec.get("actor_loss", 0.0),
                    "final_alpha": last_rec.get("alpha", 0.2),
                    "checkpoint_dir": cdir,
                }
            )

    summary_csv = os.path.join(report_dir, "training_summary.csv")
    if training_rows:
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(training_rows[0].keys()))
            writer.writeheader()
            writer.writerows(training_rows)

    eval_targets = [
        AblationTarget(RANDOM_ARCH_ID),
        AblationTarget(HEURISTIC_ARCH_ID),
    ] + [AblationTarget(a, checkpoints_by_seed=targets_by_arch[a]) for a in archs]

    eval_res = run_ablation_benchmark(
        targets=eval_targets,
        seeds=val_seeds,
        curriculum_ep=225,
        output_dir=report_dir,
        label=label,
    )
    with open(os.path.join(report_dir, "training_runs.json"), "w", encoding="utf-8") as f:
        json.dump(training_rows, f, indent=2)

    return {"training_rows": training_rows, "eval_res": eval_res}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DroneOps-AI screening or full ablation experiments.")
    parser.add_argument("--stage", choices=["screening", "full"], default="screening")
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()

    if args.stage == "screening":
        eps = args.episodes or 50
        run_training_stage(
            archs=LEARNED_ARCH_IDS,
            seeds=[42],
            episodes=eps,
            ckpt_root="checkpoints/experiments/screening",
            report_dir="reports/experiments/screening",
            val_seeds=list(range(500, 510)),
            label="SCREENING — NOT FINAL EVIDENCE (50-Episode Training, 10 Validation Seeds)",
        )
    else:
        eps = args.episodes or 500
        run_training_stage(
            archs=LEARNED_ARCH_IDS,
            seeds=[42, 43, 44],
            episodes=eps,
            ckpt_root="checkpoints/experiments/full",
            report_dir="reports/experiments/full",
            val_seeds=list(range(2000, 2100)),
            label="Final Held-Out Evaluation (500-Episode Training, 3 Seeds, 100 Test Scenarios)",
        )


if __name__ == "__main__":
    main()
