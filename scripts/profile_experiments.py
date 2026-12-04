"""Measure real CPU training speed, component timings, and storage for all 5 SAC variants."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from evaluation.registry import LEARNED_ARCH_IDS
from training import trainer as trainer_mod
from training.trainer import Trainer
from utils.checkpoints import save_checkpoints


def _get_hardware_info() -> dict:
    cpu_name = platform.processor() or "unknown"
    total_ram_gb = None
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name; [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB, 2)"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()
        if len(out) >= 2:
            cpu_name = out[0].strip()
            total_ram_gb = float(out[1].strip())
    except Exception:
        pass
    return {
        "os": platform.platform(),
        "cpu": cpu_name,
        "logical_cores": os.cpu_count(),
        "ram_gb": total_ram_gb,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }


def _profile_variant(arch_id: str, episodes: int = 10) -> dict:
    # Use a small warmup so _update() actually executes and is timed realistically.
    orig_warmup = trainer_mod.WARMUP_STEPS
    trainer_mod.WARMUP_STEPS = 300
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tr = Trainer(seed=42, max_episodes=episodes, checkpoint_dir=tmpdir, model_arch=arch_id)

            # Warmup + measure remaining episodes (tracemalloc on 1 update separately)
            t_start = time.perf_counter()
            update_times = []
            env_times = []
            infer_times = []
            total_steps = 0

            for ep in range(episodes):
                tr.env.curriculum_ep = ep
                s = tr.env.reset()
                done = False
                while not done:
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        if tr.total_steps < trainer_mod.WARMUP_STEPS:
                            a = np.random.uniform(-1, 1, (6, 2)).astype(np.float32)
                        else:
                            feat = tr._encode_obs(s)
                            a = tr.actor.sample(feat)[0].numpy()
                    t1 = time.perf_counter()
                    ns, r, done = tr.env.step(a)
                    t2 = time.perf_counter()
                    infer_times.append((t1 - t0) * 1000.0)
                    env_times.append((t2 - t1) * 1000.0)
                    tr.buf.add(s, a, r / trainer_mod.REWARD_SCALE, ns, tr.env.terminated.astype(np.float32))
                    tr.total_steps += 1
                    total_steps += 1
                    if tr.total_steps % trainer_mod.UPDATE_EVERY == 0:
                        for _ in range(trainer_mod.UPDATES_PER_STEP):
                            tu0 = time.perf_counter()
                            c, _, _, _ = tr._update()
                            tu1 = time.perf_counter()
                            if c is not None:
                                update_times.append((tu1 - tu0) * 1000.0)
                    s = ns

            wall_s = time.perf_counter() - t_start
            tracemalloc.start()
            _ = tr._update()
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            save_checkpoints(
                tmpdir,
                tr.actor,
                tr.critic,
                training_seed=42,
                training_episodes=episodes,
                encoder=tr.encoder,
                model_arch=arch_id,
            )
            ckpt_kb = sum(
                os.path.getsize(os.path.join(tmpdir, fn))
                for fn in os.listdir(tmpdir)
                if os.path.isfile(os.path.join(tmpdir, fn))
            ) / 1024.0

            params = sum(p.numel() for p in tr.actor.parameters()) + sum(p.numel() for p in tr.critic.parameters())
            enc_params = sum(p.numel() for p in tr.encoder.parameters()) if tr.encoder is not None else 0

            return {
                "arch_id": arch_id,
                "episodes": episodes,
                "total_steps": total_steps,
                "wall_s": round(wall_s, 3),
                "sec_per_ep": round(wall_s / episodes, 3),
                "env_steps_per_sec": round(total_steps / wall_s, 2),
                "mean_infer_ms": round(float(np.mean(infer_times)), 3),
                "mean_env_step_ms": round(float(np.mean(env_times)), 3),
                "mean_sac_update_ms": round(float(np.mean(update_times)) if update_times else 0.0, 3),
                "num_updates": len(update_times),
                "peak_traced_kib": round(peak_b / 1024.0, 1),
                "ckpt_kb": round(ckpt_kb, 1),
                "total_params": int(params + enc_params),
                "encoder_params": int(enc_params),
                "est_50ep_min": round((wall_s / episodes) * 50.0 / 60.0, 2),
                "est_500ep_min": round((wall_s / episodes) * 500.0 / 60.0, 1),
            }
    finally:
        trainer_mod.WARMUP_STEPS = orig_warmup


def main() -> None:
    hw = _get_hardware_info()
    print("Hardware:", hw, flush=True)
    results = []
    for arch_id in LEARNED_ARCH_IDS:
        res = _profile_variant(arch_id, episodes=5)
        results.append(res)
        print(res, flush=True)
    total_50ep_min = sum(r["est_50ep_min"] for r in results)
    total_full_hrs = sum(r["est_500ep_min"] * 3 for r in results) / 60.0
    print(f"\nEstimated Stage A (5 variants x 1 seed x 50 eps): {total_50ep_min:.1f} min")
    print(f"Estimated Stage B (5 variants x 3 seeds x 500 eps): {total_full_hrs:.1f} hours")


if __name__ == "__main__":
    main()
