"""Measure parameter counts, forward latency, and CPU memory of FusionEncoder."""

from __future__ import annotations

import os
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ml.representation.fusion_encoder import FusionEncoder


def _benchmark_forward(encoder: FusionEncoder, x: torch.Tensor, mask: torch.Tensor, iters: int) -> float:
    with torch.no_grad():
        for _ in range(10):
            _ = encoder(x, mask)
        start = time.perf_counter()
        for _ in range(iters):
            _ = encoder(x, mask)
        elapsed = time.perf_counter() - start
    return (elapsed / iters) * 1000.0  # ms


def main() -> None:
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    encoder = FusionEncoder()
    encoder.eval()

    counts = encoder.parameter_counts()
    print("Parameter counts:")
    for k, v in counts.items():
        print(f"  {k}: {v:,}")

    x_single = torch.randn(6, 20)
    m_single = torch.ones(6, dtype=torch.bool)
    x_batch = torch.randn(256, 6, 20)
    m_batch = torch.ones(256, 6, dtype=torch.bool)

    single_ms = _benchmark_forward(encoder, x_single, m_single, iters=200)
    batch_ms = _benchmark_forward(encoder, x_batch, m_batch, iters=50)

    tracemalloc.start()
    with torch.no_grad():
        _ = encoder(x_batch, m_batch)
    current_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"Single-swarm (6, 20) forward latency: {single_ms:.3f} ms/call")
    print(f"Batched (256, 6, 20) forward latency: {batch_ms:.3f} ms/call")
    print(f"Batched (256, 6, 20) Python traced memory: current={current_b / 1024:.1f} KiB, peak={peak_b / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
