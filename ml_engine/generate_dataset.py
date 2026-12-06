"""Generate 2,500 physically diverse aquifer scenarios using Latin Hypercube Sampling."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats.qmc import LatinHypercube, scale

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from physics_engine.aquifer_physics import PARAM_BOUNDS, PARAM_NAMES, simulate_batch  # noqa: E402


def generate_dataset(
    n_samples: int = 2500,
    seed: int = 42,
    output_path: Path | None = None,
) -> Path:
    """Sample parameter space with LHS, run vectorized physics simulator, and save .npz."""
    if output_path is None:
        output_path = Path(__file__).resolve().parent / "data" / "aquifer_dataset.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    sampler = LatinHypercube(d=len(PARAM_NAMES), seed=seed)
    X_unit = sampler.random(n=n_samples)  # [0, 1]^8

    lows = PARAM_BOUNDS[:, 0]
    highs = PARAM_BOUNDS[:, 1]
    X_raw = scale(X_unit, lows, highs)

    sim = simulate_batch(X_raw)
    Y_grid = sim["log10_tds_grid"].astype(np.float32)  # (N, 40, 100)
    Y_wells = sim["well_tds"].astype(np.float32)       # (N, 4) mg/L
    Y_toe = sim["x_toe"][:, None].astype(np.float32)   # (N, 1) m

    np.savez_compressed(
        output_path,
        X=X_unit.astype(np.float32),
        X_raw=X_raw.astype(np.float32),
        Y_grid=Y_grid,
        Y_wells=Y_wells,
        Y_toe=Y_toe,
        bounds=PARAM_BOUNDS.astype(np.float32),
    )
    elapsed = time.perf_counter() - t0
    size_mb = os.path.getsize(output_path) / (1024.0 * 1024.0)
    print(
        f"Generated {n_samples} LHS aquifer scenarios in {elapsed:.2f}s -> {output_path} ({size_mb:.2f} MB)"
    )
    print(
        f"Shapes: X={X_unit.shape}, Y_grid={Y_grid.shape}, Y_wells={Y_wells.shape}, Y_toe={Y_toe.shape}"
    )
    print(
        f"Stats: X_toe range=[{Y_toe.min():.1f}, {Y_toe.max():.1f}] m | "
        f"Well TDS range=[{Y_wells.min():.1f}, {Y_wells.max():.1f}] mg/L"
    )
    return output_path


if __name__ == "__main__":
    generate_dataset()
