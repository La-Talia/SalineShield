"""Train the SalinePINNSurrogate PyTorch model with physics-informed regularization."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.model import LOG10_FRESH, LOG10_SEA, SalinePINNSurrogate  # noqa: E402
from physics_engine.aquifer_physics import DOMAIN_LENGTH_M  # noqa: E402


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute coefficient of determination R^2."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-12:
        return 1.0
    return 1.0 - ss_res / ss_tot


def compute_pinn_loss(
    pred_grid: torch.Tensor,
    pred_wells_log10: torch.Tensor,
    pred_toe_norm: torch.Tensor,
    target_grid: torch.Tensor,
    target_wells_log10: torch.Tensor,
    target_toe_norm: torch.Tensor,
    lambda_mono: float = 0.25,
    lambda_bc: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Physics-Informed Neural Network composite loss."""
    loss_grid = F.mse_loss(pred_grid, target_grid)
    loss_wells = F.mse_loss(pred_wells_log10, target_wells_log10)
    loss_toe = F.mse_loss(pred_toe_norm, target_toe_norm)
    loss_tabular = 1.5 * loss_wells + loss_toe

    # Enforce density stratification: d(log10_TDS)/dz >= 0
    d_grid_dz = pred_grid[:, 1:, :] - pred_grid[:, :-1, :]
    loss_monotonic = torch.mean(F.relu(-d_grid_dz) ** 2)

    # Enforce coastal seawater boundary at x = 0: C(x=0, z) = C_seawater
    sea_target = torch.full_like(pred_grid[:, :, 0], LOG10_SEA)
    loss_boundary = F.mse_loss(pred_grid[:, :, 0], sea_target)

    total_loss = (
        loss_grid
        + 2.0 * loss_tabular
        + lambda_mono * loss_monotonic
        + lambda_bc * loss_boundary
    )
    return total_loss, {
        "grid": float(loss_grid.item()),
        "tabular": float(loss_tabular.item()),
        "mono": float(loss_monotonic.item()),
        "bc": float(loss_boundary.item()),
    }


def train_surrogate(
    dataset_path: Path | None = None,
    artifact_path: Path | None = None,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 4.5e-3,
    seed: int = 42,
) -> Dict[str, float]:
    """Train SalinePINNSurrogate on the LHS dataset and save checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if dataset_path is None:
        dataset_path = Path(__file__).resolve().parent / "data" / "aquifer_dataset.npz"
    if artifact_path is None:
        artifact_path = Path(__file__).resolve().parent / "artifacts" / "surrogate.pt"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    data = np.load(dataset_path)
    X = data["X"]  # (2500, 8) normalized [0, 1]
    Y_grid = data["Y_grid"]  # (2500, 40, 100) log10(TDS)
    Y_wells = data["Y_wells"]  # (2500, 4) mg/L
    Y_toe = data["Y_toe"]  # (2500, 1) m
    bounds = data["bounds"]

    Y_wells_log10 = np.log10(np.maximum(Y_wells, 1.0)).astype(np.float32)
    Y_toe_norm = (Y_toe / DOMAIN_LENGTH_M).astype(np.float32)

    n_total = X.shape[0]
    perm = np.random.permutation(n_total)
    n_train = int(0.8 * n_total)
    train_idx, val_idx = perm[:n_train], perm[n_train:]

    train_ds = TensorDataset(
        torch.from_numpy(X[train_idx]),
        torch.from_numpy(Y_grid[train_idx]),
        torch.from_numpy(Y_wells_log10[train_idx]),
        torch.from_numpy(Y_toe_norm[train_idx]),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val = torch.from_numpy(X[val_idx])
    Y_grid_val = torch.from_numpy(Y_grid[val_idx])
    Y_wells_log10_val = torch.from_numpy(Y_wells_log10[val_idx])
    Y_toe_norm_val = torch.from_numpy(Y_toe_norm[val_idx])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SalinePINNSurrogate(in_dim=8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
    )

    t0 = time.perf_counter()
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_acc = 0.0
        n_batches = 0
        for bx, bg, bw, bt in train_loader:
            bx, bg, bw, bt = bx.to(device), bg.to(device), bw.to(device), bt.to(device)
            optimizer.zero_grad()
            pg, pw, pt = model(bx)
            loss, _ = compute_pinn_loss(pg, pw, pt, bg, bw, bt)
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss_acc += float(loss.item())
            n_batches += 1

        model.eval()
        with torch.no_grad():
            pg_val, pw_val, pt_val = model(X_val.to(device))
            val_loss, _ = compute_pinn_loss(
                pg_val,
                pw_val,
                pt_val,
                Y_grid_val.to(device),
                Y_wells_log10_val.to(device),
                Y_toe_norm_val.to(device),
            )
            v_loss = float(val_loss.item())
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            grid_r2 = r2_score(Y_grid[val_idx], pg_val.cpu().numpy())
            toe_r2 = r2_score(Y_toe[val_idx], pt_val.cpu().numpy() * DOMAIN_LENGTH_M)
            wells_r2_log = r2_score(Y_wells_log10[val_idx], pw_val.cpu().numpy())
            print(
                f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss_acc / n_batches:.5f} | "
                f"val_loss={v_loss:.5f} | val_R2(grid_log)={grid_r2:.4f} | "
                f"val_R2(wells_log)={wells_r2_log:.4f} | val_R2(toe)={toe_r2:.4f}",
                flush=True,
            )

    train_time = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to("cpu").eval()

    # Final validation metrics in both log10 and linear mg/L
    with torch.no_grad():
        pg_val, pw_val, pt_val = model(X_val)
        pg_np = np.clip(pg_val.numpy(), LOG10_FRESH, LOG10_SEA)
        pw_np = np.clip(pw_val.numpy(), LOG10_FRESH, LOG10_SEA)
        pt_np = np.clip(pt_val.numpy() * DOMAIN_LENGTH_M, 0.0, DOMAIN_LENGTH_M)

    val_grid_tds_true = np.power(10.0, Y_grid[val_idx])
    val_grid_tds_pred = np.power(10.0, pg_np)
    val_wells_tds_true = Y_wells[val_idx]
    val_wells_tds_pred = np.power(10.0, pw_np)
    val_toe_true = Y_toe[val_idx]

    grid_r2_log = r2_score(Y_grid[val_idx], pg_np)
    grid_r2_mg = r2_score(val_grid_tds_true, val_grid_tds_pred)
    grid_rmse_mg = float(np.sqrt(np.mean((val_grid_tds_true - val_grid_tds_pred) ** 2)))

    wells_r2_log = r2_score(Y_wells_log10[val_idx], pw_np)
    wells_r2_mg = r2_score(val_wells_tds_true, val_wells_tds_pred)
    wells_rmse_mg = float(np.sqrt(np.mean((val_wells_tds_true - val_wells_tds_pred) ** 2)))

    toe_r2 = r2_score(val_toe_true, pt_np)
    toe_rmse_m = float(np.sqrt(np.mean((val_toe_true - pt_np) ** 2)))

    # Benchmark single-sample inference latency
    sample_raw = data["X_raw"][val_idx[0]]
    # Warmup
    for _ in range(10):
        model.predict_physical(sample_raw)
    latencies = [model.predict_physical(sample_raw)["latency_ms"] for _ in range(50)]
    mean_latency_ms = float(np.mean(latencies))

    metrics = {
        "train_time_s": round(train_time, 2),
        "epochs": epochs,
        "best_val_loss": round(best_val_loss, 6),
        "val_r2_grid_log10": round(grid_r2_log, 4),
        "val_r2_grid_mg_l": round(grid_r2_mg, 4),
        "val_rmse_grid_mg_l": round(grid_rmse_mg, 1),
        "val_r2_wells_log10": round(wells_r2_log, 4),
        "val_r2_wells_mg_l": round(wells_r2_mg, 4),
        "val_rmse_wells_mg_l": round(wells_rmse_mg, 1),
        "val_r2_toe": round(toe_r2, 4),
        "val_rmse_toe_m": round(toe_rmse_m, 2),
        "inference_latency_ms": round(mean_latency_ms, 3),
    }

    torch.save(
        {
            "model_state_dict": best_state,
            "bounds": bounds,
            "metrics": metrics,
        },
        artifact_path,
    )
    print("\n=== Surrogate Training Complete ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"Saved weights -> {artifact_path}")
    return metrics


if __name__ == "__main__":
    train_surrogate()
