"""PyTorch Physics-Informed Neural Surrogate (SalinePINNSurrogate) for coastal saltwater intrusion."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from physics_engine.aquifer_physics import (
    DOMAIN_LENGTH_M,
    PARAM_BOUNDS,
    TDS_FRESH,
    TDS_SEA,
)

LOG10_FRESH: float = float(np.log10(TDS_FRESH))
LOG10_SEA: float = float(np.log10(TDS_SEA))
LOG10_MID: float = 0.5 * (LOG10_FRESH + LOG10_SEA)


class SalinePINNSurrogate(nn.Module):
    """Hybrid MLP + 2D ConvTranspose2d PINN surrogate predicting 2D log10(TDS) and well/toe KPIs."""

    def __init__(self, in_dim: int = 8) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )

        # 2D Spatial Decoder: (B, 256) -> (B, 16, 10, 25) -> (B, 12, 20, 50) -> (B, 8, 40, 100) -> (B, 40, 100)
        self.spatial_proj = nn.Sequential(
            nn.Linear(256, 16 * 10 * 25),
            nn.SiLU(),
        )
        self.spatial_decoder = nn.Sequential(
            nn.ConvTranspose2d(16, 12, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(12, 8, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 1, kernel_size=3, padding=1),
        )
        # Center initial spatial output at mid-salinity log10(TDS)
        nn.init.constant_(self.spatial_decoder[-1].bias, LOG10_MID)

        # Tabular Engineering Head: predicts [log10(TDS_1..4), X_toe / 2000.0]
        self.tabular_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 5),
        )
        with torch.no_grad():
            self.tabular_head[-1].bias.copy_(
                torch.tensor([2.8, 2.8, 2.8, 2.8, 0.4], dtype=torch.float32)
            )

        # Register parameter bounds as buffers for self-contained normalization
        bounds_t = torch.tensor(PARAM_BOUNDS, dtype=torch.float32)
        self.register_buffer("param_lows", bounds_t[:, 0])
        self.register_buffer("param_highs", bounds_t[:, 1])

    def normalize_params(self, params_raw: torch.Tensor) -> torch.Tensor:
        """Normalize raw physical parameters [K, R, slr, Q1..Q4, Q_MAR] into [0, 1]^8."""
        span = torch.clamp(self.param_highs - self.param_lows, min=1e-6)
        return (params_raw - self.param_lows) / span

    def forward_tabular(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast tabular forward pass returning (wells_log10 [B, 4], toe_norm [B, 1])."""
        latent = self.encoder(x_norm)
        tab = self.tabular_head(latent)
        wells_log10 = tab[:, :4]
        toe_norm = tab[:, 4:5]
        return wells_log10, toe_norm

    def forward(
        self, x_norm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass returning (grid_log10 [B, 40, 100], wells_log10 [B, 4], toe_norm [B, 1])."""
        latent = self.encoder(x_norm)

        feat = self.spatial_proj(latent).view(-1, 16, 10, 25)
        grid_log10 = self.spatial_decoder(feat).squeeze(1)

        tab = self.tabular_head(latent)
        wells_log10 = tab[:, :4]
        toe_norm = tab[:, 4:5]
        return grid_log10, wells_log10, toe_norm

    @torch.no_grad()
    def predict_physical(self, params_raw: np.ndarray | list[float]) -> Dict[str, Any]:
        """Run single-scenario inference with latency timing and physical unit conversion."""
        self.eval()
        device = self.param_lows.device
        arr = np.asarray(params_raw, dtype=np.float32).reshape(1, -1)
        t_in = torch.from_numpy(arr).to(device)

        t0 = time.perf_counter()
        x_norm = self.normalize_params(t_in)
        grid_log10, wells_log10, toe_norm = self.forward(x_norm)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        grid_log10_np = np.clip(grid_log10[0].cpu().numpy(), LOG10_FRESH, LOG10_SEA)
        wells_log10_np = np.clip(wells_log10[0].cpu().numpy(), LOG10_FRESH, LOG10_SEA)
        x_toe_m = float(np.clip(toe_norm[0, 0].cpu().item() * DOMAIN_LENGTH_M, 0.0, DOMAIN_LENGTH_M))

        return {
            "tds_grid": np.power(10.0, grid_log10_np),
            "log10_tds_grid": grid_log10_np,
            "well_tds": np.power(10.0, wells_log10_np),
            "x_toe": x_toe_m,
            "latency_ms": round(latency_ms, 3),
        }


def load_surrogate(
    checkpoint_path: str | Path | None = None,
    device: str = "cpu",
) -> Tuple[SalinePINNSurrogate, Dict[str, Any]]:
    """Load trained SalinePINNSurrogate checkpoint and training metadata."""
    if checkpoint_path is None:
        checkpoint_path = Path(__file__).resolve().parent / "artifacts" / "surrogate.pt"
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = SalinePINNSurrogate(in_dim=8).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt.get("metrics", {})
