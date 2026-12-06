"""FastAPI backend for SalineShield: Surrogate Inference, SLSQP Optimization, and Bayesian EC Assimilation."""

from __future__ import annotations

import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.optimize import minimize_scalar

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.model import SalinePINNSurrogate, load_surrogate  # noqa: E402
from ml_engine.optimizer import optimize_wellfield  # noqa: E402
from physics_engine.aquifer_physics import (  # noqa: E402
    BIS_ACCEPTABLE_TDS,
    BIS_PERMISSIBLE_TDS,
    DELTA,
    DOMAIN_DEPTH_M,
    DOMAIN_LENGTH_M,
    MAR_X,
    MAR_Z,
    NX,
    NZ,
    PRESETS,
    TDS_FRESH,
    TDS_SEA,
    WELL_X,
    WELL_Z,
    X_COORDS,
    Z_COORDS,
    _compute_regional_profile,
    compute_kpis,
    simulate_aquifer,
)

DB_PATH = Path(__file__).resolve().parent / "salineshield.db"

_SURROGATE_MODEL: Optional[SalinePINNSurrogate] = None
_SURROGATE_METRICS: Dict[str, Any] = {}


def _get_db_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create SQLite schema for field EC assimilation logs if not present."""
    with _get_db_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS field_ec_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                piezometer_id TEXT NOT NULL,
                x_m REAL NOT NULL,
                z_m REAL NOT NULL,
                ec_us_cm REAL NOT NULL,
                tds_observed_mg_l REAL NOT NULL,
                k_prior REAL NOT NULL,
                k_calibrated REAL NOT NULL,
                tds_pred_before_mg_l REAL NOT NULL,
                tds_pred_after_mg_l REAL NOT NULL,
                notes TEXT
            )
            """
        )
        row_count = conn.execute("SELECT COUNT(*) FROM field_ec_logs").fetchone()[0]
        if row_count == 0:
            seed_logs = [
                (
                    "2026-12-05T08:15:00+00:00",
                    "PZ-COAST-01",
                    380.0,
                    30.0,
                    24000.0,
                    15600.0,
                    20.0,
                    26.4,
                    245.0,
                    15280.0,
                    "Baseline coastal sentry check (high tide)",
                ),
                (
                    "2026-12-05T14:40:00+00:00",
                    "PZ-MID-01",
                    550.0,
                    38.0,
                    18000.0,
                    11700.0,
                    20.0,
                    29.25,
                    180.0,
                    11510.8,
                    "Mid-corridor Hanna HI98192 EC probe",
                ),
                (
                    "2026-12-06T09:20:00+00:00",
                    "PZ-INLAND-02",
                    800.0,
                    45.0,
                    4200.0,
                    2730.0,
                    24.0,
                    31.8,
                    198.0,
                    2690.4,
                    "Inland toe-monitoring piezometer",
                ),
            ]
            conn.executemany(
                """
                INSERT INTO field_ec_logs (
                    created_at, piezometer_id, x_m, z_m, ec_us_cm, tds_observed_mg_l,
                    k_prior, k_calibrated, tds_pred_before_mg_l, tds_pred_after_mg_l, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                seed_logs,
            )
        conn.commit()


def _get_surrogate() -> SalinePINNSurrogate:
    global _SURROGATE_MODEL, _SURROGATE_METRICS
    if _SURROGATE_MODEL is None:
        _SURROGATE_MODEL, _SURROGATE_METRICS = load_surrogate()
        # Warm up CPU PyTorch kernels so first API prediction reflects steady-state latency
        for _ in range(3):
            _SURROGATE_MODEL.predict_physical([24.0, 250.0, 0.1, 500.0, 500.0, 500.0, 500.0, 400.0])
    return _SURROGATE_MODEL


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    _get_surrogate()
    yield


app = FastAPI(
    title="SalineShield API",
    description="Physics-Informed ML & Wellfield Remediation API for Coastal Saltwater Intrusion",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class AquiferParamsRequest(BaseModel):
    K: float = Field(24.0, ge=5.0, le=50.0, description="Hydraulic conductivity (m/day)")
    R: float = Field(250.0, ge=50.0, le=450.0, description="Annual recharge (mm/yr)")
    slr: float = Field(0.0, ge=0.0, le=0.8, description="Sea-level rise anomaly (m)")
    Q1: float = Field(350.0, ge=0.0, le=2500.0, description="Well 1 extraction (m3/day)")
    Q2: float = Field(650.0, ge=0.0, le=2500.0, description="Well 2 extraction (m3/day)")
    Q3: float = Field(950.0, ge=0.0, le=2500.0, description="Well 3 extraction (m3/day)")
    Q4: float = Field(1250.0, ge=0.0, le=2500.0, description="Well 4 extraction (m3/day)")
    Q_MAR: float = Field(750.0, ge=0.0, le=2000.0, description="MAR barrier injection (m3/day)")


class OptimizeRequest(BaseModel):
    K: float = Field(22.0, ge=5.0, le=50.0)
    R: float = Field(120.0, ge=50.0, le=450.0)
    slr: float = Field(0.10, ge=0.0, le=0.8)
    Q_demand: float = Field(3800.0, ge=0.0, le=10000.0)
    baseline_schedule: Optional[List[float]] = Field(
        default=None,
        description="Optional [Q1, Q2, Q3, Q4, Q_MAR] baseline to compare against",
    )


class AssimilateECRequest(BaseModel):
    piezometer_id: str = Field(default="PZ-COAST-01", max_length=64)
    x_m: float = Field(..., ge=0.0, le=DOMAIN_LENGTH_M, description="Distance inland (m)")
    z_m: float = Field(..., ge=0.0, le=DOMAIN_DEPTH_M, description="Depth below sea level (m)")
    ec_us_cm: float = Field(..., ge=100.0, le=65000.0, description="Handheld EC reading (uS/cm)")
    K_prior: float = Field(22.0, ge=5.0, le=50.0)
    R: float = Field(180.0, ge=50.0, le=450.0)
    slr: float = Field(0.10, ge=0.0, le=0.8)
    Q1: float = Field(800.0, ge=0.0, le=2500.0)
    Q2: float = Field(800.0, ge=0.0, le=2500.0)
    Q3: float = Field(800.0, ge=0.0, le=2500.0)
    Q4: float = Field(800.0, ge=0.0, le=2500.0)
    Q_MAR: float = Field(200.0, ge=0.0, le=2000.0)
    notes: str = Field(default="", max_length=256)


# ---------------------------------------------------------------------------
# Geospatial & Physics Helpers
# ---------------------------------------------------------------------------


def _extract_contour_polyline(tds_grid: np.ndarray, threshold: float) -> Dict[str, List[float]]:
    """Extract monotonic depth contour z(x) where TDS(x, z) crosses `threshold` mg/L."""
    xs: List[float] = []
    zs: List[float] = []
    for ix in range(NX):
        col = tds_grid[:, ix]
        col_min = float(np.min(col))
        col_max = float(np.max(col))
        if col_min <= threshold <= col_max:
            # Find first crossing from shallow to deep
            above = np.where(col >= threshold)[0]
            if len(above) == 0:
                continue
            iz = int(above[0])
            if iz == 0:
                z_cross = float(Z_COORDS[0])
            else:
                c0, c1 = float(col[iz - 1]), float(col[iz])
                z0, z1 = float(Z_COORDS[iz - 1]), float(Z_COORDS[iz])
                frac = (threshold - c0) / max(c1 - c0, 1e-6)
                z_cross = z0 + frac * (z1 - z0)
            xs.append(round(float(X_COORDS[ix]), 1))
            zs.append(round(z_cross, 2))
    return {"x": xs, "z": zs}


def _bilinear_sample_log10(log10_grid: np.ndarray, x_m: float, z_m: float) -> float:
    """Bilinearly interpolate log10(TDS) from (NZ, NX) grid at (x_m, z_m)."""
    fx = float(np.clip(x_m, 0.0, DOMAIN_LENGTH_M)) / DOMAIN_LENGTH_M * (NX - 1)
    fz = float(np.clip(z_m, 0.0, DOMAIN_DEPTH_M)) / DOMAIN_DEPTH_M * (NZ - 1)
    ix0 = min(int(np.floor(fx)), NX - 2)
    iz0 = min(int(np.floor(fz)), NZ - 2)
    tx = fx - ix0
    tz = fz - iz0
    v00 = float(log10_grid[iz0, ix0])
    v10 = float(log10_grid[iz0, ix0 + 1])
    v01 = float(log10_grid[iz0 + 1, ix0])
    v11 = float(log10_grid[iz0 + 1, ix0 + 1])
    return (
        (1 - tz) * ((1 - tx) * v00 + tx * v10)
        + tz * ((1 - tx) * v01 + tx * v11)
    )


def _compute_upconing_diagnostics(params_vec: List[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute analytical Bear & Dagan cone_rise, clearance, and instability flags."""
    arr = np.asarray([params_vec], dtype=np.float64)
    _, _, z_s_reg_wells, _ = _compute_regional_profile(arr, WELL_X)
    z_s_clipped = np.minimum(z_s_reg_wells, DOMAIN_DEPTH_M)
    clearance = np.maximum(z_s_clipped - WELL_Z[None, :], 1.0)
    wedge_weight = 1.0 / (1.0 + np.exp((z_s_reg_wells - DOMAIN_DEPTH_M - 3.0) / 3.5))
    Q = arr[:, 3:7]
    K = arr[:, 0:1]
    cone_rise = (Q / (2.0 * np.pi * DELTA * K * clearance)) * wedge_weight
    upconing_critical = (wedge_weight > 0.25) & (cone_rise > 0.4 * clearance)
    return cone_rise[0], clearance[0], upconing_critical[0]


def _build_prediction_payload(req: AquiferParamsRequest) -> Dict[str, Any]:
    """Run surrogate inference and assemble full visualization & KPI response."""
    model = _get_surrogate()
    params_list = [req.K, req.R, req.slr, req.Q1, req.Q2, req.Q3, req.Q4, req.Q_MAR]
    pred = model.predict_physical(params_list)
    tds_grid = pred["tds_grid"]

    cone_rise, clearance, upconing_critical = _compute_upconing_diagnostics(params_list)
    kpis = compute_kpis(
        K=req.K,
        Q=np.array([req.Q1, req.Q2, req.Q3, req.Q4], dtype=np.float64),
        Q_mar=req.Q_MAR,
        well_tds=pred["well_tds"],
        x_toe=pred["x_toe"],
        cone_rise=cone_rise,
        clearance=clearance,
        upconing_critical=upconing_critical,
    )

    return {
        "params": req.model_dump(),
        "latency_ms": pred["latency_ms"],
        "x_coords": [round(float(v), 1) for v in X_COORDS],
        "z_coords": [round(float(v), 2) for v in Z_COORDS],
        "tds_grid": np.round(tds_grid, 1).tolist(),
        "contours": {
            "bis_acceptable_500": _extract_contour_polyline(tds_grid, BIS_ACCEPTABLE_TDS),
            "bis_permissible_2000": _extract_contour_polyline(tds_grid, BIS_PERMISSIBLE_TDS),
        },
        "mar_well": {"x_m": MAR_X, "z_m": MAR_Z, "q_m3_day": req.Q_MAR},
        "kpis": kpis,
    }


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    _get_surrogate()
    return {
        "status": "ok",
        "model": "SalinePINNSurrogate",
        "metrics": _SURROGATE_METRICS,
    }


@app.get("/api/presets")
def get_presets() -> Dict[str, Any]:
    return {"presets": PRESETS}


@app.post("/api/predict")
def predict_aquifer(req: AquiferParamsRequest) -> Dict[str, Any]:
    return _build_prediction_payload(req)


@app.post("/api/optimize")
def optimize_aquifer(req: OptimizeRequest) -> Dict[str, Any]:
    model = _get_surrogate()
    if req.baseline_schedule is not None and len(req.baseline_schedule) != 5:
        raise HTTPException(
            status_code=400,
            detail="baseline_schedule must have exactly 5 elements [Q1, Q2, Q3, Q4, Q_MAR].",
        )
    opt_result = optimize_wellfield(
        model=model,
        K=req.K,
        R=req.R,
        slr=req.slr,
        Q_demand=req.Q_demand,
        baseline_schedule=req.baseline_schedule,
    )
    opt_sched = opt_result["optimized"]["schedule"]
    opt_prediction = _build_prediction_payload(
        AquiferParamsRequest(
            K=req.K,
            R=req.R,
            slr=req.slr,
            Q1=opt_sched["Q1"],
            Q2=opt_sched["Q2"],
            Q3=opt_sched["Q3"],
            Q4=opt_sched["Q4"],
            Q_MAR=opt_sched["Q_MAR"],
        )
    )
    opt_result["optimized_prediction"] = opt_prediction
    return opt_result


@app.post("/api/assimilate-ec")
def assimilate_ec(req: AssimilateECRequest) -> Dict[str, Any]:
    """Recalibrate local hydraulic conductivity K from a handheld field EC probe reading."""
    model = _get_surrogate()
    tds_observed_raw = 0.65 * req.ec_us_cm
    tds_target = float(np.clip(tds_observed_raw, TDS_FRESH, TDS_SEA))
    log10_target = float(np.log10(tds_target))

    # Prediction before calibration
    pred_before = model.predict_physical(
        [req.K_prior, req.R, req.slr, req.Q1, req.Q2, req.Q3, req.Q4, req.Q_MAR]
    )
    log10_before = _bilinear_sample_log10(pred_before["log10_tds_grid"], req.x_m, req.z_m)
    tds_before = float(10.0 ** log10_before)

    # Bayesian MAP objective over K in [5, 50] m/day
    def map_objective(k_cand: float) -> float:
        p = model.predict_physical(
            [float(k_cand), req.R, req.slr, req.Q1, req.Q2, req.Q3, req.Q4, req.Q_MAR]
        )
        log10_hat = _bilinear_sample_log10(p["log10_tds_grid"], req.x_m, req.z_m)
        data_misfit = (log10_hat - log10_target) ** 2
        prior_penalty = 0.015 * ((float(k_cand) - req.K_prior) / 15.0) ** 2
        return float(data_misfit + prior_penalty)

    # Coarse global grid scan avoids flat freshwater/seawater plateaus, followed by bounded Brent refinement
    k_grid = np.linspace(5.0, 50.0, 25)
    grid_losses = [map_objective(float(k_val)) for k_val in k_grid]
    best_idx = int(np.argmin(grid_losses))
    k_lo = float(max(5.0, k_grid[best_idx] - 2.5))
    k_hi = float(min(50.0, k_grid[best_idx] + 2.5))

    opt = minimize_scalar(map_objective, bounds=(k_lo, k_hi), method="bounded", options={"xatol": 0.05})
    k_calibrated = round(float(np.clip(opt.x, 5.0, 50.0)), 2)

    # Prediction after calibration
    updated_req = AquiferParamsRequest(
        K=k_calibrated,
        R=req.R,
        slr=req.slr,
        Q1=req.Q1,
        Q2=req.Q2,
        Q3=req.Q3,
        Q4=req.Q4,
        Q_MAR=req.Q_MAR,
    )
    updated_payload = _build_prediction_payload(updated_req)
    pred_after = model.predict_physical(
        [k_calibrated, req.R, req.slr, req.Q1, req.Q2, req.Q3, req.Q4, req.Q_MAR]
    )
    tds_after = float(10.0 ** _bilinear_sample_log10(pred_after["log10_tds_grid"], req.x_m, req.z_m))

    created_at = datetime.now(timezone.utc).isoformat()
    with _get_db_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO field_ec_logs (
                created_at, piezometer_id, x_m, z_m, ec_us_cm, tds_observed_mg_l,
                k_prior, k_calibrated, tds_pred_before_mg_l, tds_pred_after_mg_l, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                req.piezometer_id,
                req.x_m,
                req.z_m,
                req.ec_us_cm,
                round(tds_observed_raw, 1),
                req.K_prior,
                k_calibrated,
                round(tds_before, 1),
                round(tds_after, 1),
                req.notes,
            ),
        )
        conn.commit()
        log_id = cur.lastrowid

    return {
        "log_id": log_id,
        "created_at": created_at,
        "piezometer_id": req.piezometer_id,
        "x_m": req.x_m,
        "z_m": req.z_m,
        "ec_us_cm": req.ec_us_cm,
        "tds_observed_mg_l": round(tds_observed_raw, 1),
        "k_prior": req.K_prior,
        "k_calibrated": k_calibrated,
        "k_delta": round(k_calibrated - req.K_prior, 2),
        "tds_pred_before_mg_l": round(tds_before, 1),
        "tds_pred_after_mg_l": round(tds_after, 1),
        "updated_prediction": updated_payload,
    }


@app.get("/api/logs")
def get_logs(limit: int = 50) -> Dict[str, Any]:
    """Return recent field technician EC assimilation logs from SQLite."""
    init_db()
    with _get_db_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, piezometer_id, x_m, z_m, ec_us_cm, tds_observed_mg_l,
                   k_prior, k_calibrated, tds_pred_before_mg_l, tds_pred_after_mg_l, notes
            FROM field_ec_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, min(limit, 200)),),
        ).fetchall()
    return {"logs": [dict(r) for r in rows]}


@app.post("/api/verify-physics")
def verify_against_physics(req: AquiferParamsRequest) -> Dict[str, Any]:
    """Compare PINN surrogate predictions directly against the exact vectorized physics solver."""
    model = _get_surrogate()
    params_list = [req.K, req.R, req.slr, req.Q1, req.Q2, req.Q3, req.Q4, req.Q_MAR]

    pinn = model.predict_physical(params_list)
    t0 = time.perf_counter()
    exact = simulate_aquifer(**req.model_dump())
    physics_ms = (time.perf_counter() - t0) * 1000.0

    pinn_wells = np.asarray(pinn["well_tds"], dtype=np.float64)
    exact_wells = np.asarray(exact["well_tds"], dtype=np.float64)
    well_mae = float(np.mean(np.abs(pinn_wells - exact_wells)))
    grid_log_rmse = float(
        np.sqrt(np.mean((pinn["log10_tds_grid"] - exact["log10_tds_grid"]) ** 2))
    )
    toe_abs_err = abs(float(pinn["x_toe"]) - float(exact["x_toe"]))

    pinn_status = [
        "Acceptable" if v <= BIS_ACCEPTABLE_TDS else ("Permissible" if v <= BIS_PERMISSIBLE_TDS else "Breach")
        for v in pinn_wells
    ]
    exact_status = [
        "Acceptable" if v <= BIS_ACCEPTABLE_TDS else ("Permissible" if v <= BIS_PERMISSIBLE_TDS else "Breach")
        for v in exact_wells
    ]
    bis_agreement = sum(1 for a, b in zip(pinn_status, exact_status) if a == b)

    return {
        "pinn_latency_ms": pinn["latency_ms"],
        "physics_latency_ms": round(physics_ms, 3),
        "pinn_x_toe_m": round(float(pinn["x_toe"]), 1),
        "physics_x_toe_m": round(float(exact["x_toe"]), 1),
        "toe_abs_err_m": round(toe_abs_err, 1),
        "well_tds_mae_mg_l": round(well_mae, 1),
        "grid_log10_rmse": round(grid_log_rmse, 4),
        "bis_agreement": f"{bis_agreement}/4",
        "wells": [
            {
                "well_id": f"W{i + 1}",
                "pinn_tds_mg_l": round(float(pinn_wells[i]), 1),
                "physics_tds_mg_l": round(float(exact_wells[i]), 1),
                "pinn_status": pinn_status[i],
                "physics_status": exact_status[i],
            }
            for i in range(4)
        ],
    }


# Optional standalone production static serving when frontend/dist exists
_DIST_DIR = ROOT_DIR / "frontend" / "dist"
if (_DIST_DIR / "index.html").exists():
    if (_DIST_DIR / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(_DIST_DIR / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = _DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_DIST_DIR / "index.html"))

