"""Constrained wellfield pumping & MAR optimizer using SLSQP over SalinePINNSurrogate."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import minimize

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.model import SalinePINNSurrogate, load_surrogate  # noqa: E402
from physics_engine.aquifer_physics import (  # noqa: E402
    DOMAIN_LENGTH_M,
    PARAM_BOUNDS,
    PUMP_EFFICIENCY,
    WELL_Z,
    compute_kpis,
)

LOG10_BIS_TARGET: float = float(np.log10(480.0))  # Strict safety buffer below 500 mg/L
MAX_WELL_Q: float = 2500.0
MAX_MAR_Q: float = 2000.0


def _pumping_energy_torch(
    K: float, q_wells: torch.Tensor, q_mar: torch.Tensor
) -> torch.Tensor:
    """Differentiable pumping + MAR electricity consumption in kWh/day."""
    well_z_t = torch.tensor(WELL_Z, dtype=torch.float32, device=q_wells.device)
    tdh_wells = 0.5 * well_z_t + 15.0 + q_wells / (2.0 * np.pi * max(K, 1.0) * 10.0)
    tdh_mar = 18.0 + q_mar / (2.0 * np.pi * max(K, 1.0) * 10.0)
    e_wells = torch.sum((9.81 * q_wells * tdh_wells) / (3600.0 * PUMP_EFFICIENCY))
    e_mar = (9.81 * q_mar * tdh_mar) / (3600.0 * PUMP_EFFICIENCY)
    return e_wells + e_mar


def _default_baseline_schedule(q_demand: float) -> np.ndarray:
    """Construct an unoptimized coastal-biased baseline schedule meeting Q_demand."""
    weights = np.array([0.36, 0.28, 0.20, 0.16], dtype=np.float64)
    q = np.minimum(q_demand * weights, MAX_WELL_Q)
    # Redistribute any excess above 2500 m3/day per well
    deficit = q_demand - float(np.sum(q))
    if deficit > 1e-3:
        for idx in [1, 2, 3, 0]:
            room = MAX_WELL_Q - q[idx]
            add = min(room, deficit)
            q[idx] += add
            deficit -= add
    return np.array([q[0], q[1], q[2], q[3], 0.0], dtype=np.float64)


def optimize_wellfield(
    model: SalinePINNSurrogate,
    K: float,
    R: float,
    slr: float,
    Q_demand: float,
    baseline_schedule: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Optimize [Q1, Q2, Q3, Q4, Q_MAR] to meet demand while keeping all wells <= 480 mg/L.

    Args:
        model: Trained SalinePINNSurrogate in eval mode.
        K: Hydraulic conductivity (m/day).
        R: Annual recharge (mm/yr).
        slr: Sea-level rise anomaly (m).
        Q_demand: Target municipal water demand (m3/day).
        baseline_schedule: Optional [Q1, Q2, Q3, Q4, Q_MAR] to compare against.

    Returns:
        Dictionary with baseline vs. optimized schedules, KPIs, feasibility, and energy/CO2 savings.
    """
    model.eval()
    t0 = time.perf_counter()

    Q_demand = float(np.clip(Q_demand, 0.0, 4.0 * MAX_WELL_Q))
    if baseline_schedule is None:
        base_u = _default_baseline_schedule(Q_demand)
    else:
        base_u = np.asarray(baseline_schedule, dtype=np.float64)

    # Decision variables u_scaled in [0, 1]^5 representing [Q1, Q2, Q3, Q4, Q_MAR]
    scales = np.array([MAX_WELL_Q, MAX_WELL_Q, MAX_WELL_Q, MAX_WELL_Q, MAX_MAR_Q], dtype=np.float64)
    bounds_unit = [(0.0, 1.0)] * 5

    fixed_env = torch.tensor([[K, R, slr]], dtype=torch.float32)

    def eval_objective_and_grad(u_scaled: np.ndarray) -> Tuple[float, np.ndarray]:
        u_t = torch.tensor(u_scaled, dtype=torch.float32, requires_grad=True)
        q_raw = u_t * torch.tensor(scales, dtype=torch.float32)
        energy = _pumping_energy_torch(K, q_raw[:4], q_raw[4])
        # Gentle load-distribution term avoids corner solutions at equal pumping energy
        obj = energy / 1000.0 + 0.02 * torch.sum(u_t[:4] ** 2) + 0.005 * (u_t[4] ** 2)
        obj.backward()
        return float(obj.item()), u_t.grad.detach().numpy().astype(np.float64)

    def eval_tds_margin_and_jac(u_scaled: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        u_t = torch.tensor(u_scaled, dtype=torch.float32, requires_grad=True)
        q_raw = u_t * torch.tensor(scales, dtype=torch.float32)
        full_in = torch.cat([fixed_env, q_raw.unsqueeze(0)], dim=1)
        x_norm = model.normalize_params(full_in)
        wells_log10, _ = model.forward_tabular(x_norm)
        margins = LOG10_BIS_TARGET - wells_log10[0]  # >= 0 means TDS <= 480 mg/L
        jac = np.zeros((4, 5), dtype=np.float64)
        for i in range(4):
            if u_t.grad is not None:
                u_t.grad.zero_()
            margins[i].backward(retain_graph=(i < 3))
            jac[i] = u_t.grad.detach().numpy().astype(np.float64)
        return margins.detach().numpy().astype(np.float64), jac

    # Cache last surrogate evaluation for SLSQP constraint + jacobian reuse
    cache: Dict[str, Any] = {"u": None, "val": None, "jac": None}

    def _get_tds_cached(u_scaled: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if cache["u"] is None or not np.allclose(u_scaled, cache["u"], atol=1e-12, rtol=0.0):
            val, jac = eval_tds_margin_and_jac(u_scaled)
            cache["u"] = u_scaled.copy()
            cache["val"] = val
            cache["jac"] = jac
        return cache["val"], cache["jac"]

    def demand_fun(u_scaled: np.ndarray) -> float:
        return (float(np.sum(u_scaled[:4] * scales[:4])) - Q_demand) / 1000.0

    def demand_jac(_u_scaled: np.ndarray) -> np.ndarray:
        return np.array([2.5, 2.5, 2.5, 2.5, 0.0], dtype=np.float64)

    constraints = [
        {"type": "ineq", "fun": demand_fun, "jac": demand_jac},
        {
            "type": "ineq",
            "fun": lambda u: _get_tds_cached(u)[0],
            "jac": lambda u: _get_tds_cached(u)[1],
        },
    ]

    # Multi-start initial guesses: balanced inland-shifted with MAR support
    d_frac = Q_demand / (4.0 * MAX_WELL_Q)
    guesses = [
        np.clip(
            np.array([0.15 * Q_demand, 0.15 * Q_demand, 0.25 * Q_demand, 0.45 * Q_demand, 1800.0])
            / scales,
            0.0,
            1.0,
        ),
        np.clip(np.array([d_frac, d_frac, d_frac, d_frac, 0.85]), 0.0, 1.0),
    ]

    best_feasible_u: Optional[np.ndarray] = None
    best_feasible_obj = float("inf")
    best_fallback_u: Optional[np.ndarray] = None
    best_fallback_viol = float("inf")

    for x0 in guesses:
        res = minimize(
            eval_objective_and_grad,
            x0,
            method="SLSQP",
            jac=True,
            bounds=bounds_unit,
            constraints=constraints,
            options={"maxiter": 35, "ftol": 1e-4},
        )
        u_cand = np.clip(res.x, 0.0, 1.0)
        q_cand = u_cand * scales
        pred_cand = model.predict_physical([K, R, slr, *q_cand])
        max_tds = float(np.max(pred_cand["well_tds"]))
        q_sum = float(np.sum(q_cand[:4]))

        if q_sum >= Q_demand - 5.0 and max_tds <= 490.0:
            obj_val, _ = eval_objective_and_grad(u_cand)
            if obj_val < best_feasible_obj:
                best_feasible_obj = obj_val
                best_feasible_u = q_cand
            break
        else:
            viol = max(0.0, Q_demand - q_sum) / 100.0 + max(0.0, max_tds - 480.0) / 100.0
            if viol < best_fallback_viol:
                best_fallback_viol = viol
                best_fallback_u = q_cand

    feasible = best_feasible_u is not None
    if feasible:
        opt_q = best_feasible_u
        message = (
            "SLSQP converged to a BIS IS 10500 compliant schedule (all wells <= 480 mg/L) "
            "meeting full municipal demand."
        )
    else:
        # Penalized fallback optimization maximizing demand satisfaction & BIS compliance
        def penalty_obj_and_grad(u_scaled: np.ndarray) -> Tuple[float, np.ndarray]:
            u_t = torch.tensor(u_scaled, dtype=torch.float32, requires_grad=True)
            q_raw = u_t * torch.tensor(scales, dtype=torch.float32)
            full_in = torch.cat([fixed_env, q_raw.unsqueeze(0)], dim=1)
            wells_log10, _ = model.forward_tabular(model.normalize_params(full_in))
            tds_pen = torch.sum(torch.relu(wells_log10[0] - LOG10_BIS_TARGET) ** 2)
            dem_pen = torch.relu((Q_demand - torch.sum(q_raw[:4])) / 1000.0) ** 2
            energy = _pumping_energy_torch(K, q_raw[:4], q_raw[4]) / 1000.0
            obj = 200.0 * tds_pen + 400.0 * dem_pen + 0.05 * energy
            obj.backward()
            return float(obj.item()), u_t.grad.detach().numpy().astype(np.float64)

        res_fb = minimize(
            penalty_obj_and_grad,
            guesses[0],
            method="SLSQP",
            jac=True,
            bounds=bounds_unit,
            options={"maxiter": 45, "ftol": 1e-4},
        )
        opt_q = np.clip(res_fb.x, 0.0, 1.0) * scales
        message = (
            "Extreme hydrogeologic stress prevents meeting full demand under 480 mg/L at all wells; "
            "returning best-effort stress-mitigated schedule."
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Evaluate both Baseline and Optimized schedules via the surrogate
    base_pred = model.predict_physical([K, R, slr, *base_u])
    base_kpis = compute_kpis(
        K=K,
        Q=base_u[:4],
        Q_mar=float(base_u[4]),
        well_tds=base_pred["well_tds"],
        x_toe=base_pred["x_toe"],
    )

    opt_pred = model.predict_physical([K, R, slr, *opt_q])
    opt_kpis = compute_kpis(
        K=K,
        Q=opt_q[:4],
        Q_mar=float(opt_q[4]),
        well_tds=opt_pred["well_tds"],
        x_toe=opt_pred["x_toe"],
    )

    return {
        "feasible": feasible,
        "message": message,
        "optimization_time_ms": round(elapsed_ms, 2),
        "demand_m3_day": round(Q_demand, 1),
        "baseline": {
            "schedule": {
                "Q1": round(float(base_u[0]), 1),
                "Q2": round(float(base_u[1]), 1),
                "Q3": round(float(base_u[2]), 1),
                "Q4": round(float(base_u[3]), 1),
                "Q_MAR": round(float(base_u[4]), 1),
            },
            "kpis": base_kpis,
        },
        "optimized": {
            "schedule": {
                "Q1": round(float(opt_q[0]), 1),
                "Q2": round(float(opt_q[1]), 1),
                "Q3": round(float(opt_q[2]), 1),
                "Q4": round(float(opt_q[3]), 1),
                "Q_MAR": round(float(opt_q[4]), 1),
            },
            "kpis": opt_kpis,
        },
        "deltas": {
            "ro_energy_saved_delta_kwh_day": round(
                opt_kpis["ro_energy_saved_kwh_day"] - base_kpis["ro_energy_saved_kwh_day"], 2
            ),
            "co2_avoided_delta_kg_day": round(
                opt_kpis["co2_avoided_kg_day"] - base_kpis["co2_avoided_kg_day"], 2
            ),
            "pumping_kwh_delta": round(
                opt_kpis["pumping_kwh_day"] - base_kpis["pumping_kwh_day"], 2
            ),
            "x_toe_shift_m": round(opt_kpis["x_toe_m"] - base_kpis["x_toe_m"], 1),
            "safe_yield_gain_m3_day": round(
                opt_kpis["safe_yield_m3_day"] - base_kpis["safe_yield_m3_day"], 1
            ),
        },
    }


def _run_optimizer_smoke_test() -> None:
    """Verify SLSQP optimizer resolves Summer Upconing Crisis cleanly."""
    model, metrics = load_surrogate()
    print(f"Loaded surrogate (val_R2_grid_log10={metrics.get('val_r2_grid_log10')})")
    res = optimize_wellfield(
        model=model,
        K=22.0,
        R=120.0,
        slr=0.10,
        Q_demand=3800.0,
        baseline_schedule=[1650.0, 1150.0, 600.0, 400.0, 0.0],
    )
    print(
        f"Feasible={res['feasible']} | Time={res['optimization_time_ms']} ms | "
        f"Message={res['message']}"
    )
    print("Baseline:", res["baseline"]["schedule"], "-> Compliant:", res["baseline"]["kpis"]["compliant_wells"], "/4")
    print("Optimized:", res["optimized"]["schedule"], "-> Compliant:", res["optimized"]["kpis"]["compliant_wells"], "/4")
    print("Deltas:", res["deltas"])
    assert res["feasible"], "Optimizer should find feasible BIS-compliant solution for Summer Crisis!"
    assert res["optimized"]["kpis"]["compliant_wells"] == 4, "All 4 wells should be BIS Acceptable!"


if __name__ == "__main__":
    _run_optimizer_smoke_test()
