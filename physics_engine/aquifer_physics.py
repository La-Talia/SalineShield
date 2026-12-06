"""Physics simulator for 2D coastal/alluvial saltwater intrusion and wellfield remediation.

Implements:
1. Ghyben-Herzberg & Strack (1976) coastal wedge toe penetration X_toe and interface z_s(x).
2. Bear & Dagan (1964) localized saltwater upconing beneath 4 municipal extraction wells.
3. Managed Aquifer Recharge (MAR) hydraulic barrier mounding at x = 300 m.
4. Hydrodynamic advection-dispersion mixing zone (erfc) for 2D TDS(x, z) field.
5. BIS IS 10500:2012 regulatory compliance & Energy-Water-Carbon Nexus KPIs.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import erfc

# Domain & Grid Constants
DOMAIN_LENGTH_M: float = 2000.0
DOMAIN_DEPTH_M: float = 50.0
NX: int = 100
NZ: int = 40

X_COORDS: np.ndarray = np.linspace(0.0, DOMAIN_LENGTH_M, NX, dtype=np.float64)
Z_COORDS: np.ndarray = np.linspace(0.0, DOMAIN_DEPTH_M, NZ, dtype=np.float64)

# Wellfield Geometry (4 municipal extraction wells + 1 MAR barrier well)
WELL_X: np.ndarray = np.array([450.0, 750.0, 1100.0, 1450.0], dtype=np.float64)
WELL_Z: np.ndarray = np.array([18.0, 22.0, 25.0, 28.0], dtype=np.float64)
MAR_X: float = 300.0
MAR_Z: float = 25.0

# Fluid & Transport Physical Constants
RHO_F: float = 1000.0
RHO_S: float = 1025.0
DELTA: float = (RHO_S - RHO_F) / RHO_F  # 0.025
TDS_FRESH: float = 180.0   # mg/L
TDS_SEA: float = 35000.0   # mg/L
ALPHA_L: float = 15.0      # m, longitudinal dispersivity
ALPHA_T: float = 1.5       # m, transverse dispersivity

# Regional Hydrogeologic Catchment & Dispersion Scale Parameters
L_UPLAND: float = 2800.0       # m, upland contributing catchment width
W_CORRIDOR: float = 4000.0     # m, coastal wellfield corridor width
SIGMA_CONE_X: float = 95.0     # m, lateral Gaussian width of Bear-Dagan upconing cone
MAR_DECAY_L: float = 420.0     # m, inland decay length of MAR hydraulic barrier mound
MAR_H_EFF: float = 16.0        # m, effective saturated thickness at MAR barrier

# BIS IS 10500:2012 & Energy-Water-Carbon Nexus Constants
BIS_ACCEPTABLE_TDS: float = 500.0
BIS_PERMISSIBLE_TDS: float = 2000.0
RO_ENERGY_KWH_PER_M3: float = 2.5
GRID_CO2_KG_PER_KWH: float = 0.82
PUMP_EFFICIENCY: float = 0.72

# Parameter Bounds: [K, R, slr, Q1, Q2, Q3, Q4, Q_MAR]
PARAM_NAMES: List[str] = ["K", "R", "slr", "Q1", "Q2", "Q3", "Q4", "Q_MAR"]
PARAM_BOUNDS: np.ndarray = np.array(
    [
        [5.0, 50.0],      # K (m/day)
        [50.0, 450.0],    # R (mm/yr)
        [0.0, 0.8],       # slr (m)
        [0.0, 2500.0],    # Q1 (m3/day)
        [0.0, 2500.0],    # Q2 (m3/day)
        [0.0, 2500.0],    # Q3 (m3/day)
        [0.0, 2500.0],    # Q4 (m3/day)
        [0.0, 2000.0],    # Q_MAR (m3/day)
    ],
    dtype=np.float64,
)

# Engineering Scenario Presets
PRESETS: List[Dict[str, Any]] = [
    {
        "id": "monsoon_safe",
        "name": "Monsoon Equilibrium (Safe Yield)",
        "short_label": "Monsoon Safe",
        "description": (
            "High monsoon recharge with balanced inland-weighted pumping and moderate MAR barrier "
            "keeps the saltwater wedge seaward and all 4 wells BIS IS 10500 compliant (< 500 mg/L)."
        ),
        "params": {
            "K": 24.0,
            "R": 390.0,
            "slr": 0.0,
            "Q1": 350.0,
            "Q2": 650.0,
            "Q3": 950.0,
            "Q4": 1250.0,
            "Q_MAR": 750.0,
        },
    },
    {
        "id": "summer_upconing",
        "name": "Summer Over-Pumping & Well-1 Upconing Breach",
        "short_label": "Summer Upconing Crisis",
        "description": (
            "Dry-season recharge drop combined with heavy coastal pumping at Well 1 (x = 450 m) "
            "and zero MAR triggers Bear & Dagan critical upconing instability and BIS breaches."
        ),
        "params": {
            "K": 22.0,
            "R": 120.0,
            "slr": 0.10,
            "Q1": 1850.0,
            "Q2": 1350.0,
            "Q3": 700.0,
            "Q4": 400.0,
            "Q_MAR": 0.0,
        },
    },
    {
        "id": "slr_2050_crisis",
        "name": "2050 Sea-Level Rise + High Demand Crisis",
        "short_label": "2050 SLR Stress",
        "description": (
            "Projected +0.55 m sea-level rise anomaly, permeable coastal alluvium (K = 30 m/day), "
            "and high municipal demand push the saline wedge past Well 3 without adequate MAR."
        ),
        "params": {
            "K": 30.0,
            "R": 175.0,
            "slr": 0.55,
            "Q1": 1500.0,
            "Q2": 1500.0,
            "Q3": 1300.0,
            "Q4": 1100.0,
            "Q_MAR": 200.0,
        },
    },
]


def _compute_regional_profile(
    params: np.ndarray, x_eval: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Strack potential, freshwater head, regional interface z_s, and MAR mound.

    Args:
        params: Array of shape (N, 8) with columns [K, R, slr, Q1, Q2, Q3, Q4, Q_MAR].
        x_eval: 1D array of x coordinates (M,) in meters.

    Returns:
        h_eff: Effective head above elevated sea level (N, M).
        z_s_raw: Unbounded Ghyben-Herzberg interface depth (N, M).
        z_s_reg: Effective regional interface depth including MAR mound, clipped >= 0 (N, M).
        dz_mar: MAR interface depression mound (N, M).
    """
    K = params[:, 0:1]      # (N, 1)
    R_mm = params[:, 1:2]   # (N, 1)
    slr = params[:, 2:3]    # (N, 1)
    Q = params[:, 3:7]      # (N, 4)
    Q_mar = params[:, 7:8]  # (N, 1)

    r = R_mm / (1000.0 * 365.25)  # m/day
    x = x_eval[None, :]           # (1, M)

    # Strack (1976) 1D regional discharge potential integral from coastline x=0
    phi_nat = r * ((L_UPLAND + DOMAIN_LENGTH_M) * x - 0.5 * (x ** 2))

    # Image-well Green's function for extraction wells (reduces seaward flux for x < x_i)
    phi_wells = np.zeros_like(phi_nat)
    for idx in range(4):
        phi_wells += (Q[:, idx : idx + 1] / W_CORRIDOR) * np.minimum(x, WELL_X[idx])

    # MAR barrier injects freshwater at x = 300 m, boosting potential seaward and creating local mound
    phi_mar = (Q_mar / W_CORRIDOR) * np.minimum(x, MAR_X)

    phi_net = np.maximum(0.0, phi_nat - phi_wells + phi_mar)

    # Ghyben-Herzberg head from Strack potential: Phi = 0.5 * K / delta * h_f^2
    h_f = DELTA * np.sqrt((2.0 / (DELTA * K)) * phi_net)

    # Effective freshwater head above sea-level rise anomaly
    h_eff = np.maximum(0.0, h_f - slr)

    # Unbounded regional interface depth z_s(x) = h_eff(x) / delta = 40 * h_eff(x)
    z_s_raw = h_eff / DELTA

    # Localized MAR freshwater mound depressing the interface near x = 300 m
    q_mar_unit = Q_mar / W_CORRIDOR
    dh_mar = (
        (q_mar_unit / (K * MAR_H_EFF))
        * np.minimum(x, MAR_X)
        * np.exp(-np.maximum(x - MAR_X, 0.0) / MAR_DECAY_L)
    )
    dz_mar = dh_mar / DELTA

    z_s_reg = z_s_raw + dz_mar
    return h_eff, z_s_raw, z_s_reg, dz_mar


def _interp_x_toe(z_s_reg: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Find wedge toe penetration X_toe where regional interface z_s_reg(x) = DOMAIN_DEPTH_M."""
    n_batch = z_s_reg.shape[0]
    x_toe = np.empty((n_batch,), dtype=np.float64)
    for b in range(n_batch):
        profile = z_s_reg[b]
        # Find first index where regional interface reaches aquifer bottom H = 50 m
        above = np.where(profile >= DOMAIN_DEPTH_M)[0]
        if len(above) == 0:
            x_toe[b] = DOMAIN_LENGTH_M
        elif above[0] == 0:
            x_toe[b] = 0.0
        else:
            j = int(above[0])
            z0, z1 = profile[j - 1], profile[j]
            x0, x1 = x_eval[j - 1], x_eval[j]
            if z1 <= z0:
                x_toe[b] = x1
            else:
                frac = (DOMAIN_DEPTH_M - z0) / (z1 - z0)
                x_toe[b] = x0 + frac * (x1 - x0)
    return x_toe


def simulate_batch(params: np.ndarray) -> Dict[str, np.ndarray]:
    """Vectorized batch simulation of the 2D coastal aquifer physics model.

    Args:
        params: Array of shape (N, 8) with [K, R, slr, Q1, Q2, Q3, Q4, Q_MAR].

    Returns:
        Dictionary containing:
            tds_grid: (N, NZ, NX) salinity field in mg/L.
            log10_tds_grid: (N, NZ, NX) log10(TDS) field.
            well_tds: (N, 4) TDS in mg/L at each well screen.
            x_toe: (N,) saltwater wedge toe penetration in meters.
            z_s: (N, NX) regional interface depth clipped to [0, H].
            z_int: (N, NX) effective interface depth including upconing & MAR.
            cone_rise: (N, 4) Bear & Dagan localized upconing rise in meters.
            clearance: (N, 4) vertical clearance d_i in meters.
            upconing_critical: (N, 4) boolean array where cone_rise > 0.4 * clearance.
    """
    params = np.atleast_2d(np.asarray(params, dtype=np.float64))
    n_batch = params.shape[0]
    K = params[:, 0:1]
    Q = params[:, 3:7]

    # 1. Regional interface along x grid and at exact well x-locations
    _, _, z_s_reg_grid, dz_mar_grid = _compute_regional_profile(params, X_COORDS)
    _, _, z_s_reg_wells, _ = _compute_regional_profile(params, WELL_X)

    # Wedge toe X_toe where regional interface intersects aquifer base H = 50 m
    x_toe = _interp_x_toe(z_s_reg_grid, X_COORDS)

    # 2. Bear & Dagan (1964) localized saltwater upconing beneath each extraction well
    # Vertical clearance d_i = max(z_s(x_i) - z_screen_i, 1.0)
    # Note: z_s_reg_wells clipped to H for regional wedge position; smooth attenuation
    # applied beyond the wedge toe so wells inland of X_toe don't pull bedrock salinity.
    z_s_well_clipped = np.minimum(z_s_reg_wells, DOMAIN_DEPTH_M)
    clearance = np.maximum(z_s_well_clipped - WELL_Z[None, :], 1.0)

    # Wedge presence weight: ~1 where regional interface < H, tapering smoothly to 0 inland of toe
    wedge_weight = 1.0 / (1.0 + np.exp((z_s_reg_wells - DOMAIN_DEPTH_M - 3.0) / 3.5))

    # Bear & Dagan formula: dz_cone_i = Q_i / (2 * pi * delta * K * d_i)
    cone_rise_raw = Q / (2.0 * np.pi * DELTA * K * clearance)
    cone_rise = cone_rise_raw * wedge_weight
    upconing_critical = (wedge_weight > 0.25) & (cone_rise > 0.4 * clearance)

    # 3. Effective interface elevation z_int(x)
    # z_int(x) = z_s(x) - sum_i dz_cone_i * exp(-(x - x_i)^2 / (2 * sigma_w^2)) + dz_MAR(x)
    # Note: z_s_reg_grid already includes dz_MAR(x) on top of z_s_raw(x).
    upconing_profile = np.zeros((n_batch, NX), dtype=np.float64)
    for idx in range(4):
        gauss = np.exp(-0.5 * ((X_COORDS[None, :] - WELL_X[idx]) / SIGMA_CONE_X) ** 2)
        upconing_profile += cone_rise[:, idx : idx + 1] * gauss

    z_int_grid = np.clip(z_s_reg_grid - upconing_profile, 0.0, DOMAIN_DEPTH_M * 1.4)

    # 4. Advection-Dispersion Mixing Zone (erfc) across 2D grid (N, NZ, NX)
    # Interface slope increases longitudinal dispersion projection into mixing thickness
    dz_dx = np.gradient(z_int_grid, X_COORDS, axis=1)
    dist_from_toe = np.maximum(x_toe[:, None] - X_COORDS[None, :], 0.0)
    sigma_z = np.sqrt(
        (2.2) ** 2
        + 2.0 * ALPHA_T * (0.04 * dist_from_toe + 1.0)
        + (0.12 * ALPHA_L * np.abs(dz_dx)) ** 2
    )  # (N, NX)

    # Vertical interface dispersion probability p_int in [0, 1]
    arg_int = (z_int_grid[:, None, :] - Z_COORDS[None, :, None]) / (
        np.sqrt(2.0) * sigma_z[:, None, :]
    )
    p_int = 0.5 * erfc(arg_int)

    # Coastal ocean boundary dispersion at x = 0 (enforces C(x=0, z) = C_seawater)
    p_coast = erfc(X_COORDS / (2.0 * np.sqrt(ALPHA_L * 35.0)))  # (NX,)
    p_total = 1.0 - (1.0 - p_int) * (1.0 - p_coast[None, None, :])

    tds_grid = TDS_FRESH + (TDS_SEA - TDS_FRESH) * p_total

    # Exact well-screen TDS extraction via bilinear evaluation at (WELL_X, WELL_Z)
    well_tds = np.empty((n_batch, 4), dtype=np.float64)
    for idx in range(4):
        wx = WELL_X[idx]
        wz = WELL_Z[idx]
        # Interpolate z_int and sigma_z at wx (exact x_idx or linear interp)
        ix0 = int(np.searchsorted(X_COORDS, wx) - 1)
        ix0 = max(0, min(NX - 2, ix0))
        tx = (wx - X_COORDS[ix0]) / (X_COORDS[ix0 + 1] - X_COORDS[ix0])
        z_int_w = (1.0 - tx) * z_int_grid[:, ix0] + tx * z_int_grid[:, ix0 + 1]
        sig_w = (1.0 - tx) * sigma_z[:, ix0] + tx * sigma_z[:, ix0 + 1]
        p_int_w = 0.5 * erfc((z_int_w - wz) / (np.sqrt(2.0) * sig_w))
        p_coast_w = float(erfc(wx / (2.0 * np.sqrt(ALPHA_L * 35.0))))
        p_w = 1.0 - (1.0 - p_int_w) * (1.0 - p_coast_w)
        well_tds[:, idx] = TDS_FRESH + (TDS_SEA - TDS_FRESH) * p_w

    return {
        "tds_grid": tds_grid,
        "log10_tds_grid": np.log10(np.maximum(tds_grid, 1.0)),
        "well_tds": well_tds,
        "x_toe": x_toe,
        "z_s": np.clip(z_s_reg_grid, 0.0, DOMAIN_DEPTH_M),
        "z_int": np.clip(z_int_grid, 0.0, DOMAIN_DEPTH_M),
        "cone_rise": cone_rise,
        "clearance": clearance,
        "upconing_critical": upconing_critical,
    }


def compute_kpis(
    K: float,
    Q: np.ndarray,
    Q_mar: float,
    well_tds: np.ndarray,
    x_toe: float,
    cone_rise: Optional[np.ndarray] = None,
    clearance: Optional[np.ndarray] = None,
    upconing_critical: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute BIS IS 10500 compliance and Energy-Water-Carbon Nexus KPIs."""
    Q = np.asarray(Q, dtype=np.float64)
    well_tds = np.asarray(well_tds, dtype=np.float64)

    # Pumping & MAR energy (kWh/day): E = (rho * g * Q * TDH) / (3.6e6 * eta)
    # Static lift + drawdown + system pressure head (m)
    tdh_wells = 0.5 * WELL_Z + 15.0 + Q / (2.0 * np.pi * max(K, 1.0) * 10.0)
    tdh_mar = 18.0 + Q_mar / (2.0 * np.pi * max(K, 1.0) * 10.0)

    e_wells = float(np.sum((9.81 * Q * tdh_wells) / (3600.0 * PUMP_EFFICIENCY)))
    e_mar = float((9.81 * Q_mar * tdh_mar) / (3600.0 * PUMP_EFFICIENCY))
    pumping_kwh_day = e_wells + e_mar

    # BIS IS 10500:2012 compliance per well
    wells_info: List[Dict[str, Any]] = []
    safe_yield_m3_day = 0.0
    compliant_count = 0

    for idx in range(4):
        tds_val = float(well_tds[idx])
        q_val = float(Q[idx])
        if tds_val <= BIS_ACCEPTABLE_TDS:
            status = "Acceptable"
            compliant = True
            compliant_count += 1
            safe_yield_m3_day += q_val
        elif tds_val <= BIS_PERMISSIBLE_TDS:
            status = "Permissible"
            compliant = False
        else:
            status = "Breach"
            compliant = False

        entry: Dict[str, Any] = {
            "well_id": f"W{idx + 1}",
            "x_m": float(WELL_X[idx]),
            "z_screen_m": float(WELL_Z[idx]),
            "q_m3_day": round(q_val, 2),
            "tds_mg_l": round(tds_val, 1),
            "bis_status": status,
            "bis_acceptable": compliant,
        }
        if cone_rise is not None and clearance is not None and upconing_critical is not None:
            entry["cone_rise_m"] = round(float(cone_rise[idx]), 2)
            entry["clearance_m"] = round(float(clearance[idx]), 2)
            entry["upconing_critical"] = bool(upconing_critical[idx])
        wells_info.append(entry)

    total_extraction_m3_day = float(np.sum(Q))
    ro_energy_saved_kwh_day = safe_yield_m3_day * RO_ENERGY_KWH_PER_M3
    co2_avoided_kg_day = ro_energy_saved_kwh_day * GRID_CO2_KG_PER_KWH

    # Human & Economic Impact Metrics (135 LPCD urban water norm, ₹8.50/kWh or $0.12/kWh)
    people_served_safe = int(round((safe_yield_m3_day * 1000.0) / 135.0))
    annual_ro_cost_saved_inr_lakhs = round((ro_energy_saved_kwh_day * 8.5 * 365.0) / 100000.0, 2)
    annual_ro_cost_saved_usd = round(ro_energy_saved_kwh_day * 0.12 * 365.0, 0)
    annual_co2_avoided_tonnes = round((co2_avoided_kg_day * 365.0) / 1000.0, 1)

    return {
        "x_toe_m": round(float(x_toe), 1),
        "compliant_wells": compliant_count,
        "total_wells": 4,
        "total_extraction_m3_day": round(total_extraction_m3_day, 1),
        "safe_yield_m3_day": round(safe_yield_m3_day, 1),
        "mar_injection_m3_day": round(float(Q_mar), 1),
        "pumping_kwh_day": round(pumping_kwh_day, 2),
        "ro_energy_saved_kwh_day": round(ro_energy_saved_kwh_day, 2),
        "co2_avoided_kg_day": round(co2_avoided_kg_day, 2),
        "people_served_safe": people_served_safe,
        "annual_ro_cost_saved_inr_lakhs": annual_ro_cost_saved_inr_lakhs,
        "annual_ro_cost_saved_usd": annual_ro_cost_saved_usd,
        "annual_co2_avoided_tonnes": annual_co2_avoided_tonnes,
        "wells": wells_info,
    }


def simulate_aquifer(
    K: float,
    R: float,
    slr: float,
    Q1: float,
    Q2: float,
    Q3: float,
    Q4: float,
    Q_MAR: float,
) -> Dict[str, Any]:
    """Run full 2D physics simulation for a single scenario."""
    params = np.array([[K, R, slr, Q1, Q2, Q3, Q4, Q_MAR]], dtype=np.float64)
    res = simulate_batch(params)
    kpis = compute_kpis(
        K=K,
        Q=np.array([Q1, Q2, Q3, Q4], dtype=np.float64),
        Q_mar=Q_MAR,
        well_tds=res["well_tds"][0],
        x_toe=float(res["x_toe"][0]),
        cone_rise=res["cone_rise"][0],
        clearance=res["clearance"][0],
        upconing_critical=res["upconing_critical"][0],
    )
    return {
        "x_coords": X_COORDS,
        "z_coords": Z_COORDS,
        "tds_grid": res["tds_grid"][0],
        "log10_tds_grid": res["log10_tds_grid"][0],
        "well_tds": res["well_tds"][0],
        "x_toe": float(res["x_toe"][0]),
        "z_s": res["z_s"][0],
        "z_int": res["z_int"][0],
        "cone_rise": res["cone_rise"][0],
        "clearance": res["clearance"][0],
        "upconing_critical": res["upconing_critical"][0],
        "kpis": kpis,
    }


def _run_verification_tests() -> None:
    """Verify physical monotonicity invariants, presets, and batch speed."""
    print("=== Phase 1 Physics Engine Verification ===")

    # Test 1: Increasing Q1 raises TDS1 via localized Bear & Dagan upconing
    base = simulate_aquifer(K=22.0, R=180.0, slr=0.1, Q1=300.0, Q2=600.0, Q3=600.0, Q4=600.0, Q_MAR=200.0)
    high_q1 = simulate_aquifer(K=22.0, R=180.0, slr=0.1, Q1=1800.0, Q2=600.0, Q3=600.0, Q4=600.0, Q_MAR=200.0)
    tds1_base = float(base["well_tds"][0])
    tds1_high = float(high_q1["well_tds"][0])
    print(f"[Upconing Test] Q1=300 -> TDS1={tds1_base:.1f} mg/L | Q1=1800 -> TDS1={tds1_high:.1f} mg/L")
    assert tds1_high > tds1_base, "Increasing Q1 must increase TDS1 via upconing!"

    # Test 2: Increasing Q_MAR pushes X_toe seaward (decreases X_toe)
    no_mar = simulate_aquifer(K=25.0, R=180.0, slr=0.2, Q1=800.0, Q2=800.0, Q3=800.0, Q4=800.0, Q_MAR=0.0)
    with_mar = simulate_aquifer(K=25.0, R=180.0, slr=0.2, Q1=800.0, Q2=800.0, Q3=800.0, Q4=800.0, Q_MAR=1500.0)
    toe_no_mar = no_mar["x_toe"]
    toe_with_mar = with_mar["x_toe"]
    print(f"[MAR Barrier Test] Q_MAR=0 -> X_toe={toe_no_mar:.1f} m | Q_MAR=1500 -> X_toe={toe_with_mar:.1f} m")
    assert toe_with_mar < toe_no_mar, "Increasing Q_MAR must push X_toe seaward (smaller X_toe)!"

    # Test 3: Evaluate all 3 presets
    for preset in PRESETS:
        out = simulate_aquifer(**preset["params"])
        kpis = out["kpis"]
        well_str = ", ".join(f"{w['well_id']}:{w['tds_mg_l']}({w['bis_status']})" for w in kpis["wells"])
        print(
            f"[Preset: {preset['short_label']}] X_toe={kpis['x_toe_m']}m | "
            f"Compliant={kpis['compliant_wells']}/4 | SafeYield={kpis['safe_yield_m3_day']} m3/d | "
            f"{well_str}"
        )

    # Test 4: Vectorized batch speed for 2,500 scenarios
    rng = np.random.default_rng(42)
    lows = PARAM_BOUNDS[:, 0]
    highs = PARAM_BOUNDS[:, 1]
    batch_params = lows + rng.random((2500, 8)) * (highs - lows)
    t0 = time.perf_counter()
    batch_out = simulate_batch(batch_params)
    elapsed = time.perf_counter() - t0
    print(f"[Batch Speed Test] 2,500 scenarios simulated in {elapsed:.3f} s | grid shape={batch_out['tds_grid'].shape}")
    assert elapsed < 10.0, f"Batch simulation took {elapsed:.2f}s (> 10s limit)"
    assert np.all(np.isfinite(batch_out["tds_grid"])), "Non-finite values in TDS grid!"
    print("=== All Phase 1 Tests PASSED ===")


if __name__ == "__main__":
    _run_verification_tests()
