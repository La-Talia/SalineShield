"""End-to-end live HTTP verification suite for SalineShield backend & ML pipeline."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent


def wait_for_server(base_url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base_url}/api/health", timeout=2.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.4)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout_s}s")


def main() -> None:
    port = 8011
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        wait_for_server(base_url)
        with httpx.Client(base_url=base_url, timeout=15.0) as client:
            # 1. Health & Surrogate Metrics
            health = client.get("/api/health").json()
            assert health["status"] == "ok"
            val_r2 = health["metrics"]["val_r2_grid_log10"]
            assert val_r2 > 0.96, f"Expected R2 > 0.96, got {val_r2}"
            print(f"[E2E 1/5] /api/health OK | val_R2(grid_log10)={val_r2}")

            # 2. Presets
            presets_resp = client.get("/api/presets").json()
            presets = presets_resp["presets"]
            assert len(presets) == 3
            print(f"[E2E 2/5] /api/presets OK | {[p['id'] for p in presets]}")

            # 3. Predict on Summer Crisis preset
            crisis_params = next(p["params"] for p in presets if p["id"] == "summer_upconing")
            pred = client.post("/api/predict", json=crisis_params).json()
            assert len(pred["tds_grid"]) == 40 and len(pred["tds_grid"][0]) == 100
            assert pred["latency_ms"] < 20.0, f"Latency too high: {pred['latency_ms']} ms"
            assert pred["kpis"]["compliant_wells"] < 4
            assert len(pred["contours"]["bis_acceptable_500"]["x"]) > 0
            assert "people_served_safe" in pred["kpis"]
            print(
                f"[E2E 3/6] /api/predict OK | latency={pred['latency_ms']} ms | "
                f"X_toe={pred['kpis']['x_toe_m']} m | compliant={pred['kpis']['compliant_wells']}/4"
            )

            # 3b. Verify against exact physics
            ver = client.post("/api/verify-physics", json=crisis_params).json()
            assert "bis_agreement" in ver and ver["grid_log10_rmse"] < 0.25
            print(
                f"[E2E 4/6] /api/verify-physics OK | toe_err={ver['toe_abs_err_m']} m | "
                f"grid_log10_rmse={ver['grid_log10_rmse']} | BIS={ver['bis_agreement']}"
            )

            # 4. SLSQP Optimize
            opt = client.post(
                "/api/optimize",
                json={
                    "K": 22.0,
                    "R": 120.0,
                    "slr": 0.10,
                    "Q_demand": 3800.0,
                    "baseline_schedule": [1650.0, 1150.0, 600.0, 400.0, 0.0],
                },
            ).json()
            assert opt["feasible"] is True
            assert opt["optimized"]["kpis"]["compliant_wells"] == 4
            assert opt["deltas"]["ro_energy_saved_delta_kwh_day"] > 0
            print(
                f"[E2E 4/5] /api/optimize OK | time={opt['optimization_time_ms']} ms | "
                f"compliant=4/4 | +{opt['deltas']['ro_energy_saved_delta_kwh_day']} kWh/d RO saved"
            )

            # 5. Field EC Assimilation + SQLite Logs
            assim = client.post(
                "/api/assimilate-ec",
                json={
                    "piezometer_id": "PZ-E2E-01",
                    "x_m": 550.0,
                    "z_m": 38.0,
                    "ec_us_cm": 18000.0,
                    "K_prior": 20.0,
                    "R": 180.0,
                    "slr": 0.10,
                    "Q1": 800.0,
                    "Q2": 800.0,
                    "Q3": 800.0,
                    "Q4": 800.0,
                    "Q_MAR": 200.0,
                    "notes": "E2E automated check",
                },
            ).json()
            assert 25.0 <= assim["k_calibrated"] <= 35.0
            logs = client.get("/api/logs").json()["logs"]
            assert any(row["piezometer_id"] == "PZ-E2E-01" for row in logs)
            print(
                f"[E2E 5/5] /api/assimilate-ec & /api/logs OK | "
                f"K_prior=20.0 -> K_cal={assim['k_calibrated']} m/d | logs={len(logs)}"
            )

        print("=== ALL E2E TESTS PASSED ===")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
