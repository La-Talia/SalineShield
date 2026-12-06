# SalineShield

**Physics-Informed ML & Wellfield Remediation Digital Twin for Coastal & Alluvial Saltwater Intrusion**

SalineShield models, predicts, calibrates, and optimizes groundwater extraction and Managed Aquifer Recharge (MAR) to protect coastal drinking-water wellfields against seawater wedge intrusion and localized upconing—without external Fortran/MODFLOW/SEAWAT binaries.

---

## Key Capabilities

- **Zero-Binary Vectorized Physics Engine (`physics_engine/`):** Simulates a 2D coastal aquifer cross-section ($L = 2000\text{ m}$, $H = 50\text{ m}$, $40 \times 100$ grid) in pure NumPy/SciPy, running **2,500 scenarios in ~1.9 s**.
- **Physics-Informed Neural Surrogate (`SalinePINNSurrogate`):** PyTorch hybrid encoder + `ConvTranspose2d` spatial decoder + tabular engineering head trained on 2,500 Latin Hypercube Sampling (LHS) scenarios with density-stratification ($\text{ReLU}(-\partial C/\partial z)$) and coastal boundary losses.
  - Validation $R^2$ ($\log_{10}\text{TDS}$ 2D grid): **0.9944** ($R^2$ linear $\text{mg/L}$: **0.9863**)
  - Validation $R^2$ (well $\log_{10}\text{TDS}$): **0.9925** ($R^2$ linear $\text{mg/L}$: **0.9766**)
  - Validation $R^2$ (wedge toe $X_{\text{toe}}$): **0.9937** (RMSE: **54.82 m**)
  - Single-scenario CPU inference latency: **~3.1 ms**
- **Constrained Safe-Yield & MAR Optimizer (`SLSQP`):** Uses PyTorch autograd Jacobians over the surrogate to minimize pumping + MAR electricity while meeting municipal water demand ($\sum Q_i \ge Q_{\text{demand}}$) and strict **BIS IS 10500:2012** compliance ($\text{TDS}_i \le 480\text{ mg/L}$) in **< 100 ms**.
- **Bayesian Field EC Assimilation (`FastAPI` + `SQLite`):** Converts handheld Electrical Conductivity ($\mu\text{S/cm}$) piezometer readings ($\text{TDS} = 0.65 \times \text{EC}$) and performs bounded MAP calibration of hydraulic conductivity $K \in [5, 50]\text{ m/day}$.
- **Interactive Desktop & Mobile PWA Dashboard (`React` + `Tailwind CSS` + `Plotly.js`):** Real-time 2D salinity plume heatmap, dashed `500 mg/L` & `2000 mg/L` BIS contour overlays, Bear & Dagan upconing diagnostics, 1-click AI schedule optimization, and a mobile-first Field EC Logger tab.

---

## System Architecture

```mermaid
flowchart LR
    P["Physics Engine (NumPy / SciPy)\nGhyben-Herzberg + Bear-Dagan + ERFC"] -->|"2,500 LHS Scenarios"| D["aquifer_dataset.npz"]
    D -->|"Physics-Informed Loss"| M["SalinePINNSurrogate (PyTorch)\nConvTranspose2d + Tabular Head"]
    M -->|"~3.1 ms Inference"| API["FastAPI Backend (:8000)\n/predict  /optimize  /assimilate-ec"]
    OPT["SLSQP Optimizer\nΣQ >= Demand, TDS <= 480 mg/L"] <--> M
    OPT <--> API
    DB[("SQLite\nsalineshield.db")] <--> API
    API <--> UI["React + Tailwind + Plotly.js\nDesktop & Mobile PWA (:5173)"]
```

---

## Governing Environmental Engineering Equations

1. **Ghyben-Herzberg Relation & Strack Coastal Wedge Toe ($X_{\text{toe}}$):**
   - Freshwater density $\rho_f = 1000\text{ kg/m}^3$, seawater density $\rho_s = 1025\text{ kg/m}^3$, density contrast $\delta = \frac{\rho_s - \rho_f}{\rho_f} = 0.025$.
   - Interface depth $z_s(x) = \frac{1}{\delta} h_{\text{eff}}(x) = 40\,h_{\text{eff}}(x)$, where $h_{\text{eff}}(x) = \max(0, h_f(x) - \Delta z_{\text{slr}})$ incorporates inland recharge $R$ ($\text{mm/yr}$), hydraulic conductivity $K$ ($\text{m/day}$), sea-level rise anomaly $\Delta z_{\text{slr}}$ ($\text{m}$), extraction $Q_1 \dots Q_4$, and MAR injection $Q_{\text{MAR}}$.
   - $X_{\text{toe}}$ is located where the regional interface intersects the aquifer base ($z_s(X_{\text{toe}}) = 50\text{ m}$).

2. **Bear & Dagan (1964) Localized Upconing & MAR Hydraulic Barrier:**
   - 4 municipal extraction wells at $x = [450, 750, 1100, 1450]\text{ m}$ ($z_{\text{screen}} = [18, 22, 25, 28]\text{ m}$) + 1 MAR freshwater barrier well at $x = 300\text{ m}, z = 25\text{ m}$.
   - Localized interface rise beneath well $i$:
     $$\Delta z_{\text{cone}, i} = \frac{Q_i}{2\pi\,\delta\,K\,d_i}, \qquad d_i = \max(z_s(x_i) - z_{\text{screen}, i},\ 1.0)$$
   - Critical upconing instability is flagged when $\Delta z_{\text{cone}, i} > 0.4\, d_i$.

3. **Advection-Dispersion Transition Zone ($C(x, z)$ in $\text{mg/L}$):**
   - Effective interface elevation:
     $$z_{\text{int}}(x) = z_s(x) - \sum_{i=1}^4 \Delta z_{\text{cone}, i} \exp\!\left(-\frac{(x - x_i)^2}{2\sigma_w^2}\right) + \Delta z_{\text{MAR}}(x)$$
   - Hydrodynamic mixing zone ($\alpha_L = 15\text{ m}, \alpha_T = 1.5\text{ m}$) modeled via complementary error function (`scipy.special.erfc`) transitioning from $C_f = 180\text{ mg/L}$ to $C_s = 35,000\text{ mg/L}$.

4. **BIS IS 10500:2012 & Energy-Water-Carbon Nexus KPIs:**
   - **Acceptable Limit:** $\text{TDS} \le 500\text{ mg/L}$ | **Permissible Limit:** $\text{TDS} \le 2000\text{ mg/L}$.
   - **Avoided RO Desalination Energy:** $2.5\text{ kWh/m}^3$ saved for every well maintained below $500\text{ mg/L}$.
   - **Avoided Grid Emissions:** $0.82\text{ kg CO}_2/\text{kWh}$.

---

## Project Structure

```text
SalineShield/
├── physics_engine/
│   ├── __init__.py
│   └── aquifer_physics.py       # Vectorized 2D coastal aquifer physics + KPIs + presets
├── ml_engine/
│   ├── __init__.py
│   ├── generate_dataset.py      # 2,500-scenario Latin Hypercube Sampling generator
│   ├── model.py                 # SalinePINNSurrogate PyTorch architecture
│   ├── train_surrogate.py       # Physics-informed training loop & validation metrics
│   ├── optimizer.py             # Constrained SLSQP safe-yield & MAR optimizer
│   ├── data/aquifer_dataset.npz # Pre-generated 2,500-scenario LHS dataset
│   └── artifacts/surrogate.pt   # Pre-trained PyTorch surrogate weights
├── backend/
│   ├── __init__.py
│   └── main.py                  # FastAPI endpoints + SQLite Bayesian EC assimilation
├── frontend/
│   ├── public/manifest.webmanifest
│   ├── src/
│   │   ├── App.tsx              # Main Twin + Field Logger shell
│   │   ├── api.ts               # Typed API client
│   │   ├── types.ts             # TypeScript interfaces
│   │   └── components/          # KpiBar, AquiferCrossSection, ControlPanel, OptimizeModal, FieldLoggerTab
│   ├── package.json
│   └── vite.config.ts
├── requirements.txt
├── start.py                     # Unified launcher for FastAPI (:8000) & Vite (:5173)
└── verify_e2e.py                # Automated live HTTP end-to-end verification suite
```

---

## Quick Start

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm

### 1. Install Dependencies
```bash
pip install -r requirements.txt
cd frontend && npm install && cd ..
```

### 2. Launch the Full-Stack Application
```bash
python start.py
```
- **Dashboard UI:** `http://localhost:5173`
- **Backend API & Swagger Docs:** `http://127.0.0.1:8000/docs`

*(Pre-trained weights `ml_engine/artifacts/surrogate.pt` are included; if missing, `start.py` automatically runs dataset generation and surrogate training.)*

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status and surrogate validation metrics |
| `GET` | `/api/presets` | Returns *Monsoon Safe*, *Summer Upconing Crisis*, and *2050 SLR Stress* presets |
| `POST` | `/api/predict` | Runs PINN surrogate for `[K, R, slr, Q1..Q4, Q_MAR]`, returning $40 \times 100$ TDS matrix, BIS contours, and KPIs |
| `POST` | `/api/verify-physics` | Benchmarks PINN surrogate output directly against the exact vectorized physics solver |
| `POST` | `/api/optimize` | Runs constrained SLSQP optimization for target `Q_demand`, returning Baseline vs. Optimized schedules |
| `POST` | `/api/assimilate-ec` | Converts handheld EC ($\mu\text{S/cm}$) to TDS, recalibrates $K$ via MAP optimization, and logs to SQLite |
| `GET` | `/api/logs` | Returns historical field EC calibration logs from SQLite (pre-seeded with 3 coastal piezometers) |

---

## Testing & Verification

```bash
# 1. Physics engine invariants & 2,500-scenario batch benchmark
python physics_engine/aquifer_physics.py

# 2. (Optional) Re-generate LHS dataset & re-train PINN surrogate
python ml_engine/generate_dataset.py
python ml_engine/train_surrogate.py

# 3. Constrained SLSQP optimizer smoke test
python ml_engine/optimizer.py

# 4. Live HTTP end-to-end test suite across all FastAPI endpoints
python verify_e2e.py

# 5. Frontend TypeScript check & production build
cd frontend && npm run build
```
