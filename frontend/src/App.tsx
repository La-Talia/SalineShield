import { Radio, ShieldCheck, Waves } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { fetchHealth, fetchPrediction, fetchPresets } from "./api";
import AquiferCrossSection from "./components/AquiferCrossSection";
import ControlPanel from "./components/ControlPanel";
import FieldLoggerTab from "./components/FieldLoggerTab";
import KpiBar from "./components/KpiBar";
import OptimizeModal from "./components/OptimizeModal";
import type {
  AquiferParams,
  AssimilateECResponse,
  HealthResponse,
  OptimizeResponse,
  PredictResponse,
  PresetItem,
  ScheduleDict,
} from "./types";

const INITIAL_PARAMS: AquiferParams = {
  K: 22.0,
  R: 120.0,
  slr: 0.1,
  Q1: 1850.0,
  Q2: 1350.0,
  Q3: 700.0,
  Q4: 400.0,
  Q_MAR: 0.0,
};

type ActiveTab = "twin" | "field";

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("twin");
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [activePresetId, setActivePresetId] = useState<string | null>("summer_upconing");
  const [params, setParams] = useState<AquiferParams>(INITIAL_PARAMS);
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [loadingPred, setLoadingPred] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [optimizeOpen, setOptimizeOpen] = useState(false);
  const [bannerMsg, setBannerMsg] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const skipNextFetchRef = useRef(false);

  // Load presets and model health metrics on initial mount
  useEffect(() => {
    fetchHealth()
      .then((h) => setHealth(h))
      .catch(() => {
        // Handled cleanly if backend is offline
      });
    fetchPresets()
      .then((list) => {
        setPresets(list);
        const crisis = list.find((p) => p.id === "summer_upconing") ?? list[0];
        if (crisis) {
          setActivePresetId(crisis.id);
          setParams(crisis.params);
        }
      })
      .catch((err) => {
        setApiError(err instanceof Error ? err.message : "Unable to reach backend API");
      });
  }, []);

  // Debounced live PINN surrogate prediction whenever params change
  useEffect(() => {
    if (skipNextFetchRef.current) {
      skipNextFetchRef.current = false;
      return;
    }

    const timer = window.setTimeout(() => {
      if (abortRef.current) {
        abortRef.current.abort();
      }
      const controller = new AbortController();
      abortRef.current = controller;

      setLoadingPred(true);
      fetchPrediction(params, controller.signal)
        .then((res) => {
          setPrediction(res);
          setApiError(null);
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setApiError(err instanceof Error ? err.message : "Prediction failed");
        })
        .finally(() => {
          setLoadingPred(false);
        });
    }, 60);

    return () => window.clearTimeout(timer);
  }, [params]);

  function handleChangeParam(key: keyof AquiferParams, value: number) {
    setActivePresetId(null);
    setBannerMsg(null);
    setParams((prev) => ({ ...prev, [key]: value }));
  }

  function handleSelectPreset(preset: PresetItem) {
    setActivePresetId(preset.id);
    setBannerMsg(null);
    setParams(preset.params);
  }

  function handleApplyOptimized(schedule: ScheduleDict, res: OptimizeResponse) {
    skipNextFetchRef.current = true;
    setActivePresetId(null);
    setParams((prev) => ({
      ...prev,
      Q1: schedule.Q1,
      Q2: schedule.Q2,
      Q3: schedule.Q3,
      Q4: schedule.Q4,
      Q_MAR: schedule.Q_MAR,
    }));
    setPrediction(res.optimized_prediction);
    setOptimizeOpen(false);
    setBannerMsg(
      `Applied AI-Optimized Schedule: ${res.optimized.kpis.compliant_wells}/4 wells BIS compliant, +${res.deltas.ro_energy_saved_delta_kwh_day.toLocaleString()} kWh/d RO energy saved.`
    );
  }

  function handleAssimilatedEC(res: AssimilateECResponse) {
    skipNextFetchRef.current = true;
    setActivePresetId(null);
    setParams((prev) => ({ ...prev, K: res.k_calibrated }));
    setPrediction(res.updated_prediction);
    setBannerMsg(
      `Assimilated ${res.piezometer_id} (${res.ec_us_cm.toLocaleString()} μS/cm): Hydraulic conductivity K recalibrated from ${res.k_prior.toFixed(1)} → ${res.k_calibrated.toFixed(2)} m/day.`
    );
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Sticky Top Header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500 to-emerald-500 text-slate-950 shadow-md shadow-cyan-500/20">
              <Waves className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-slate-100 sm:text-lg">
                  SalineShield
                </h1>
                <span className="hidden rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-emerald-300 sm:inline-flex">
                  PINN Digital Twin
                </span>
                {health && (
                  <span className="hidden rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-mono text-cyan-300 md:inline-flex">
                    R² {health.metrics.val_r2_grid_log10.toFixed(3)} • {health.metrics.inference_latency_ms.toFixed(1)} ms
                  </span>
                )}
              </div>
              <p className="text-[11px] text-slate-400">
                Coastal Saltwater Intrusion, Bear-Dagan Upconing &amp; MAR Remediation
              </p>
            </div>
          </div>

          {/* Tab Navigation */}
          <nav className="flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900 p-1">
            <button
              type="button"
              onClick={() => setActiveTab("twin")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                activeTab === "twin"
                  ? "bg-cyan-500 text-slate-950 shadow-sm"
                  : "text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              Aquifer Twin
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("field")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                activeTab === "field"
                  ? "bg-cyan-500 text-slate-950 shadow-sm"
                  : "text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <Radio className="h-3.5 w-3.5" />
              Field EC Logger
            </button>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] space-y-4 px-4 py-4 sm:px-6 sm:py-5">
        {apiError && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
            Backend connection issue: {apiError}. Ensure FastAPI is running on port 8000.
          </div>
        )}

        {bannerMsg && (
          <div className="flex items-center justify-between gap-3 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
            <span>{bannerMsg}</span>
            <button
              type="button"
              onClick={() => setBannerMsg(null)}
              className="text-emerald-300 underline hover:text-white"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Top KPI Bar */}
        <KpiBar kpis={prediction?.kpis ?? null} />

        {activeTab === "twin" ? (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <div className="lg:col-span-8 xl:col-span-9">
              <AquiferCrossSection prediction={prediction} loading={loadingPred} />
            </div>
            <div className="lg:col-span-4 xl:col-span-3">
              <ControlPanel
                params={params}
                presets={presets}
                activePresetId={activePresetId}
                onChangeParam={handleChangeParam}
                onSelectPreset={handleSelectPreset}
                onOpenOptimize={() => setOptimizeOpen(true)}
              />
            </div>
          </div>
        ) : (
          <FieldLoggerTab params={params} onAssimilated={handleAssimilatedEC} />
        )}
      </main>

      <OptimizeModal
        open={optimizeOpen}
        params={params}
        onClose={() => setOptimizeOpen(false)}
        onApplySchedule={handleApplyOptimized}
      />
    </div>
  );
}
