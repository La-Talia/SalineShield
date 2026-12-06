import { ArrowRight, CheckCircle2, Database, Loader2, MapPin, Radio, RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";
import { assimilateFieldEC, fetchFieldLogs } from "../api";
import type { AquiferParams, AssimilateECResponse, FieldLogEntry } from "../types";

interface FieldLoggerTabProps {
  params: AquiferParams;
  onAssimilated: (res: AssimilateECResponse) => void;
}

const PIEZOMETER_QUICK_PRESETS = [
  { id: "PZ-COAST-01", x_m: 380, z_m: 30, ec_us_cm: 24000, label: "PZ-COAST-01 (380m, z=30m)" },
  { id: "PZ-MID-01", x_m: 550, z_m: 38, ec_us_cm: 18000, label: "PZ-MID-01 (550m, z=38m)" },
  { id: "PZ-INLAND-02", x_m: 800, z_m: 45, ec_us_cm: 4500, label: "PZ-INLAND-02 (800m, z=45m)" },
];

export default function FieldLoggerTab({ params, onAssimilated }: FieldLoggerTabProps) {
  const [piezometerId, setPiezometerId] = useState("PZ-MID-01");
  const [xM, setXM] = useState(550);
  const [zM, setZM] = useState(38);
  const [ecUsCm, setEcUsCm] = useState(18000);
  const [notes, setNotes] = useState("Handheld Hanna HI98192 EC probe reading");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<AssimilateECResponse | null>(null);
  const [logs, setLogs] = useState<FieldLogEntry[]>([]);
  const [loadingLogs, setLoadingLogs] = useState(false);

  async function loadLogs() {
    setLoadingLogs(true);
    try {
      const data = await fetchFieldLogs();
      setLogs(data);
    } catch {
      // Ignore transient fetch errors on initial mount
    } finally {
      setLoadingLogs(false);
    }
  }

  useEffect(() => {
    void loadLogs();
  }, []);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      const res = await assimilateFieldEC({
        ...params,
        piezometer_id: piezometerId.trim() || "PZ-FIELD",
        x_m: xM,
        z_m: zM,
        ec_us_cm: ecUsCm,
        K_prior: params.K,
        notes,
      });
      setLastResult(res);
      onAssimilated(res);
      await loadLogs();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to assimilate EC reading");
    } finally {
      setSubmitting(false);
    }
  }

  const convertedTds = Math.round(0.65 * ecUsCm);

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
      {/* Mobile-First Handheld EC Probe Form */}
      <div className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-4 backdrop-blur sm:p-6 lg:col-span-5">
        <div className="flex items-center gap-2 text-cyan-300">
          <Radio className="h-5 w-5" />
          <h2 className="text-base font-bold text-slate-100">
            Field EC Probe &amp; Bayesian K Calibration
          </h2>
        </div>
        <p className="mt-1 text-xs text-slate-400">
          Log handheld Electrical Conductivity (μS/cm) from observation piezometers. SalineShield converts EC → TDS (0.65 × EC) and runs bounded MAP optimization to recalibrate local hydraulic conductivity K.
        </p>

        {/* Quick Piezometer Presets */}
        <div className="mt-4">
          <p className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Quick Piezometer Stations
          </p>
          <div className="flex flex-wrap gap-1.5">
            {PIEZOMETER_QUICK_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => {
                  setPiezometerId(p.id);
                  setXM(p.x_m);
                  setZM(p.z_m);
                  setEcUsCm(p.ec_us_cm);
                }}
                className="rounded-lg border border-slate-700/80 bg-slate-950/70 px-2.5 py-1 text-[11px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200"
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={(e) => void handleSubmit(e)} className="mt-4 space-y-3.5">
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Piezometer ID
            </label>
            <input
              type="text"
              value={piezometerId}
              onChange={(e) => setPiezometerId(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-cyan-400 focus:outline-none"
              required
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Distance Inland x (m)
              </label>
              <input
                type="number"
                min={0}
                max={2000}
                step={5}
                value={xM}
                onChange={(e) => setXM(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 tabular-nums focus:border-cyan-400 focus:outline-none"
                required
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Screen Depth z (m)
              </label>
              <input
                type="number"
                min={0}
                max={50}
                step={0.5}
                value={zM}
                onChange={(e) => setZM(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 tabular-nums focus:border-cyan-400 focus:outline-none"
                required
              />
            </div>
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label className="font-medium text-slate-300">
                Handheld EC Reading (μS/cm)
              </label>
              <span className="font-mono text-cyan-300 tabular-nums">
                ≈ {convertedTds.toLocaleString()} mg/L TDS
              </span>
            </div>
            <input
              type="number"
              min={100}
              max={65000}
              step={50}
              value={ecUsCm}
              onChange={(e) => setEcUsCm(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2.5 text-base font-semibold text-cyan-200 tabular-nums focus:border-cyan-400 focus:outline-none"
              required
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Field Notes
            </label>
            <input
              type="text"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Probe ID, tidal stage, weather..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
            />
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-sky-500 px-4 py-3 text-sm font-semibold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-60"
          >
            {submitting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <MapPin className="h-4 w-4" />
            )}
            Assimilate EC &amp; Recalibrate Aquifer K
          </button>
        </form>

        {error && (
          <div className="mt-3 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
            {error}
          </div>
        )}

        {lastResult && (
          <div className="mt-4 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3.5 text-xs">
            <div className="flex items-center gap-2 font-semibold text-emerald-300">
              <CheckCircle2 className="h-4 w-4" />
              Bayesian Calibration Applied to Digital Twin
            </div>
            <div className="mt-2 grid grid-cols-2 gap-2 tabular-nums">
              <div className="rounded-lg bg-slate-950/70 p-2">
                <div className="text-[11px] text-slate-400">Conductivity K</div>
                <div className="mt-0.5 flex items-center gap-1.5 font-mono font-bold text-slate-100">
                  <span>{lastResult.k_prior.toFixed(1)}</span>
                  <ArrowRight className="h-3.5 w-3.5 text-cyan-400" />
                  <span className="text-emerald-300">{lastResult.k_calibrated.toFixed(2)} m/d</span>
                </div>
              </div>
              <div className="rounded-lg bg-slate-950/70 p-2">
                <div className="text-[11px] text-slate-400">Model TDS @ ({lastResult.x_m}m, {lastResult.z_m}m)</div>
                <div className="mt-0.5 flex items-center gap-1.5 font-mono font-bold text-slate-100">
                  <span className="text-slate-400">{lastResult.tds_pred_before_mg_l.toFixed(0)}</span>
                  <ArrowRight className="h-3.5 w-3.5 text-cyan-400" />
                  <span className="text-cyan-300">{lastResult.tds_pred_after_mg_l.toFixed(0)} mg/L</span>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* SQLite Historical Assimilation Log */}
      <div className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-4 backdrop-blur sm:p-6 lg:col-span-7">
        <div className="mb-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Database className="h-5 w-5 text-cyan-400" />
            <h2 className="text-base font-bold text-slate-100">
              Assimilated Piezometer History (SQLite)
            </h2>
          </div>
          <button
            type="button"
            onClick={() => void loadLogs()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loadingLogs ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>

        <div className="overflow-x-auto rounded-xl border border-slate-800">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-950 text-slate-400">
              <tr>
                <th className="px-3 py-2.5">Station</th>
                <th className="px-3 py-2.5">Coords (x, z)</th>
                <th className="px-3 py-2.5">EC (μS/cm)</th>
                <th className="px-3 py-2.5">TDS Obs</th>
                <th className="px-3 py-2.5">K Prior → Calibrated</th>
                <th className="px-3 py-2.5">TDS Before → After</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 bg-slate-900/40 tabular-nums">
              {logs.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-8 text-center text-slate-500">
                    No field EC readings logged yet. Submit a reading on the left to calibrate K.
                  </td>
                </tr>
              ) : (
                logs.map((row) => (
                  <tr key={row.id} className="hover:bg-slate-800/40">
                    <td className="px-3 py-2.5">
                      <div className="font-semibold text-slate-200">{row.piezometer_id}</div>
                      <div className="text-[10px] text-slate-500">
                        {new Date(row.created_at).toLocaleString()}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-slate-300">
                      ({row.x_m}m, {row.z_m}m)
                    </td>
                    <td className="px-3 py-2.5 font-mono text-cyan-300">
                      {row.ec_us_cm.toLocaleString()}
                    </td>
                    <td className="px-3 py-2.5 font-mono text-slate-200">
                      {row.tds_observed_mg_l.toLocaleString()} mg/L
                    </td>
                    <td className="px-3 py-2.5 font-mono">
                      <span className="text-slate-400">{row.k_prior.toFixed(1)}</span>
                      <span className="mx-1 text-slate-500">→</span>
                      <span className="font-semibold text-emerald-300">
                        {row.k_calibrated.toFixed(2)} m/d
                      </span>
                    </td>
                    <td className="px-3 py-2.5 font-mono">
                      <span className="text-slate-400">{row.tds_pred_before_mg_l.toFixed(0)}</span>
                      <span className="mx-1 text-slate-500">→</span>
                      <span className="text-cyan-300">{row.tds_pred_after_mg_l.toFixed(0)} mg/L</span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
