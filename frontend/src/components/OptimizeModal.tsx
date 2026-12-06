import { ArrowRight, CheckCircle2, Download, Loader2, Sparkles, X } from "lucide-react";
import { useEffect, useState } from "react";
import { runOptimization } from "../api";
import type { AquiferParams, OptimizeResponse, ScheduleDict } from "../types";
import PlotlyChart from "./PlotlyChart";

interface OptimizeModalProps {
  open: boolean;
  params: AquiferParams;
  onClose: () => void;
  onApplySchedule: (schedule: ScheduleDict, response: OptimizeResponse) => void;
}

export default function OptimizeModal({
  open,
  params,
  onClose,
  onApplySchedule,
}: OptimizeModalProps) {
  const currentTotal = Math.round(params.Q1 + params.Q2 + params.Q3 + params.Q4);
  const [demand, setDemand] = useState<number>(Math.max(1500, Math.min(7000, currentTotal || 3800)));
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<OptimizeResponse | null>(null);

  useEffect(() => {
    if (!open) return;
    const initDemand = Math.max(1000, Math.min(7500, currentTotal || 3800));
    setDemand(initDemand);
    void handleOptimize(initDemand);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  async function handleOptimize(targetDemand: number) {
    setLoading(true);
    setError(null);
    try {
      const res = await runOptimization({
        K: params.K,
        R: params.R,
        slr: params.slr,
        Q_demand: targetDemand,
        baseline_schedule: [params.Q1, params.Q2, params.Q3, params.Q4, params.Q_MAR],
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Optimization failed");
    } finally {
      setLoading(false);
    }
  }

  function handleDownloadCsv() {
    if (!result) return;
    const rows = [
      ["Well_ID", "Baseline_Q_m3_day", "Baseline_TDS_mg_L", "Baseline_BIS", "Optimized_Q_m3_day", "Optimized_TDS_mg_L", "Optimized_BIS"],
      ...result.optimized.kpis.wells.map((optW, idx) => {
        const baseW = result.baseline.kpis.wells[idx];
        return [
          optW.well_id,
          String(baseW.q_m3_day),
          String(baseW.tds_mg_l),
          baseW.bis_status,
          String(optW.q_m3_day),
          String(optW.tds_mg_l),
          optW.bis_status,
        ];
      }),
      [
        "MAR_BARRIER",
        String(result.baseline.schedule.Q_MAR),
        "0",
        "Freshwater",
        String(result.optimized.schedule.Q_MAR),
        "0",
        "Freshwater",
      ],
    ];
    const csv = rows.map((r) => r.join(",")).join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `salineshield_remediation_${Math.round(result.demand_m3_day)}m3d.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  if (!open) return null;

  const labels = ["W1 (450m)", "W2 (750m)", "W3 (1100m)", "W4 (1450m)", "MAR (300m)"];
  const barData = result
    ? [
        {
          type: "bar",
          name: "Baseline Schedule",
          x: labels,
          y: [
            result.baseline.schedule.Q1,
            result.baseline.schedule.Q2,
            result.baseline.schedule.Q3,
            result.baseline.schedule.Q4,
            result.baseline.schedule.Q_MAR,
          ],
          marker: { color: "#64748b" },
        },
        {
          type: "bar",
          name: "AI-Optimized (SLSQP)",
          x: labels,
          y: [
            result.optimized.schedule.Q1,
            result.optimized.schedule.Q2,
            result.optimized.schedule.Q3,
            result.optimized.schedule.Q4,
            result.optimized.schedule.Q_MAR,
          ],
          marker: { color: ["#10b981", "#10b981", "#10b981", "#10b981", "#06b6d4"] },
        },
      ]
    : [];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-3 backdrop-blur-sm sm:p-6">
      <div className="max-h-[92vh] w-full max-w-4xl overflow-y-auto rounded-2xl border border-slate-800 bg-slate-900 p-5 shadow-2xl">
        <div className="flex items-start justify-between gap-4 border-b border-slate-800 pb-4">
          <div>
            <div className="flex items-center gap-2 text-cyan-300">
              <Sparkles className="h-5 w-5" />
              <h2 className="text-lg font-bold text-slate-100">
                AI Constrained Safe-Yield &amp; MAR Optimizer (SLSQP)
              </h2>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Minimizes pumping + MAR electricity subject to ΣQᵢ ≥ Demand and strict BIS IS 10500 (TDSᵢ ≤ 480 mg/L)
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-800 p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Demand Control */}
        <div className="mt-4 flex flex-col gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex-1">
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">
                Target Municipal Water Demand (Q_demand)
              </span>
              <span className="font-mono font-bold text-cyan-300 tabular-nums">
                {demand.toLocaleString()} m³/day
              </span>
            </div>
            <input
              type="range"
              min={1000}
              max={7500}
              step={100}
              value={demand}
              onChange={(e) => setDemand(parseFloat(e.target.value))}
              className="scientific-slider w-full"
            />
          </div>
          <button
            type="button"
            disabled={loading}
            onClick={() => void handleOptimize(demand)}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-60"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
            Re-Optimize
          </button>
        </div>

        {error && (
          <div className="mt-4 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
            {error}
          </div>
        )}

        {loading && !result && (
          <div className="flex h-48 items-center justify-center gap-2 text-sm text-slate-400">
            <Loader2 className="h-5 w-5 animate-spin text-cyan-400" />
            Solving constrained SLSQP optimization over PINN surrogate...
          </div>
        )}

        {result && (
          <div className="mt-4 space-y-4">
            <div
              className={`rounded-xl border p-3 text-xs ${
                result.feasible
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-200"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold">{result.message}</span>
                <span className="font-mono text-[11px] opacity-80">
                  Solved in {result.optimization_time_ms.toFixed(1)} ms
                </span>
              </div>
            </div>

            {/* Comparative Impact Cards */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                <div className="text-[11px] uppercase text-slate-400">Compliant Wells</div>
                <div className="mt-1 flex items-center gap-2 text-lg font-bold tabular-nums">
                  <span className="text-slate-400">{result.baseline.kpis.compliant_wells}/4</span>
                  <ArrowRight className="h-4 w-4 text-cyan-400" />
                  <span className="text-emerald-400">{result.optimized.kpis.compliant_wells}/4</span>
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                <div className="text-[11px] uppercase text-slate-400">Additional RO Energy Saved</div>
                <div className="mt-1 text-lg font-bold text-emerald-300 tabular-nums">
                  {result.deltas.ro_energy_saved_delta_kwh_day >= 0 ? "+" : ""}
                  {result.deltas.ro_energy_saved_delta_kwh_day.toLocaleString()} kWh/d
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                <div className="text-[11px] uppercase text-slate-400">Additional CO₂ Avoided</div>
                <div className="mt-1 text-lg font-bold text-emerald-300 tabular-nums">
                  {result.deltas.co2_avoided_delta_kg_day >= 0 ? "+" : ""}
                  {result.deltas.co2_avoided_delta_kg_day.toLocaleString()} kg/d
                </div>
              </div>
            </div>

            {/* Comparative Bar Chart */}
            <div className="h-[250px] rounded-xl border border-slate-800 bg-slate-950/70 p-2">
              <PlotlyChart
                data={barData}
                layout={{
                  barmode: "group",
                  paper_bgcolor: "rgba(0,0,0,0)",
                  plot_bgcolor: "rgba(0,0,0,0)",
                  margin: { l: 50, r: 16, t: 24, b: 36 },
                  yaxis: {
                    title: { text: "Flow Rate (m³/day)", font: { color: "#94a3b8", size: 11 } },
                    tickfont: { color: "#94a3b8", size: 10 },
                    gridcolor: "rgba(148,163,184,0.12)",
                  },
                  xaxis: { tickfont: { color: "#cbd5e1", size: 11 } },
                  legend: { orientation: "h", y: 1.15, font: { color: "#cbd5e1", size: 11 } },
                }}
                config={{ responsive: true, displayModeBar: false }}
                useResizeHandler
                style={{ width: "100%", height: "100%" }}
              />
            </div>

            {/* Comparative Well Table */}
            <div className="overflow-x-auto rounded-xl border border-slate-800">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950 text-slate-400">
                  <tr>
                    <th className="px-3 py-2">Well</th>
                    <th className="px-3 py-2">Baseline Q (m³/d)</th>
                    <th className="px-3 py-2">Baseline TDS</th>
                    <th className="px-3 py-2">AI Optimized Q (m³/d)</th>
                    <th className="px-3 py-2">Optimized TDS</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80 bg-slate-900/50 tabular-nums">
                  {result.optimized.kpis.wells.map((optWell, idx) => {
                    const baseWell = result.baseline.kpis.wells[idx];
                    return (
                      <tr key={optWell.well_id}>
                        <td className="px-3 py-2 font-semibold text-slate-200">{optWell.well_id}</td>
                        <td className="px-3 py-2 text-slate-400">{baseWell.q_m3_day.toLocaleString()}</td>
                        <td
                          className={`px-3 py-2 font-medium ${
                            baseWell.bis_acceptable ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {baseWell.tds_mg_l.toLocaleString()} mg/L ({baseWell.bis_status})
                        </td>
                        <td className="px-3 py-2 font-semibold text-cyan-300">
                          {optWell.q_m3_day.toLocaleString()}
                        </td>
                        <td
                          className={`px-3 py-2 font-medium ${
                            optWell.bis_acceptable ? "text-emerald-400" : "text-amber-400"
                          }`}
                        >
                          {optWell.tds_mg_l.toLocaleString()} mg/L ({optWell.bis_status})
                        </td>
                      </tr>
                    );
                  })}
                  <tr className="bg-slate-950/50">
                    <td className="px-3 py-2 font-semibold text-cyan-300">MAR Barrier</td>
                    <td className="px-3 py-2 text-slate-400">
                      {result.baseline.schedule.Q_MAR.toLocaleString()}
                    </td>
                    <td className="px-3 py-2 text-slate-500">Freshwater injection</td>
                    <td className="px-3 py-2 font-semibold text-cyan-300">
                      {result.optimized.schedule.Q_MAR.toLocaleString()}
                    </td>
                    <td className="px-3 py-2 text-cyan-400">Hydraulic mound</td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div className="flex flex-wrap justify-end gap-3 pt-2">
              <button
                type="button"
                onClick={handleDownloadCsv}
                className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-4 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20"
              >
                <Download className="h-4 w-4" />
                Export Operator CSV
              </button>
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg border border-slate-700 px-4 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
              >
                Close
              </button>
              <button
                type="button"
                onClick={() => onApplySchedule(result.optimized.schedule, result)}
                className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
              >
                <CheckCircle2 className="h-4 w-4" />
                Apply Optimized Schedule to Twin
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
