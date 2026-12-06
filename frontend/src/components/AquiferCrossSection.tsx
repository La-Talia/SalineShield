import { AlertTriangle, CheckCircle2, Cpu, FlaskConical, Loader2, ShieldAlert, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { verifyPhysics } from "../api";
import type { PredictResponse, VerifyPhysicsResponse } from "../types";
import PlotlyChart from "./PlotlyChart";

interface AquiferCrossSectionProps {
  prediction: PredictResponse | null;
  loading: boolean;
}

const LOG10_MIN = Math.log10(180);
const LOG10_MAX = Math.log10(35000);

export default function AquiferCrossSection({
  prediction,
  loading,
}: AquiferCrossSectionProps) {
  const [verifying, setVerifying] = useState(false);
  const [parity, setParity] = useState<VerifyPhysicsResponse | null>(null);

  useEffect(() => {
    setParity(null);
  }, [prediction?.params]);

  async function handleVerifyPhysics() {
    if (!prediction) return;
    setVerifying(true);
    try {
      const res = await verifyPhysics(prediction.params);
      setParity(res);
    } finally {
      setVerifying(false);
    }
  }
  const plotData = useMemo(() => {
    if (!prediction) return [];

    const logGrid = prediction.tds_grid.map((row) =>
      row.map((v) => Math.log10(Math.max(v, 180)))
    );

    const heatmapTrace: Record<string, unknown> = {
      type: "heatmap",
      x: prediction.x_coords,
      y: prediction.z_coords,
      z: logGrid,
      customdata: prediction.tds_grid,
      zmin: LOG10_MIN,
      zmax: LOG10_MAX,
      zsmooth: "best",
      colorscale: [
        [0.0, "#082f49"],   // 180 mg/L: deep fresh ocean blue
        [0.19, "#0369a1"],  // ~500 mg/L: freshwater blue
        [0.45, "#0d9488"],  // ~2000 mg/L: brackish transition teal
        [0.72, "#f59e0b"],  // ~10,000 mg/L: saline amber
        [1.0, "#be123c"],   // 35,000 mg/L: seawater crimson
      ],
      colorbar: {
        title: { text: "TDS (mg/L)", font: { color: "#cbd5e1", size: 11 } },
        tickvals: [
          Math.log10(180),
          Math.log10(500),
          Math.log10(2000),
          Math.log10(10000),
          Math.log10(35000),
        ],
        ticktext: ["180", "500", "2k", "10k", "35k"],
        tickfont: { color: "#94a3b8", size: 10 },
        thickness: 14,
        len: 0.88,
      },
      hovertemplate:
        "Distance: %{x:.0f} m<br>Depth: %{y:.1f} m<br><b>TDS: %{customdata:,.0f} mg/L</b><extra></extra>",
    };

    const contour500: Record<string, unknown> = {
      type: "scatter",
      mode: "lines",
      name: "BIS Acceptable (500 mg/L)",
      x: prediction.contours.bis_acceptable_500.x,
      y: prediction.contours.bis_acceptable_500.z,
      line: { color: "#38bdf8", width: 2.5, dash: "dash" },
      hoverinfo: "skip",
    };

    const contour2000: Record<string, unknown> = {
      type: "scatter",
      mode: "lines",
      name: "BIS Permissible (2000 mg/L)",
      x: prediction.contours.bis_permissible_2000.x,
      y: prediction.contours.bis_permissible_2000.z,
      line: { color: "#fbbf24", width: 2.2, dash: "dot" },
      hoverinfo: "skip",
    };

    // Well casing vertical traces + well screen markers
    const wellTraces: Array<Record<string, unknown>> = [];
    for (const w of prediction.kpis.wells) {
      wellTraces.push({
        type: "scatter",
        mode: "lines",
        showlegend: false,
        x: [w.x_m, w.x_m],
        y: [0, w.z_screen_m],
        line: { color: "#cbd5e1", width: 2 },
        hoverinfo: "skip",
      });
    }

    const screenColors = prediction.kpis.wells.map((w) =>
      w.bis_status === "Acceptable"
        ? "#10b981"
        : w.bis_status === "Permissible"
          ? "#f59e0b"
          : "#f43f5e"
    );

    const wellMarkers: Record<string, unknown> = {
      type: "scatter",
      mode: "markers+text",
      name: "Municipal Wells (W1–W4)",
      x: prediction.kpis.wells.map((w) => w.x_m),
      y: prediction.kpis.wells.map((w) => w.z_screen_m),
      text: prediction.kpis.wells.map(
        (w) => `${w.well_id}: ${Math.round(w.tds_mg_l)} mg/L`
      ),
      textposition: "top center",
      textfont: { color: "#f8fafc", size: 11 },
      marker: {
        size: 12,
        color: screenColors,
        symbol: "square",
        line: { color: "#0f172a", width: 2 },
      },
      customdata: prediction.kpis.wells.map((w) => [
        w.well_id,
        w.q_m3_day,
        w.tds_mg_l,
        w.bis_status,
      ]),
      hovertemplate:
        "<b>%{customdata[0]}</b> (x=%{x}m, z=%{y}m)<br>" +
        "Rate: %{customdata[1]:,.0f} m³/d<br>" +
        "TDS: <b>%{customdata[2]:,.1f} mg/L</b> (%{customdata[3]})<extra></extra>",
    };

    const marCasing: Record<string, unknown> = {
      type: "scatter",
      mode: "lines",
      showlegend: false,
      x: [prediction.mar_well.x_m, prediction.mar_well.x_m],
      y: [0, prediction.mar_well.z_m],
      line: { color: "#22d3ee", width: 2.2, dash: "solid" },
      hoverinfo: "skip",
    };

    const marMarker: Record<string, unknown> = {
      type: "scatter",
      mode: "markers+text",
      name: "MAR Barrier Well",
      x: [prediction.mar_well.x_m],
      y: [prediction.mar_well.z_m],
      text: [`MAR (${Math.round(prediction.mar_well.q_m3_day)} m³/d)`],
      textposition: "top right",
      textfont: { color: "#67e8f9", size: 11 },
      marker: {
        size: 13,
        color: "#06b6d4",
        symbol: "triangle-down",
        line: { color: "#083344", width: 2 },
      },
      hovertemplate:
        "<b>MAR Injection Barrier</b><br>x=300 m, z=25 m<br>" +
        `Rate: ${prediction.mar_well.q_m3_day.toLocaleString()} m³/day<extra></extra>`,
    };

    // Wedge toe marker at z = 50 m
    const toeMarker: Record<string, unknown> = {
      type: "scatter",
      mode: "markers+text",
      name: "Wedge Toe (X_toe)",
      x: [prediction.kpis.x_toe_m],
      y: [49.2],
      text: [`Toe ${prediction.kpis.x_toe_m.toFixed(0)}m`],
      textposition: "top center",
      textfont: { color: "#fda4af", size: 11 },
      marker: {
        size: 11,
        color: "#fb7185",
        symbol: "diamond",
        line: { color: "#0f172a", width: 1.5 },
      },
      hovertemplate: `Wedge Toe Penetration: <b>${prediction.kpis.x_toe_m.toFixed(1)} m</b><extra></extra>`,
    };

    return [
      heatmapTrace,
      contour500,
      contour2000,
      ...wellTraces,
      marCasing,
      wellMarkers,
      marMarker,
      toeMarker,
    ];
  }, [prediction]);

  const layout = useMemo(
    () => ({
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#020617",
      margin: { l: 54, r: 22, t: 22, b: 48 },
      xaxis: {
        title: { text: "Distance Inland from Coastline x (m)", font: { color: "#94a3b8", size: 12 } },
        range: [0, 2000],
        tickfont: { color: "#94a3b8", size: 11 },
        gridcolor: "rgba(148, 163, 184, 0.12)",
        zeroline: false,
      },
      yaxis: {
        title: { text: "Depth Below Sea Level z (m)", font: { color: "#94a3b8", size: 12 } },
        range: [50, 0], // Inverted y-axis: 0 m sea level at top, 50 m bedrock at bottom
        tickfont: { color: "#94a3b8", size: 11 },
        gridcolor: "rgba(148, 163, 184, 0.12)",
        zeroline: false,
      },
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.02,
        xanchor: "left",
        x: 0,
        font: { color: "#cbd5e1", size: 11 },
        bgcolor: "rgba(15, 23, 42, 0.7)",
      },
      autosize: true,
    }),
    []
  );

  return (
    <div className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-4 backdrop-blur">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-100 sm:text-lg">
            2D Coastal Aquifer Salinity Cross-Section (40 × 100 Grid)
          </h2>
          <p className="text-xs text-slate-400">
            Coastline seawater boundary at x = 0 m • MAR barrier at x = 300 m • Extraction wells W1–W4
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!prediction || verifying}
            onClick={() => void handleVerifyPhysics()}
            className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300 transition hover:bg-emerald-500/20 disabled:opacity-50"
          >
            {verifying ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <FlaskConical className="h-3.5 w-3.5" />
            )}
            Verify vs. Exact Physics
          </button>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-300 tabular-nums">
            <Cpu className="h-3.5 w-3.5" />
            PINN Surrogate •{" "}
            {loading ? "updating..." : prediction ? `${prediction.latency_ms.toFixed(1)} ms` : "--"}
          </span>
        </div>
      </div>

      {parity && (
        <div className="mb-3 rounded-xl border border-emerald-500/30 bg-emerald-950/30 p-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-3 text-emerald-200 tabular-nums">
              <span className="font-semibold text-emerald-300">
                PINN vs. Exact Solver Parity
              </span>
              <span>
                Toe: {parity.pinn_x_toe_m}m vs {parity.physics_x_toe_m}m (Δ {parity.toe_abs_err_m}m)
              </span>
              <span>Grid log₁₀ RMSE: {parity.grid_log10_rmse}</span>
              <span>BIS Agreement: {parity.bis_agreement}</span>
            </div>
            <button
              type="button"
              onClick={() => setParity(null)}
              className="text-slate-400 hover:text-slate-200"
              aria-label="Close physics parity panel"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}

      <div className="relative h-[340px] w-full sm:h-[420px]">
        {prediction ? (
          <PlotlyChart
            data={plotData}
            layout={layout}
            config={{ responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] }}
            useResizeHandler
            style={{ width: "100%", height: "100%" }}
          />
        ) : (
          <div className="flex h-full items-center justify-center text-sm text-slate-400">
            Loading 2D PINN aquifer state...
          </div>
        )}
      </div>

      {/* Per-Well Regulatory & Bear-Dagan Upconing Strip */}
      {prediction && (
        <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
          {prediction.kpis.wells.map((w) => {
            const badgeStyle =
              w.bis_status === "Acceptable"
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : w.bis_status === "Permissible"
                  ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
                  : "border-rose-500/40 bg-rose-500/15 text-rose-300";

            return (
              <div
                key={w.well_id}
                className="rounded-lg border border-slate-800 bg-slate-950/70 p-3"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-200">
                    {w.well_id}{" "}
                    <span className="font-normal text-slate-500">
                      ({w.x_m}m, z={w.z_screen_m}m)
                    </span>
                  </span>
                  <span
                    className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${badgeStyle}`}
                  >
                    {w.bis_status === "Acceptable" ? (
                      <CheckCircle2 className="h-3 w-3" />
                    ) : w.bis_status === "Permissible" ? (
                      <AlertTriangle className="h-3 w-3" />
                    ) : (
                      <ShieldAlert className="h-3 w-3" />
                    )}
                    {w.bis_status}
                  </span>
                </div>
                <div className="mt-2 flex items-baseline justify-between">
                  <span className="text-lg font-bold text-slate-100 tabular-nums">
                    {w.tds_mg_l.toLocaleString()} <span className="text-xs font-normal text-slate-400">mg/L</span>
                  </span>
                  <span className="text-xs text-cyan-300 tabular-nums">
                    {w.q_m3_day.toLocaleString()} m³/d
                  </span>
                </div>
                {w.cone_rise_m !== undefined && w.clearance_m !== undefined && (
                  <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-500 tabular-nums">
                    <span>Upconing Δz: {w.cone_rise_m.toFixed(1)}m / d={w.clearance_m.toFixed(1)}m</span>
                    {w.upconing_critical && (
                      <span className="font-semibold text-rose-400">CRITICAL</span>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
