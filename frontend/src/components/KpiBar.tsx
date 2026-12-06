import { Activity, Droplets, Leaf, ShieldCheck, Waves } from "lucide-react";
import type { AquiferKPIs } from "../types";

interface KpiBarProps {
  kpis: AquiferKPIs | null;
}

export default function KpiBar({ kpis }: KpiBarProps) {
  const xToe = kpis ? kpis.x_toe_m : 0;
  const compliant = kpis ? kpis.compliant_wells : 0;
  const totalWells = kpis ? kpis.total_wells : 4;
  const safeYield = kpis ? kpis.safe_yield_m3_day : 0;
  const roSaved = kpis ? kpis.ro_energy_saved_kwh_day : 0;
  const co2Saved = kpis ? kpis.co2_avoided_kg_day : 0;
  const pumpingKwh = kpis ? kpis.pumping_kwh_day : 0;
  const peopleServed = kpis?.people_served_safe ?? Math.round((safeYield * 1000) / 135);
  const annualInrLakhs = kpis?.annual_ro_cost_saved_inr_lakhs ?? Number(((roSaved * 8.5 * 365) / 100000).toFixed(2));
  const annualCo2Tonnes = kpis?.annual_co2_avoided_tonnes ?? Number(((co2Saved * 365) / 1000).toFixed(1));

  const toeStatusColor =
    xToe < 500
      ? "text-emerald-400"
      : xToe < 1100
        ? "text-amber-400"
        : "text-rose-400";

  const complianceColor =
    compliant === 4
      ? "text-emerald-400"
      : compliant >= 2
        ? "text-amber-400"
        : "text-rose-400";

  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
      <div className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-4 backdrop-blur">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
          <span>Wedge Toe Penetration (X_toe)</span>
          <Waves className="h-4 w-4 text-cyan-400" />
        </div>
        <div className={`mt-2 flex items-baseline gap-2 text-2xl font-bold tabular-nums ${toeStatusColor}`}>
          <span>{kpis ? `${xToe.toFixed(1)} m` : "--"}</span>
          <span className="text-xs font-normal text-slate-400">/ 2000 m inland</span>
        </div>
        <p className="mt-1 text-xs text-slate-500">
          Ghyben-Herzberg interface toe at H = 50 m
        </p>
      </div>

      <div className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-4 backdrop-blur">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
          <span>BIS IS 10500 Compliance</span>
          <ShieldCheck className="h-4 w-4 text-emerald-400" />
        </div>
        <div className={`mt-2 flex items-baseline gap-2 text-2xl font-bold tabular-nums ${complianceColor}`}>
          <span>{kpis ? `${compliant} / ${totalWells}` : "--"}</span>
          <span className="text-xs font-normal text-slate-400">wells &lt; 500 mg/L</span>
        </div>
        <p className="mt-1 text-xs text-slate-500">
          Acceptable potable limit (2000 mg/L permissible)
        </p>
      </div>

      <div className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-4 backdrop-blur">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
          <span>Net Safe Yield</span>
          <Droplets className="h-4 w-4 text-sky-400" />
        </div>
        <div className="mt-2 flex items-baseline gap-2 text-2xl font-bold tabular-nums text-sky-300">
          <span>{kpis ? `${safeYield.toLocaleString()} m³/d` : "--"}</span>
          <span className="text-xs font-normal text-slate-400">
            of {kpis ? kpis.total_extraction_m3_day.toLocaleString() : "--"} m³/d
          </span>
        </div>
        <p className="mt-1 flex items-center gap-1 text-xs text-slate-500">
          <Activity className="h-3 w-3 text-slate-400" />
          {kpis ? `~${peopleServed.toLocaleString()} citizens served (135 LPCD) • ${pumpingKwh.toFixed(0)} kWh/d pump` : "--"}
        </p>
      </div>

      <div className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-4 backdrop-blur">
        <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
          <span>Avoided RO Energy &amp; CO₂</span>
          <Leaf className="h-4 w-4 text-emerald-400" />
        </div>
        <div className="mt-2 flex items-baseline gap-2 text-2xl font-bold tabular-nums text-emerald-300">
          <span>{kpis ? `${roSaved.toLocaleString()} kWh/d` : "--"}</span>
        </div>
        <p className="mt-1 text-xs text-emerald-400/80 tabular-nums">
          {kpis ? `₹${annualInrLakhs.toFixed(1)}L/yr saved • ${annualCo2Tonnes.toLocaleString()} t CO₂/yr avoided` : "--"}
        </p>
      </div>
    </div>
  );
}
