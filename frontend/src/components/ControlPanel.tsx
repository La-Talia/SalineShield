import { Sliders, Sparkles } from "lucide-react";
import type { AquiferParams, PresetItem } from "../types";

interface ControlPanelProps {
  params: AquiferParams;
  presets: PresetItem[];
  activePresetId: string | null;
  onChangeParam: (key: keyof AquiferParams, value: number) => void;
  onSelectPreset: (preset: PresetItem) => void;
  onOpenOptimize: () => void;
}

interface SliderSpec {
  key: keyof AquiferParams;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  accent?: string;
}

const ENV_SLIDERS: SliderSpec[] = [
  { key: "K", label: "Hydraulic Conductivity (K)", unit: "m/day", min: 5, max: 50, step: 0.5 },
  { key: "R", label: "Inland Recharge (R)", unit: "mm/yr", min: 50, max: 450, step: 5 },
  { key: "slr", label: "Sea-Level Rise (Δz_slr)", unit: "m", min: 0, max: 0.8, step: 0.01 },
];

const WELL_SLIDERS: SliderSpec[] = [
  { key: "Q1", label: "Well 1 Pumping (x=450m)", unit: "m³/d", min: 0, max: 2500, step: 25 },
  { key: "Q2", label: "Well 2 Pumping (x=750m)", unit: "m³/d", min: 0, max: 2500, step: 25 },
  { key: "Q3", label: "Well 3 Pumping (x=1100m)", unit: "m³/d", min: 0, max: 2500, step: 25 },
  { key: "Q4", label: "Well 4 Pumping (x=1450m)", unit: "m³/d", min: 0, max: 2500, step: 25 },
  {
    key: "Q_MAR",
    label: "MAR Freshwater Barrier (x=300m)",
    unit: "m³/d",
    min: 0,
    max: 2000,
    step: 25,
    accent: "text-cyan-300",
  },
];

export default function ControlPanel({
  params,
  presets,
  activePresetId,
  onChangeParam,
  onSelectPreset,
  onOpenOptimize,
}: ControlPanelProps) {
  return (
    <div className="flex flex-col gap-4 rounded-xl border border-slate-800/80 bg-slate-900/70 p-4 backdrop-blur">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Sliders className="h-4 w-4 text-cyan-400" />
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            Aquifer &amp; Wellfield Controls
          </h2>
        </div>
      </div>

      {/* Presets */}
      <div>
        <p className="mb-2 text-xs font-medium text-slate-400">Scenario Presets</p>
        <div className="grid grid-cols-1 gap-2">
          {presets.map((preset) => {
            const isActive = activePresetId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => onSelectPreset(preset)}
                className={`rounded-lg border px-3 py-2 text-left transition ${
                  isActive
                    ? "border-cyan-400/70 bg-cyan-500/15 text-cyan-200 shadow-sm shadow-cyan-500/10"
                    : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700 hover:bg-slate-800/60"
                }`}
              >
                <div className="text-xs font-semibold">{preset.short_label}</div>
                <div className="mt-0.5 line-clamp-2 text-[11px] text-slate-400">
                  {preset.description}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* AI Optimize CTA */}
      <button
        type="button"
        onClick={onOpenOptimize}
        className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-emerald-500 px-4 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 active:scale-[0.99]"
      >
        <Sparkles className="h-4 w-4" />
        AI Optimize Safe Yield &amp; MAR
      </button>

      {/* Hydrogeology & Climate Sliders */}
      <div className="space-y-3 border-t border-slate-800/80 pt-3">
        <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
          Hydrogeology &amp; Sea-Level Boundary
        </p>
        {ENV_SLIDERS.map((s) => (
          <div key={s.key}>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="text-slate-300">{s.label}</span>
              <span className="font-mono font-semibold text-cyan-300 tabular-nums">
                {s.key === "slr" ? params[s.key].toFixed(2) : params[s.key].toFixed(1)} {s.unit}
              </span>
            </div>
            <input
              type="range"
              min={s.min}
              max={s.max}
              step={s.step}
              value={params[s.key]}
              onChange={(e) => onChangeParam(s.key, parseFloat(e.target.value))}
              className="scientific-slider w-full"
            />
          </div>
        ))}
      </div>

      {/* Wellfield Pumping & MAR Sliders */}
      <div className="space-y-3 border-t border-slate-800/80 pt-3">
        <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
          Wellfield Extraction &amp; MAR Barrier
        </p>
        {WELL_SLIDERS.map((s) => (
          <div key={s.key}>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className={s.accent ?? "text-slate-300"}>{s.label}</span>
              <span className="font-mono font-semibold text-slate-200 tabular-nums">
                {Math.round(params[s.key]).toLocaleString()} {s.unit}
              </span>
            </div>
            <input
              type="range"
              min={s.min}
              max={s.max}
              step={s.step}
              value={params[s.key]}
              onChange={(e) => onChangeParam(s.key, parseFloat(e.target.value))}
              className="scientific-slider w-full"
            />
          </div>
        ))}
      </div>
    </div>
  );
}
