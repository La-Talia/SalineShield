import type {
  AquiferParams,
  AssimilateECRequest,
  AssimilateECResponse,
  FieldLogEntry,
  HealthResponse,
  OptimizeResponse,
  PredictResponse,
  PresetItem,
  VerifyPhysicsResponse,
} from "./types";

const API_BASE = import.meta.env.VITE_API_BASE || "";

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API error (${res.status}): ${text}`);
  }
  return (await res.json()) as T;
}

export async function fetchPresets(): Promise<PresetItem[]> {
  const data = await requestJson<{ presets: PresetItem[] }>("/api/presets");
  return data.presets;
}

export async function fetchPrediction(
  params: AquiferParams,
  signal?: AbortSignal
): Promise<PredictResponse> {
  return requestJson<PredictResponse>("/api/predict", {
    method: "POST",
    body: JSON.stringify(params),
    signal,
  });
}

export async function runOptimization(payload: {
  K: number;
  R: number;
  slr: number;
  Q_demand: number;
  baseline_schedule: number[];
}): Promise<OptimizeResponse> {
  return requestJson<OptimizeResponse>("/api/optimize", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function assimilateFieldEC(
  payload: AssimilateECRequest
): Promise<AssimilateECResponse> {
  return requestJson<AssimilateECResponse>("/api/assimilate-ec", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function fetchFieldLogs(): Promise<FieldLogEntry[]> {
  const data = await requestJson<{ logs: FieldLogEntry[] }>("/api/logs");
  return data.logs;
}

export async function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export async function verifyPhysics(
  params: AquiferParams
): Promise<VerifyPhysicsResponse> {
  return requestJson<VerifyPhysicsResponse>("/api/verify-physics", {
    method: "POST",
    body: JSON.stringify(params),
  });
}
