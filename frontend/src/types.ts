export interface AquiferParams {
  K: number;
  R: number;
  slr: number;
  Q1: number;
  Q2: number;
  Q3: number;
  Q4: number;
  Q_MAR: number;
}

export interface PresetItem {
  id: string;
  name: string;
  short_label: string;
  description: string;
  params: AquiferParams;
}

export interface WellStatus {
  well_id: string;
  x_m: number;
  z_screen_m: number;
  q_m3_day: number;
  tds_mg_l: number;
  bis_status: "Acceptable" | "Permissible" | "Breach";
  bis_acceptable: boolean;
  cone_rise_m?: number;
  clearance_m?: number;
  upconing_critical?: boolean;
}

export interface AquiferKPIs {
  x_toe_m: number;
  compliant_wells: number;
  total_wells: number;
  total_extraction_m3_day: number;
  safe_yield_m3_day: number;
  mar_injection_m3_day: number;
  pumping_kwh_day: number;
  ro_energy_saved_kwh_day: number;
  co2_avoided_kg_day: number;
  people_served_safe?: number;
  annual_ro_cost_saved_inr_lakhs?: number;
  annual_ro_cost_saved_usd?: number;
  annual_co2_avoided_tonnes?: number;
  wells: WellStatus[];
}

export interface HealthResponse {
  status: string;
  model: string;
  metrics: {
    val_r2_grid_log10: number;
    val_r2_wells_log10: number;
    val_r2_toe: number;
    inference_latency_ms: number;
  };
}

export interface VerifyPhysicsResponse {
  pinn_latency_ms: number;
  physics_latency_ms: number;
  pinn_x_toe_m: number;
  physics_x_toe_m: number;
  toe_abs_err_m: number;
  well_tds_mae_mg_l: number;
  grid_log10_rmse: number;
  bis_agreement: string;
  wells: Array<{
    well_id: string;
    pinn_tds_mg_l: number;
    physics_tds_mg_l: number;
    pinn_status: string;
    physics_status: string;
  }>;
}

export interface ContourLine {
  x: number[];
  z: number[];
}

export interface PredictResponse {
  params: AquiferParams;
  latency_ms: number;
  x_coords: number[];
  z_coords: number[];
  tds_grid: number[][];
  contours: {
    bis_acceptable_500: ContourLine;
    bis_permissible_2000: ContourLine;
  };
  mar_well: {
    x_m: number;
    z_m: number;
    q_m3_day: number;
  };
  kpis: AquiferKPIs;
}

export interface ScheduleDict {
  Q1: number;
  Q2: number;
  Q3: number;
  Q4: number;
  Q_MAR: number;
}

export interface OptimizeResponse {
  feasible: boolean;
  message: string;
  optimization_time_ms: number;
  demand_m3_day: number;
  baseline: {
    schedule: ScheduleDict;
    kpis: AquiferKPIs;
  };
  optimized: {
    schedule: ScheduleDict;
    kpis: AquiferKPIs;
  };
  deltas: {
    ro_energy_saved_delta_kwh_day: number;
    co2_avoided_delta_kg_day: number;
    pumping_kwh_delta: number;
    x_toe_shift_m: number;
    safe_yield_gain_m3_day: number;
  };
  optimized_prediction: PredictResponse;
}

export interface AssimilateECRequest extends AquiferParams {
  piezometer_id: string;
  x_m: number;
  z_m: number;
  ec_us_cm: number;
  K_prior: number;
  notes: string;
}

export interface AssimilateECResponse {
  log_id: number;
  created_at: string;
  piezometer_id: string;
  x_m: number;
  z_m: number;
  ec_us_cm: number;
  tds_observed_mg_l: number;
  k_prior: number;
  k_calibrated: number;
  k_delta: number;
  tds_pred_before_mg_l: number;
  tds_pred_after_mg_l: number;
  updated_prediction: PredictResponse;
}

export interface FieldLogEntry {
  id: number;
  created_at: string;
  piezometer_id: string;
  x_m: number;
  z_m: number;
  ec_us_cm: number;
  tds_observed_mg_l: number;
  k_prior: number;
  k_calibrated: number;
  tds_pred_before_mg_l: number;
  tds_pred_after_mg_l: number;
  notes: string;
}
