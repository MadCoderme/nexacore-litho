export interface BomLineItem {
  subsystem: string;
  description: string;
  unit_cost_usd: number;
  qty: number;
  total_usd: number;
}

export interface MachineProfile {
  preset_id: string;
  display_name: string;
  tier: string;
  description: string;
  wavelength_nm: number;
  source_type: string;
  bandwidth_nm: number;
  source_power_mw: number;
  na_image: number;
  demagnification: number;
  optics_architecture: string;
  baseline_rms_wfe_nm: number;
  working_distance_mm: number;
  wafer_fov_um: number;
  optical_throughput_pct: number;
  flare_pct: number;
  modulator_type: string;
  dmd_pixel_um: number;
  dmd_max_rate_khz: number;
  enable_os3l: boolean;
  oblique_k: number;
  enable_dual_dmd_smo: boolean;
  default_source_mode: string;
  sigma_in: number;
  sigma_out: number;
  scan_speed_mm_s: number;
  wafer_size_mm: number;
  bridge_material: string;
  gantry_material: string;
  base_material: string;
  has_isolators: boolean;
  isolator_freq_hz: number;
  has_coldplates: boolean;
  has_remote_laser: boolean;
  autofocus_mode: string;
  has_ulpa_amc: boolean;
  amc_nh3_ppb: number;
  delta_t_k: number;
  abbe_offset_mm: number;
  stage_tracking_1s_nm: number;
  align_centroid_1s_nm: number;
  fiducial_cal_1s_nm: number;
  option_c_baseline_mm: number;
  cad_footprint_mm: number[];
  target_cd_nm_label: string;
  target_apps: string;
}

export interface MachineEntry {
  profile: MachineProfile;
  bom_total_usd: number;
  bom_items: BomLineItem[];
  min_dense_cd_nm: number;
  min_iso_cd_nm: number;
  theoretical_dof_nm: number;
  write_time_min_cm2: number;
  native_pixel_nm: number;
  virtual_grid_nm: number;
  preview_url: string;
  tagline: string;
  capabilities: string[];
  use_cases: string[];
  recommended: boolean;
  cad_summary?: {
    total_mass_kg: number;
    bounding_box_mm: number[];
    total_clashes: number;
    min_ray_margin_mm: number;
  } | null;
}

export interface CadPartMeta {
  node_name: string;
  name: string;
  subsystem: string;
  material: string;
  role: 'wafer' | 'dmd' | 'hood' | 'optic_glass' | 'optic_mirror' | 'option_c' | 'stage_moving' | 'structure';
  is_metal_housing: boolean;
  mass_kg: number;
  cg_mm: [number, number, number];
  exploded_offset_mm: [number, number, number];
}

export interface CadClashRow {
  part_name: string;
  subsystem: string;
  clash_count: number;
  min_ray_margin_mm: number;
  status: string;
}

export interface CadMetadata {
  preset_id: string;
  display_name: string;
  wavelength_nm: number;
  na_image: number;
  demagnification: number;
  wafer_radius_mm: number;
  wafer_center_mm: [number, number, number];
  dmd_center_mm: [number, number, number];
  option_c_center_mm: [number, number, number] | null;
  min_z_mm: number;
  max_z_mm: number;
  bounding_box_mm: [number, number, number];
  center_mm: [number, number, number];
  system_cg_mm: [number, number, number];
  total_mass_kg: number;
  total_clashes: number;
  min_ray_margin_mm: number;
  gate_statuses: Record<string, string>;
  parts: CadPartMeta[];
  ray_polylines_mm: number[][][];
  clash_rows: CadClashRow[];
}

export interface BuiltinDesignItem {
  name: string;
  window_width_um: number;
  recommended_min_cd_nm: number;
  recommended_source_mode: string;
  notes: string;
  thumbnail_png: string;
}

export interface UploadInspectResult {
  kind: 'gds' | 'svg' | 'raster';
  filename: string;
  cell_names?: string[];
  default_cell?: string;
  layers_by_cell?: Record<string, [number, number][]>;
  bbox_um_by_cell?: Record<string, [number, number, number, number]>;
  estimated_min_cd_nm?: number;
}

export interface PrintabilityResponse {
  audit_id: string;
  summary: {
    machine_id: string;
    machine_name: string;
    design_name: string;
    verdict: string;
    verdict_status: 'PASS' | 'MARGINAL' | 'FAIL';
    source_mode_used: string;
    raw_epe_nm: number;
    epe_gate_nm: number;
    target_fg_count: number;
    target_hole_count: number;
    raw_fg_count: number;
    raw_hole_count: number;
    raw_topology_status: string;
    post_dilt_epe_nm: number | null;
    post_dilt_epe_nm_str: string;
    dilt_topology_str: string;
    aerial_contrast: number;
    barc_reflectivity_pct: number;
    swing_ratio_pct: number;
    rayleigh_cutoff_pitch_nm: number;
  };
  design: {
    name: string;
    source_kind: string;
    window_width_um: number;
    pixel_size_nm: number;
    recommended_min_cd_nm: number;
    recommended_source_mode: string;
    notes: string;
  };
  gate_statuses: Record<string, 'PASS' | 'MARGINAL' | 'FAIL'>;
  barc_thickness_used_nm: number;
  barc_curve: { thickness_nm: number[]; reflectivity_pct: number[] } | null;
  loss_history: number[];
  images: {
    target_mask_png: string;
    raw_aerial_png: string;
    raw_sem_png: string;
    dilt_mask_png: string | null;
    dilt_sem_png: string | null;
  };
}

export interface CompareRow {
  'Preset ID': string;
  Machine: string;
  'BOM ($)': string;
  'Wavelength (nm)': number;
  NA: number;
  'Resolution Limit (nm)': number;
  'Raw EPE (nm)': number;
  'Active EPE (nm)': number;
  Topology: string;
  Contrast: number;
  Verdict: string;
  Status: 'PASS' | 'MARGINAL' | 'FAIL';
}

export interface StopResponse {
  summary: {
    scenario_name: string;
    post_wfe_nm: number;
    gate_wfe: string;
    post_strehl: number;
    gate_strehl: string;
    f1_hz: number;
    rms_vibration_nm: number;
    lens_barrel_dt_k: number;
    option_c_drift_raw_nm: number;
    option_c_drift_eff_nm: number;
    residual_defocus_corner_nm: number;
    overlay_3s_nm: number;
    overlay_node_compat: string;
    gate_overlay: string;
    nom_design_epe_nm: number;
    post_design_epe_nm: number;
    post_design_fg: number;
    post_design_holes: number;
    post_design_topology: string;
    gate_design: string;
    all_gates_pass: boolean;
  };
  nom_wfe_nm: number;
  nom_strehl: number;
  bridge_material: string;
  coldplates_on: boolean;
  isolators_on: boolean;
  remote_laser_on: boolean;
  autofocus_mode: string;
  overlay_breakdown: { name: string; pct: number }[];
  images: {
    nom_sem_png: string;
    post_sem_png: string;
  };
  notes: string;
}

export type CameraPreset = 'overview' | 'side' | 'back' | 'wafer' | 'optics' | 'dmd';
