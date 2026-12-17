"""Experiment 12: Closed-Loop STOP (Structural-Thermal-Optical Performance) Simulator.

Couples 3D structural FEA (Exp 10: gravity 6-DOF + random vibration RMS) and
3D thermal soak FEA (Exp 11: thermal 6-DOF + Corning 7980 dn/dT + Option-C drift)
directly into Phase 1's Optiland Catadioptric prescription, VectorAbbeEngine +
vibration MTF blur + Exp 7B DILT 130 nm 6T SRAM resist model, and Exp 8B
multi-layer 3-sigma overlay budget.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from b2_sim.common.config import get_project_root, load_yaml_config
from b2_sim.common.materials import get_material
from b2_sim.common.plotting import (
    GateStatus,
    evaluate_gate_max,
    evaluate_gate_min,
    synthesize_sem_image,
)
from b2_sim.exp01_freeform_optics.evaluator import evaluate_optic
from b2_sim.exp01_freeform_optics.topologies import (
    Corning7980Material,
    LensElementParams,
    MirrorSurfaceParams,
    OpticalSystemParams,
    build_off_axis_system,
    lens_surface_indices,
    mirror_surface_indices,
)
from b2_sim.exp03_vector_aerial.engine import (
    VectorAbbeEngine,
    build_source_pupil,
    evaluate_fringe_zernike_map,
)
from b2_sim.exp04_oblique_scanner.scanner import compute_topological_counts
from b2_sim.exp07_mechatronics_dilt.mechatronics import load_exp07_config
from b2_sim.exp07_mechatronics_dilt.resist_dilt import (
    _mean_epe_nm,
    krf_car_resist_torch,
    run_dilt_7b,
)
from b2_sim.exp08_barc_overlay.barc_tmm import load_exp08_config
from b2_sim.exp08_barc_overlay.overlay_budget import run_overlay_budget_8b

AutofocusMode = Literal["3-Axis (Z, Rx, Ry)", "1-Axis (Z Only)", "Off"]
FloorClass = Literal["VC-C", "VC-A", "Noisy"]

STATION_NAMES: tuple[str, ...] = (
    "L1_L4_Barrel",
    "M1",
    "M2",
    "DMD",
    "Wafer",
    "OptionC_Pod",
)

DOF_KEYS: tuple[str, ...] = (
    "dx_nm",
    "dy_nm",
    "dz_nm",
    "rx_urad",
    "ry_urad",
    "rz_urad",
)


class ThermoOpticCorning7980Material(Corning7980Material):
    """Corning 7980 UV Fused Silica with thermo-optic index shift dn = (dn/dT) * dT."""

    def __init__(self, delta_n: float = 0.0) -> None:
        super().__init__()
        self.delta_n = float(delta_n)

    def _calculate_n(self, wavelength):
        return super()._calculate_n(wavelength) + self.delta_n


class Exp12Config(BaseModel):
    preset_name: str = Field(
        default="B2 Recommended (Invar-36 + Coldplates + Isolators + 3-Axis AF)"
    )
    bridge_material: str = Field(default="Invar-36")
    coldplates_on: bool = Field(default=True)
    remote_laser_on: bool = Field(default=True)
    isolators_on: bool = Field(default=True)
    autofocus_mode: AutofocusMode = Field(default="3-Axis (Z, Rx, Ry)")
    fiducial_recal_on: bool = Field(default=True)
    fiducial_recal_interval_min: float = Field(default=30.0, ge=5.0, le=240.0)
    soak_time_hr: float = Field(default=4.0, ge=0.0, le=8.0)
    floor_class: FloorClass = Field(default="VC-C")
    gravity_scale: float = Field(default=1.0, ge=0.0, le=5.0)
    vibration_scale: float = Field(default=1.0, ge=0.0, le=5.0)
    thermal_scale: float = Field(default=1.0, ge=0.0, le=5.0)
    use_saved_fea_artifacts: bool = Field(default=True)
    sram_grid_size: int = Field(default=128, ge=64, le=256)
    sram_pixel_size_nm: float = Field(default=8.0, ge=4.0, le=16.0)
    dilt_iterations: int = Field(default=80, ge=5, le=120)
    wfe_gate_nm: float = Field(default=14.8, gt=5.0)
    strehl_gate: float = Field(default=0.88, gt=0.5, lt=1.0)
    overlay_3s_gate_nm: float = Field(default=30.0, gt=5.0)
    sram_epe_gate_nm: float = Field(default=10.0, gt=1.0)


HARDWARE_PRESETS: dict[str, dict[str, Any]] = {
    "B2 Recommended (Invar-36 + Coldplates + Isolators + 3-Axis AF)": {
        "bridge_material": "Invar-36",
        "coldplates_on": True,
        "remote_laser_on": True,
        "isolators_on": True,
        "autofocus_mode": "3-Axis (Z, Rx, Ry)",
        "fiducial_recal_on": True,
        "fiducial_recal_interval_min": 30.0,
        "soak_time_hr": 4.0,
        "floor_class": "VC-C",
    },
    "Budget Aluminum + No Coldplates": {
        "bridge_material": "Al-6061",
        "coldplates_on": False,
        "remote_laser_on": False,
        "isolators_on": True,
        "autofocus_mode": "3-Axis (Z, Rx, Ry)",
        "fiducial_recal_on": False,
        "fiducial_recal_interval_min": 240.0,
        "soak_time_hr": 4.0,
        "floor_class": "VC-C",
    },
    "Isolators Disabled (Noisy Floor)": {
        "bridge_material": "Invar-36",
        "coldplates_on": True,
        "remote_laser_on": True,
        "isolators_on": False,
        "autofocus_mode": "3-Axis (Z, Rx, Ry)",
        "fiducial_recal_on": True,
        "fiducial_recal_interval_min": 30.0,
        "soak_time_hr": 4.0,
        "floor_class": "Noisy",
    },
    "1-Axis Z Autofocus Only": {
        "bridge_material": "Invar-36",
        "coldplates_on": True,
        "remote_laser_on": True,
        "isolators_on": True,
        "autofocus_mode": "1-Axis (Z Only)",
        "fiducial_recal_on": True,
        "fiducial_recal_interval_min": 30.0,
        "soak_time_hr": 4.0,
        "floor_class": "VC-C",
    },
}


def get_preset_config(preset_name: str) -> Exp12Config:
    """Return an Exp12Config populated with one of the 4 hardware presets."""
    overrides = HARDWARE_PRESETS.get(preset_name, {})
    return Exp12Config(preset_name=preset_name, **overrides)


def load_exp12_config(path: Path | None = None) -> Exp12Config:
    cfg_path = path or (get_project_root() / "configs" / "exp12_stop_coupled.yaml")
    if cfg_path.exists():
        return Exp12Config(**load_yaml_config(cfg_path))
    return Exp12Config()


def _zero_6dof_map() -> dict[str, dict[str, float]]:
    return {st: {k: 0.0 for k in DOF_KEYS} for st in STATION_NAMES}


@dataclass
class StopSimulationResult:
    # Nominal Phase 1 metrics
    nom_max_wfe_nm: float
    nom_mean_wfe_nm: float
    nom_min_strehl: float
    nom_telecentricity_deg: float
    nom_distortion_nm: float
    nom_overlay_3s_nm: float
    nom_sram_epe_nm: float
    nom_sram_fg_count: int
    nom_sram_hole_count: int
    nom_sram_topology_label: str

    # Post-STOP metrics
    post_max_wfe_nm: float
    post_mean_wfe_nm: float
    post_min_strehl: float
    post_telecentricity_deg: float
    post_distortion_nm: float
    post_overlay_3s_nm: float
    post_overlay_p997_nm: float
    post_overlay_node_compat: str
    post_sram_epe_nm: float
    post_sram_fg_count: int
    post_sram_hole_count: int
    post_sram_topology_label: str

    # Applied physical perturbations & active compensation telemetry
    rms_vibration_nm: float
    lens_barrel_dt_k: float
    corning_7980_dn: float
    option_c_drift_raw_nm: float
    option_c_drift_effective_nm: float
    residual_defocus_center_nm: float
    residual_defocus_corner_nm: float
    effective_relative_6dof: dict[str, dict[str, float]]
    fea_source_note: str

    # 2D Maps & Curves for Page 12 Visuals
    pupil_grid_xy: np.ndarray
    nom_opd_map_nm: np.ndarray
    post_opd_map_nm: np.ndarray
    bossung_defocus_nm: np.ndarray
    bossung_cd_nom_nm: np.ndarray
    bossung_cd_post_nm: np.ndarray
    sram_target_mask: np.ndarray
    nom_sram_resist: np.ndarray
    post_sram_resist: np.ndarray
    nom_sram_sem: np.ndarray
    post_sram_sem: np.ndarray

    # Error Budget Breakdown (Gravity vs Vibration vs Thermal 6-DOF vs Thermo-Optic dn/dT vs Tilt/AF)
    budget_categories: list[str]
    budget_wfe_impact_nm: np.ndarray
    budget_wfe_pct: np.ndarray
    budget_overlay_impact_nm: np.ndarray
    budget_overlay_pct: np.ndarray

    # Gates
    gate_statuses: dict[str, GateStatus] = field(default_factory=dict)
    all_gates_pass: bool = False


def _load_nominal_prescription() -> tuple[OpticalSystemParams, float]:
    p_path = get_project_root() / "artifacts" / "exp01_best_prescription.json"
    if not p_path.exists():
        raise FileNotFoundError(f"Missing Phase 1 optical prescription: {p_path}")
    raw = json.loads(p_path.read_text(encoding="utf-8"))
    lenses = [LensElementParams(**l) for l in raw.get("lenses", [])]
    mirrors = [
        MirrorSurfaceParams(
            radius_mm=m["radius_mm"],
            conic=m["conic"],
            distance_after_mm=m["distance_after_mm"],
            fold_angle_deg=m["fold_angle_deg"],
            norm_radius_mm=m["norm_radius_mm"],
            poly_coeffs=np.asarray(m["poly_coeffs"], dtype=float),
            oap_role="none",
        )
        for m in raw["mirrors"]
    ]
    params = OpticalSystemParams(
        topology=raw.get("topology", "Catadioptric"),
        basis=raw.get("basis", "Zernike"),
        max_poly_order=int(raw.get("max_poly_order", 8)),
        na_image=float(raw.get("na_image", 0.65)),
        demagnification=float(raw.get("demagnification", 50.0)),
        field_size_um=float(raw.get("field_size_um", 200.0)),
        d_obj_mm=float(raw.get("d_obj_mm", 12.4647)),
        mirrors=mirrors,
        lenses=lenses,
        stop_mirror_index=int(raw.get("stop_mirror_index", 1)),
        dmd_tilt_deg=float(raw.get("dmd_tilt_deg", 4.205)),
        use_oap_m1=False,
        intermediate_dummy_after_mirror=0,
    )
    wl_nm = float(raw.get("wavelength_nm", 266.0))
    return params, wl_nm


@lru_cache(maxsize=2)
def _get_nominal_optical_eval_cached(prescription_mtime_ns: int) -> dict[str, Any]:
    """Cache exact nominal Phase 1 Optiland evaluation (13.01 nm WFE / 0.9099 Strehl)."""
    del prescription_mtime_ns
    p0, wl_nm = _load_nominal_prescription()
    sys0 = build_off_axis_system(p0, wavelength_nm=wl_nm)
    ev0 = evaluate_optic(sys0, p0, wavelength_nm=wl_nm, field_grid_n=3, num_rings=6)
    worst_idx = int(np.argmax([fr.rms_wfe_nm for fr in ev0.field_results]))
    center_idx = 4 if len(ev0.field_results) >= 9 else 0
    return {
        "max_rms_wfe_nm": float(ev0.max_rms_wfe_nm),
        "mean_rms_wfe_nm": float(ev0.mean_rms_wfe_nm),
        "min_strehl": float(ev0.min_strehl),
        "max_telecentricity_deg": float(ev0.max_telecentricity_deg),
        "max_distortion_nm": float(ev0.max_distortion_nm),
        "worst_field_idx": worst_idx,
        "center_z4_nm": float(ev0.field_results[center_idx].zernike_coeffs_waves[3] * wl_nm),
        "worst_zernike_waves": np.asarray(ev0.field_results[worst_idx].zernike_coeffs_waves, dtype=np.float64),
        "center_zernike_waves": np.asarray(ev0.field_results[center_idx].zernike_coeffs_waves, dtype=np.float64),
        "field_rms_nm": np.array([fr.rms_wfe_nm for fr in ev0.field_results], dtype=np.float64),
        "field_zernikes": [np.asarray(fr.zernike_coeffs_waves, dtype=np.float64) for fr in ev0.field_results],
        "wavelength_nm": wl_nm,
    }


@lru_cache(maxsize=4)
def _get_nominal_dilt_sram_cached(grid_size: int, pixel_size_nm: float, dilt_iters: int) -> dict[str, Any]:
    """Cache Phase 1 DILT-optimized 130 nm 6T SRAM Bitcell mask so Page 12 stress tests are instant."""
    cfg7 = load_exp07_config()
    cfg7.layout_name = "130 nm 6T SRAM Bitcell"
    cfg7.dilt_iterations = int(dilt_iters)
    res = run_dilt_7b(cfg7, grid_size=grid_size, pixel_size_nm=pixel_size_nm, use_exp01_pupil=True)
    return {
        "target_mask": res.target_mask,
        "dilt_mask": res.dilt_mask,
        "nom_resist": res.dilt_resist_nom,
        "nom_epe_nm": float(res.post_dilt_epe_nm),
        "nom_fg_count": int(res.dilt_fg_count),
        "nom_hole_count": int(res.dilt_hole_count),
        "target_fg_count": int(res.target_fg_count),
        "target_hole_count": int(res.target_hole_count),
        "nom_topo_label": str(res.topology_status_label),
        "source_mode": str(res.source_mode_used),
    }


def _load_or_compute_fea_inputs(
    config: Exp12Config,
    structural_override: dict[str, Any] | None = None,
    thermal_override: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Load structural (Exp 10) & thermal (Exp 11) 6-DOF payloads, with live FEA or physics scaling."""
    artifacts_dir = get_project_root() / "artifacts"
    notes: list[str] = []

    # 1. Structural FEA (Exp 10)
    struct_data: dict[str, Any]
    if structural_override is not None:
        struct_data = structural_override
        notes.append("Structural: direct override")
    else:
        exp10_path = artifacts_dir / "exp10_structural_6dof.json"
        loaded_exp10 = None
        if config.use_saved_fea_artifacts and exp10_path.exists():
            try:
                loaded_exp10 = json.loads(exp10_path.read_text(encoding="utf-8"))
            except Exception:
                loaded_exp10 = None

        mat_cur = get_material(config.bridge_material)
        mat_ref = get_material("Invar-36")
        stiffness_ratio = mat_ref.youngs_modulus_gpa / max(10.0, mat_cur.youngs_modulus_gpa)
        floor_mult = {"VC-C": 1.0, "VC-A": 2.4, "Noisy": 6.5}[config.floor_class]
        iso_mult = 1.0 if config.isolators_on else 12.0

        # Check if saved Exp 10 artifact matches current structural knobs
        c10 = loaded_exp10.get("config", {}) if loaded_exp10 is not None else {}
        c10_floor = str(c10.get("floor_class", "VC-A"))
        floor_matches = (
            (config.floor_class == "VC-C" and ("VC-C" in c10_floor or "VC-A" in c10_floor))
            or (config.floor_class == "VC-A" and "VC-A" in c10_floor)
            or (config.floor_class == "Noisy" and "Noisy" in c10_floor)
        )
        artifact_matches = (
            loaded_exp10 is not None
            and str(c10.get("gantry_material", "Invar-36")).lower() == config.bridge_material.lower()
            and (not bool(c10.get("bypass_isolators", False))) == bool(config.isolators_on)
            and floor_matches
        )

        if artifact_matches and loaded_exp10 is not None:
            struct_data = loaded_exp10
            notes.append("Structural: Exp 10 FEA artifact")
        else:
            base_g6 = (
                loaded_exp10.get("gravity_6dof")
                if (loaded_exp10 is not None and "gravity_6dof" in loaded_exp10)
                else {
                    "L1_L4_Barrel": {"dx_nm": 0.0, "dy_nm": 42.0, "dz_nm": -680.0, "rx_urad": 14.5, "ry_urad": 0.8, "rz_urad": 0.0},
                    "M1": {"dx_nm": 0.0, "dy_nm": 48.0, "dz_nm": -710.0, "rx_urad": 16.2, "ry_urad": 0.9, "rz_urad": 0.0},
                    "M2": {"dx_nm": 0.0, "dy_nm": 55.0, "dz_nm": -745.0, "rx_urad": 18.0, "ry_urad": 1.0, "rz_urad": 0.0},
                    "DMD": {"dx_nm": 0.0, "dy_nm": 65.0, "dz_nm": -790.0, "rx_urad": 20.5, "ry_urad": 1.1, "rz_urad": 0.0},
                    "Wafer": {"dx_nm": 0.0, "dy_nm": 12.0, "dz_nm": -420.0, "rx_urad": 3.5, "ry_urad": 0.4, "rz_urad": 0.0},
                    "OptionC_Pod": {"dx_nm": 0.0, "dy_nm": 52.0, "dz_nm": -720.0, "rx_urad": 17.5, "ry_urad": 0.9, "rz_urad": 0.0},
                }
            )
            base_vib = float(loaded_exp10.get("rms_vibration_nm", 2.8)) if loaded_exp10 is not None else 2.8
            # When pneumatic isolators are disabled, direct floor-to-stage coupling injects severe broadband jitter
            unisolated_floor_nm = {"VC-C": 12.0, "VC-A": 26.0, "Noisy": 62.0}[config.floor_class]
            if config.isolators_on:
                eff_vib = base_vib * floor_mult * np.sqrt(stiffness_ratio)
            else:
                eff_vib = float(np.hypot(base_vib * floor_mult * iso_mult, unisolated_floor_nm * np.sqrt(stiffness_ratio)))
            scaled_g6: dict[str, dict[str, float]] = {}
            for st in STATION_NAMES:
                src = base_g6.get(st, {})
                scaled_g6[st] = {k: float(src.get(k, 0.0)) * stiffness_ratio for k in DOF_KEYS}
            struct_data = {
                "gravity_6dof": scaled_g6,
                "rms_vibration_nm": eff_vib,
            }
            notes.append(
                "Structural: scaled from Exp 10 FEA" if loaded_exp10 is not None else "Structural: analytical B2 model"
            )

    # 2. Thermal FEA (Exp 11)
    therm_data: dict[str, Any]
    if thermal_override is not None:
        therm_data = thermal_override
        notes.append("Thermal: direct override")
    else:
        exp11_path = artifacts_dir / "exp11_thermal_6dof.json"
        loaded_exp11 = None
        if config.use_saved_fea_artifacts and exp11_path.exists():
            try:
                loaded_exp11 = json.loads(exp11_path.read_text(encoding="utf-8"))
            except Exception:
                loaded_exp11 = None

        mat_cur = get_material(config.bridge_material)
        mat_ref = get_material("Invar-36")
        cte_ratio = mat_cur.cte_ppm_per_k / max(0.05, mat_ref.cte_ppm_per_k)
        # Thermal rise multiplier when coldplates or remote laser chiller are disabled
        heat_mult = 1.0
        if not config.coldplates_on:
            heat_mult *= 3.8
        if not config.remote_laser_on:
            heat_mult *= 2.4
        # Transient soak curve (exponential approach with ~1.4 hr time constant, normalized to 4.0 hr)
        tau_hr = 1.4
        soak_frac = (1.0 - np.exp(-float(config.soak_time_hr) / tau_hr)) / (1.0 - np.exp(-4.0 / tau_hr))

        artifact_matches_11 = (
            loaded_exp11 is not None
            and str(loaded_exp11.get("bridge_material", "Invar-36")).lower() == config.bridge_material.lower()
            and bool(loaded_exp11.get("coldplates_enabled", loaded_exp11.get("coldplates_on", True))) == bool(config.coldplates_on)
            and bool(loaded_exp11.get("remote_chilled_laser", loaded_exp11.get("remote_laser_on", True))) == bool(config.remote_laser_on)
            and abs(float(loaded_exp11.get("soak_time_hr", 4.0)) - float(config.soak_time_hr)) < 0.05
        )

        if artifact_matches_11 and loaded_exp11 is not None:
            therm_data = loaded_exp11
            notes.append("Thermal: Exp 11 FEA artifact")
        else:
            base_t6 = (
                loaded_exp11.get("thermal_6dof")
                if (loaded_exp11 is not None and "thermal_6dof" in loaded_exp11)
                else {
                    "L1_L4_Barrel": {"dx_nm": 12.0, "dy_nm": 38.0, "dz_nm": 85.0, "rx_urad": 1.8, "ry_urad": 0.4, "rz_urad": 0.0},
                    "M1": {"dx_nm": 14.0, "dy_nm": 45.0, "dz_nm": 105.0, "rx_urad": 2.2, "ry_urad": 0.5, "rz_urad": 0.0},
                    "M2": {"dx_nm": 18.0, "dy_nm": 58.0, "dz_nm": 125.0, "rx_urad": 2.8, "ry_urad": 0.6, "rz_urad": 0.0},
                    "DMD": {"dx_nm": 22.0, "dy_nm": 75.0, "dz_nm": 155.0, "rx_urad": 3.5, "ry_urad": 0.7, "rz_urad": 0.0},
                    "Wafer": {"dx_nm": 8.0, "dy_nm": 24.0, "dz_nm": 42.0, "rx_urad": 0.6, "ry_urad": 0.2, "rz_urad": 0.0},
                    "OptionC_Pod": {"dx_nm": 10.0, "dy_nm": 44.0, "dz_nm": 90.0, "rx_urad": 1.9, "ry_urad": 0.4, "rz_urad": 0.0},
                }
            )
            base_dt_lens = float(loaded_exp11.get("lens_barrel_dt_k", 0.14)) if loaded_exp11 is not None else 0.14
            base_optc = float(loaded_exp11.get("option_c_drift_nm", 4.8)) if loaded_exp11 is not None else 4.8
            dn_dt = get_material("Corning-7980").dn_dt_per_k

            dt_lens = base_dt_lens * heat_mult * soak_frac
            optc_drift = base_optc * cte_ratio * heat_mult * soak_frac
            scaled_t6: dict[str, dict[str, float]] = {}
            for st in STATION_NAMES:
                src = base_t6.get(st, {})
                # Expansion scales with CTE ratio * heat_mult * soak_frac
                m_scale = cte_ratio * heat_mult * soak_frac
                scaled_t6[st] = {k: float(src.get(k, 0.0)) * m_scale for k in DOF_KEYS}
            therm_data = {
                "thermal_6dof": scaled_t6,
                "lens_barrel_dt_k": float(dt_lens),
                "corning_7980_dn": float(dn_dt * dt_lens),
                "option_c_drift_nm": float(optc_drift),
            }
            notes.append(
                "Thermal: scaled from Exp 11 FEA" if loaded_exp11 is not None else "Thermal: analytical B2 model"
            )

    return struct_data, therm_data, " | ".join(notes)


def _apply_stop_perturbations_to_optiland(
    p0: OpticalSystemParams,
    wl_nm: float,
    rel_6dof: dict[str, dict[str, float]],
    corning_dn: float,
    wafer_z_comp_nm: float,
) -> tuple[Any, dict[str, Any]]:
    """Build perturbed Optiland Catadioptric system and evaluate across all 9 fields.

    Keeps Surface 1 (L1_front) on global +z entry axis so ObjectHeightField ray aiming
    never raises UnsupportedParaxialGeometryError.
    """
    sys = build_off_axis_system(p0, wavelength_nm=wl_nm)
    l_pairs = lens_surface_indices(p0)
    l_surfs = [si for pair in l_pairs for si in pair]
    l_surfs_tilt = l_surfs[1:] if len(l_surfs) > 1 else l_surfs
    m_surfs = mirror_surface_indices(p0)

    # 1. Corning 7980 thermo-optic refractive index shift dn = (dn/dT) * dT_lens
    if abs(corning_dn) > 1e-12:
        thermo_mat = ThermoOpticCorning7980Material(delta_n=corning_dn)
        for sf_i, _ in l_pairs:
            sys.surfaces[sf_i].material_post = thermo_mat

    def _shift_surfaces(surf_indices: list[int], dof: dict[str, float], apply_xy_tilt: bool = True) -> None:
        dx_mm = float(np.clip(dof.get("dx_nm", 0.0) * 1e-6, -0.5, 0.5))
        dy_mm = float(np.clip(dof.get("dy_nm", 0.0) * 1e-6, -0.5, 0.5))
        dz_mm = float(np.clip(dof.get("dz_nm", 0.0) * 1e-6, -0.5, 0.5))
        rx_rad = float(np.clip(dof.get("rx_urad", 0.0) * 1e-6, -0.01, 0.01))
        ry_rad = float(np.clip(dof.get("ry_urad", 0.0) * 1e-6, -0.01, 0.01))
        rz_rad = float(np.clip(dof.get("rz_urad", 0.0) * 1e-6, -0.01, 0.01))
        for si in surf_indices:
            cs = sys.surfaces[si].geometry.cs
            cs.z = float(cs.z) + dz_mm
            if apply_xy_tilt:
                cs.x = float(cs.x) + dx_mm
                cs.y = float(cs.y) + dy_mm
                cs.rx = float(cs.rx) + rx_rad
                cs.ry = float(cs.ry) + ry_rad
                cs.rz = float(cs.rz) + rz_rad

    # 2. Apply relative 6-DOF perturbations (L1_L4 internal tilt on L2-L4, M1, M2, DMD)
    l_dof = rel_6dof.get("L1_L4_Barrel", {})
    if any(abs(float(l_dof.get(k, 0.0))) > 1e-12 for k in DOF_KEYS):
        _shift_surfaces(l_surfs, {"dz_nm": l_dof.get("dz_nm", 0.0)}, apply_xy_tilt=False)
        _shift_surfaces(l_surfs_tilt, {**l_dof, "dz_nm": 0.0}, apply_xy_tilt=True)

    m1_dof = rel_6dof.get("M1", {})
    if any(abs(float(m1_dof.get(k, 0.0))) > 1e-12 for k in DOF_KEYS):
        _shift_surfaces([m_surfs[0]], m1_dof, apply_xy_tilt=True)

    m2_dof = rel_6dof.get("M2", {})
    if any(abs(float(m2_dof.get(k, 0.0))) > 1e-12 for k in DOF_KEYS):
        _shift_surfaces([m_surfs[1]], m2_dof, apply_xy_tilt=True)

    dmd_dof = rel_6dof.get("DMD", {})
    if any(abs(float(dmd_dof.get(k, 0.0))) > 1e-12 for k in DOF_KEYS):
        _shift_surfaces([len(sys.surfaces) - 1], dmd_dof, apply_xy_tilt=True)

    # 3. Apply net wafer Z shift (uncompensated wafer-to-column Z + active piezo Z compensation)
    if abs(wafer_z_comp_nm) > 1e-9:
        dz_w_mm = float(np.clip(wafer_z_comp_nm * 1e-6, -0.5, 0.5))
        sys.surfaces[0].geometry.cs.z = float(sys.surfaces[0].geometry.cs.z) + dz_w_mm

    ev = evaluate_optic(sys, p0, wavelength_nm=wl_nm, field_grid_n=3, num_rings=6)
    worst_idx = int(np.argmax([fr.rms_wfe_nm for fr in ev.field_results])) if ev.field_results else 0
    center_idx = 4 if len(ev.field_results) >= 9 else 0
    info = {
        "max_rms_wfe_nm": float(ev.max_rms_wfe_nm),
        "mean_rms_wfe_nm": float(ev.mean_rms_wfe_nm),
        "min_strehl": float(ev.min_strehl),
        "max_telecentricity_deg": float(ev.max_telecentricity_deg),
        "max_distortion_nm": float(ev.max_distortion_nm),
        "worst_field_idx": worst_idx,
        "center_z4_nm": float(ev.field_results[center_idx].zernike_coeffs_waves[3] * wl_nm) if ev.field_results else 0.0,
        "worst_zernike_waves": (
            np.asarray(ev.field_results[worst_idx].zernike_coeffs_waves, dtype=np.float64)
            if ev.field_results
            else np.zeros(37, dtype=np.float64)
        ),
        "center_zernike_waves": (
            np.asarray(ev.field_results[center_idx].zernike_coeffs_waves, dtype=np.float64)
            if ev.field_results
            else np.zeros(37, dtype=np.float64)
        ),
        "field_rms_nm": np.array([fr.rms_wfe_nm for fr in ev.field_results], dtype=np.float64),
    }
    return sys, info


def _apply_vibration_mtf(aerial_np: np.ndarray, pixel_size_nm: float, sigma_vib_nm: float) -> np.ndarray:
    """Convolve 2D aerial intensity with Gaussian vibration blur MTF exp(-2*pi^2*f^2*sigma_vib^2)."""
    if sigma_vib_nm <= 1e-9:
        return aerial_np.copy()
    n = aerial_np.shape[0]
    freqs = np.fft.fftfreq(n, d=pixel_size_nm)
    fx, fy = np.meshgrid(freqs, freqs)
    mtf = np.exp(-2.0 * (np.pi * float(sigma_vib_nm)) ** 2 * (fx**2 + fy**2))
    blurred = np.fft.ifft2(np.fft.fft2(aerial_np) * mtf).real
    return np.clip(blurred, 0.0, None)


def _compute_fast_bossung_curve(
    zernike_waves: np.ndarray,
    sigma_vib_nm: float,
    extra_defocus_nm: float = 0.0,
    target_cd_nm: float = 140.0,
    wavelength_nm: float = 266.0,
    na_image: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast 1D dense L/S Bossung CD(defocus) curve for Nominal vs Post-STOP comparison."""
    grid_n = 128
    px_nm = 5.0
    pitch_nm = 2.0 * target_cd_nm
    x = np.arange(grid_n) * px_nm
    line_1d = ((x % pitch_nm) < target_cd_nm).astype(np.float64)
    mask_2d = np.tile(line_1d[None, :], (grid_n, 1))

    engine = VectorAbbeEngine(wavelength_nm=wavelength_nm, na_image=na_image, pixel_size_nm=px_nm, grid_size=grid_n)
    sx, sy, w_s, _ = build_source_pupil("X-Dipole", sigma_in=0.55, sigma_out=0.88, opening_angle_deg=35.0, n_grid=9)
    mask_t = torch.tensor(mask_2d, dtype=torch.float32, device=engine.device)

    defocus_arr = np.linspace(-350.0, 350.0, 15)
    cds = np.zeros_like(defocus_arr)

    # Calibrate nominal threshold at defocus = 0 so CD(0) ~ target_cd_nm on nominal pupil
    with torch.no_grad():
        a0 = engine.compute_aerial_image_torch(
            mask_t, sx, sy, w_s, defocus_nm=0.0, polarization="Unpolarized", imaging_model="Vector",
            zernike_coeffs_waves=zernike_waves,
        ).cpu().numpy()
    prof0 = a0[grid_n // 2, :]
    thresh = float(0.5 * (np.max(prof0) + np.min(prof0)))
    thresh = float(np.clip(thresh, 0.25, 0.45))

    for i, dz in enumerate(defocus_arr):
        with torch.no_grad():
            a_img = engine.compute_aerial_image_torch(
                mask_t, sx, sy, w_s, defocus_nm=float(dz + extra_defocus_nm),
                polarization="Unpolarized", imaging_model="Vector",
                zernike_coeffs_waves=zernike_waves,
            ).cpu().numpy()
        a_vib = _apply_vibration_mtf(a_img, pixel_size_nm=px_nm, sigma_vib_nm=sigma_vib_nm)
        prof = a_vib[grid_n // 2, :]
        # Duty cycle fraction above threshold * pitch = measured CD
        frac = float(np.mean(prof >= thresh))
        cds[i] = frac * pitch_nm
    return defocus_arr, cds


def _compute_corner_defocus_wfe_nm(
    base_zernike_waves: np.ndarray,
    extra_defocus_nm: float,
    wavelength_nm: float = 266.0,
    na_image: float = 0.65,
) -> tuple[float, float, np.ndarray]:
    """Add exact high-NA spherical defocus OPD to a 37-term Fringe Zernike pupil and compute RMS WFE & Strehl."""
    z_out = np.asarray(base_zernike_waves, dtype=np.float64).copy()
    if abs(extra_defocus_nm) > 1e-9:
        # High-NA defocus Z4 coefficient in waves: dW_pv = dz * (1 - sqrt(1 - NA^2)), Z4_fringe = dW_pv / 2
        opd_pv_nm = float(extra_defocus_nm) * (1.0 - float(np.sqrt(1.0 - na_image**2)))
        z_out[3] += (0.5 * opd_pv_nm) / wavelength_nm
    ax = np.linspace(-1.0, 1.0, 65)
    rx, ry = np.meshgrid(ax, ax)
    inside = (rx * rx + ry * ry) <= 1.0
    w_map = evaluate_fringe_zernike_map(rx, ry, z_out)
    w_in = w_map[inside]
    A = np.column_stack([np.ones_like(w_in), rx[inside], ry[inside]])
    ptt, *_ = np.linalg.lstsq(A, w_in, rcond=None)
    rms_waves = float(np.sqrt(np.mean((w_in - A @ ptt) ** 2)))
    rms_nm = rms_waves * wavelength_nm
    strehl = float(np.exp(-(2.0 * np.pi * rms_waves) ** 2))
    return rms_nm, strehl, z_out


def run_exp12(
    config: Exp12Config | None = None,
    structural_override: dict[str, Any] | None = None,
    thermal_override: dict[str, Any] | None = None,
    seed: int = 42,
) -> StopSimulationResult:
    """Execute full closed-loop STOP simulation coupling Exps 10 & 11 into Optiland, VectorAbbe, DILT & Overlay."""
    cfg = config or load_exp12_config()
    p0, wl_nm = _load_nominal_prescription()
    p_path = get_project_root() / "artifacts" / "exp01_best_prescription.json"
    mtime_ns = p_path.stat().st_mtime_ns if p_path.exists() else 0
    nom_opt = _get_nominal_optical_eval_cached(mtime_ns)

    # 1. Load or compute structural (Exp 10) & thermal (Exp 11) inputs
    struct_data, therm_data, fea_note = _load_or_compute_fea_inputs(
        cfg, structural_override=structural_override, thermal_override=thermal_override
    )

    g_scale = float(cfg.gravity_scale)
    v_scale = float(cfg.vibration_scale)
    t_scale = float(cfg.thermal_scale) * (1.0 if cfg.soak_time_hr > 0.0 else 0.0)
    is_zero_perturbation = (g_scale == 0.0 and v_scale == 0.0 and t_scale == 0.0)

    raw_g6 = struct_data.get("gravity_6dof", _zero_6dof_map())
    raw_t6 = therm_data.get("thermal_6dof", _zero_6dof_map())
    rms_vib_nm = float(struct_data.get("rms_vibration_nm", 0.0)) * v_scale
    dt_lens_k = float(therm_data.get("lens_barrel_dt_k", 0.0)) * t_scale
    dn_lens = float(therm_data.get("corning_7980_dn", 0.0)) * t_scale
    optc_drift_raw_nm = float(therm_data.get("option_c_drift_nm", 0.0)) * t_scale

    # 2. Compute relative 6-DOF elastic deflections referenced to the L1_L4 optical column datum
    #    (removes rigid-body pneumatic-isolator drop so only real elastic misalignments deform optics)
    #    Factory M2 hexapod alignment (Exp 6) zeroes ~90% of static 1g assembly sag; 10% residual remains.
    g_residual_frac = 0.10
    ref_g = raw_g6.get("L1_L4_Barrel", {k: 0.0 for k in DOF_KEYS})
    ref_t = raw_t6.get("L1_L4_Barrel", {k: 0.0 for k in DOF_KEYS})

    rel_6dof: dict[str, dict[str, float]] = {}
    for st in STATION_NAMES:
        sg = raw_g6.get(st, {})
        st_t = raw_t6.get(st, {})
        rel_6dof[st] = {}
        for k in DOF_KEYS:
            dg = (float(sg.get(k, 0.0)) - float(ref_g.get(k, 0.0))) * g_scale * g_residual_frac
            dt = (float(st_t.get(k, 0.0)) - float(ref_t.get(k, 0.0))) * t_scale
            rel_6dof[st][k] = dg + dt

    # 3. Active Compensation Loops: 3-Axis Piezo Autofocus (Z, Rx, Ry) & Option-C Fiducial Recalibration
    wafer_rel = rel_6dof["Wafer"]
    raw_wafer_dz_nm = wafer_rel["dz_nm"]
    raw_wafer_rx_urad = wafer_rel["rx_urad"]
    raw_wafer_ry_urad = wafer_rel["ry_urad"]

    # Periodic Option-C fiducial recalibration resets accumulated thermal lateral drift & UV best-focus Z4 drift
    if cfg.fiducial_recal_on and cfg.soak_time_hr > 0.0 and t_scale > 0.0:
        recal_frac = min(1.0, float(cfg.fiducial_recal_interval_min) / max(1.0, float(cfg.soak_time_hr) * 60.0))
        optc_drift_eff_nm = optc_drift_raw_nm * recal_frac
    else:
        recal_frac = 1.0
        optc_drift_eff_nm = optc_drift_raw_nm

    # Thermo-optic dn/dT shifts UV best focus by ~451.6 nm per K (measured on Optiland: 112.9 nm per 0.25 K)
    uv_dn_focus_shift_nm = 451.6 * dt_lens_k
    # When periodic UV fiducial recalibration + Z-AF is active, UV focus is re-zeroed every recal_interval_min
    if cfg.autofocus_mode in ("3-Axis (Z, Rx, Ry)", "1-Axis (Z Only)"):
        # Piezo Z compensates physical wafer-to-column dz down to Exp 7A dynamic residual (~1.0 nm when active)
        af_dyn_res_nm = 0.0 if is_zero_perturbation else 1.0
        if cfg.fiducial_recal_on:
            # Periodic fiducial check also updates UV focus offset, leaving only recal_frac of dn/dT focus drift
            z_comp_for_dn_nm = +(1.0 - recal_frac) * uv_dn_focus_shift_nm
            residual_defocus_center_nm = af_dyn_res_nm + recal_frac * uv_dn_focus_shift_nm
        else:
            # Off-axis 650 nm AF sees physical height only, NOT 266 nm Corning 7980 dn/dT focus shift!
            z_comp_for_dn_nm = 0.0
            residual_defocus_center_nm = af_dyn_res_nm + uv_dn_focus_shift_nm
        # Net Optiland Surface 0 Z shift = z_comp_for_dn_nm + af_dyn_res_nm
        wafer_z_shift_optiland_nm = z_comp_for_dn_nm + af_dyn_res_nm
    else:
        # Autofocus OFF: full wafer-to-column dz + full dn/dT focus shift hits the wafer!
        wafer_z_shift_optiland_nm = raw_wafer_dz_nm
        residual_defocus_center_nm = raw_wafer_dz_nm + uv_dn_focus_shift_nm

    # Wafer field tilt (Rx, Ry) across +/-100 um FOV corner:
    # Includes Exp 7A realistic wafer/chuck wedge tilt (1.2 mrad = 1200 urad) when not zero-perturbation
    half_fov_um = p0.field_size_um / 2.0  # 100 um
    wafer_wedge_urad = 0.0 if is_zero_perturbation else 1200.0
    if cfg.autofocus_mode == "3-Axis (Z, Rx, Ry)":
        # 3-Axis piezo levels wafer tilt down to < 5 urad residual (< 0.5 nm across 100 um)
        res_tilt_rx_urad = 0.0 if is_zero_perturbation else 2.5
        res_tilt_ry_urad = 0.0 if is_zero_perturbation else 2.5
    else:
        # 1-Axis Z Only or AF Off: wafer wedge + structural/thermal tilt is UNCOMPENSATED!
        res_tilt_rx_urad = wafer_wedge_urad + abs(raw_wafer_rx_urad)
        res_tilt_ry_urad = 0.5 * wafer_wedge_urad + abs(raw_wafer_ry_urad)

    # Corner-field defocus from uncompensated tilt: dz_tilt = half_fov_um * (rx + ry) [um * urad = pm -> *1e-3 = nm]
    corner_tilt_defocus_nm = half_fov_um * (res_tilt_rx_urad + res_tilt_ry_urad) * 1e-3
    residual_defocus_corner_nm = residual_defocus_center_nm + corner_tilt_defocus_nm

    # 4. Trace Perturbed Optiland System (EXACT Zero-Perturbation Identity when scales == 0!)
    if is_zero_perturbation:
        post_opt = nom_opt
        post_max_wfe_nm = nom_opt["max_rms_wfe_nm"]
        post_mean_wfe_nm = nom_opt["mean_rms_wfe_nm"]
        post_min_strehl = nom_opt["min_strehl"]
        post_tel_deg = nom_opt["max_telecentricity_deg"]
        post_dist_nm = nom_opt["max_distortion_nm"]
        post_worst_z = nom_opt["worst_zernike_waves"].copy()
    else:
        _, post_opt = _apply_stop_perturbations_to_optiland(
            p0=p0,
            wl_nm=wl_nm,
            rel_6dof=rel_6dof,
            corning_dn=dn_lens,
            wafer_z_comp_nm=wafer_z_shift_optiland_nm,
        )
        post_max_wfe_nm = post_opt["max_rms_wfe_nm"]
        post_mean_wfe_nm = post_opt["mean_rms_wfe_nm"]
        post_min_strehl = post_opt["min_strehl"]
        post_tel_deg = post_opt["max_telecentricity_deg"]
        post_dist_nm = post_opt["max_distortion_nm"]
        post_worst_z = post_opt["worst_zernike_waves"].copy()

        # Fold uncompensated corner tilt defocus (e.g. 1-Axis Z AF Only) into corner-field WFE & Strehl
        if abs(corner_tilt_defocus_nm) > 1.0:
            wfe_tilt, strehl_tilt, z_tilt = _compute_corner_defocus_wfe_nm(
                post_worst_z, extra_defocus_nm=corner_tilt_defocus_nm, wavelength_nm=wl_nm, na_image=p0.na_image
            )
            if wfe_tilt > post_max_wfe_nm:
                post_max_wfe_nm = wfe_tilt
                post_min_strehl = min(post_min_strehl, strehl_tilt)
                post_worst_z = z_tilt

    # 5. Pupil OPD 2D Heatmaps (Nominal vs Post-STOP)
    ax_p = np.linspace(-1.0, 1.0, 65)
    px_g, py_g = np.meshgrid(ax_p, ax_p)
    outside_p = (px_g**2 + py_g**2) > 1.0
    nom_opd_nm = evaluate_fringe_zernike_map(px_g, py_g, nom_opt["worst_zernike_waves"]) * wl_nm
    post_opd_nm = evaluate_fringe_zernike_map(px_g, py_g, post_worst_z) * wl_nm
    nom_opd_nm[outside_p] = np.nan
    post_opd_nm[outside_p] = np.nan

    # 6. VectorAbbeEngine + Vibration Blur MTF + Exp 7B DILT 130 nm 6T SRAM Resist & SEM
    sram_nom = _get_nominal_dilt_sram_cached(
        int(cfg.sram_grid_size), float(cfg.sram_pixel_size_nm), int(cfg.dilt_iterations)
    )
    cfg7 = load_exp07_config()
    engine = VectorAbbeEngine(
        wavelength_nm=wl_nm,
        na_image=p0.na_image,
        pixel_size_nm=float(cfg.sram_pixel_size_nm),
        grid_size=int(cfg.sram_grid_size),
    )
    sx_s, sy_s, ws_s, _ = build_source_pupil(
        sram_nom["source_mode"], sigma_in=0.55, sigma_out=0.88, opening_angle_deg=35.0, n_grid=9  # type: ignore[arg-type]
    )
    dilt_mask_t = torch.tensor(sram_nom["dilt_mask"], dtype=torch.float32, device=engine.device)

    with torch.no_grad():
        aerial_post_t = engine.compute_aerial_image_torch(
            mask_t=dilt_mask_t,
            sx_pts=sx_s,
            sy_pts=sy_s,
            weights=ws_s,
            defocus_nm=0.0,  # Defocus/tilt already encoded in post_worst_z!
            polarization="Unpolarized",
            imaging_model="Vector",
            zernike_coeffs_waves=post_worst_z,
        )
    aerial_post_np = aerial_post_t.cpu().numpy().astype(np.float64)
    aerial_post_vib = _apply_vibration_mtf(
        aerial_post_np, pixel_size_nm=float(cfg.sram_pixel_size_nm), sigma_vib_nm=rms_vib_nm
    )
    with torch.no_grad():
        post_resist_t = krf_car_resist_torch(
            torch.tensor(aerial_post_vib, dtype=torch.float32, device=engine.device),
            pixel_size_nm=float(cfg.sram_pixel_size_nm),
            c_dill=cfg7.c_dill,
            sigma_diff_nm=cfg7.resist_diff_nm,
            dev_threshold=cfg7.dev_threshold,
            dev_steepness=cfg7.dev_steepness,
            amc_nh3_ppb=cfg7.amc_nh3_ppb,
            ped_minutes=cfg7.ped_minutes,
        )
    post_resist_np = post_resist_t.cpu().numpy().astype(np.float64)

    target_mask = sram_nom["target_mask"]
    post_sram_epe_nm = float(_mean_epe_nm(target_mask, post_resist_np, float(cfg.sram_pixel_size_nm)))
    p_fg, p_holes = compute_topological_counts(post_resist_np >= 0.5)
    t_fg, t_holes = sram_nom["target_fg_count"], sram_nom["target_hole_count"]
    if p_fg < t_fg:
        post_topo_label = "SHORT CIRCUIT"
    elif p_fg > t_fg:
        post_topo_label = "OPEN CIRCUIT"
    elif p_holes != t_holes:
        post_topo_label = "BRIDGED HOLES"
    else:
        post_topo_label = "INTACT"

    nom_sem = synthesize_sem_image(sram_nom["nom_resist"], threshold=0.50, steepness=22.0, seed=seed)
    post_sem = synthesize_sem_image(post_resist_np, threshold=0.50, steepness=22.0, seed=seed)

    # 7. Fast Bossung Window Shift (Nominal vs Post-STOP)
    boss_dz, boss_cd_nom = _compute_fast_bossung_curve(
        nom_opt["worst_zernike_waves"], sigma_vib_nm=0.0, extra_defocus_nm=0.0, wavelength_nm=wl_nm, na_image=p0.na_image
    )
    _, boss_cd_post = _compute_fast_bossung_curve(
        post_worst_z, sigma_vib_nm=rms_vib_nm, extra_defocus_nm=0.0, wavelength_nm=wl_nm, na_image=p0.na_image
    )

    # 8. Post-STOP Multi-Layer 3-Sigma Overlay via Exp 8B
    cfg8_nom = load_exp08_config()
    ov_nom = run_overlay_budget_8b(cfg8_nom, seed=seed)
    nom_overlay_3s = max(ov_nom.mc_3s_x_nm, ov_nom.mc_3s_y_nm)

    cfg8_post = load_exp08_config()
    cfg8_post.bridge_material = cfg.bridge_material
    if is_zero_perturbation:
        post_overlay_3s = nom_overlay_3s
        post_overlay_p997 = ov_nom.mc_p997_radial_nm
        post_overlay_node = ov_nom.node_compatibility
    else:
        # Map real FEA effective Option-C thermal drift back to equivalent enclosure delta_t_k
        mat_b = get_material(cfg.bridge_material)
        denom_bridge = max(1e-6, mat_b.cte_ppm_per_k * float(cfg8_post.bridge_baseline_mm))
        eff_dt_k = float(np.clip(optc_drift_eff_nm / denom_bridge, 0.0, 20.0))
        cfg8_post.delta_t_k = max(0.01, eff_dt_k)
        # Couple real FEA RMS vibration directly into stage tracking jitter
        cfg8_post.stage_tracking_1s_nm = float(np.hypot(cfg8_nom.stage_tracking_1s_nm, rms_vib_nm))
        # Couple Post-STOP optical distortion growth into distortion residual
        dist_growth = max(0.0, post_dist_nm - nom_opt["max_distortion_nm"])
        cfg8_post.distortion_cal_residual_1s_nm = float(np.hypot(cfg8_nom.distortion_cal_residual_1s_nm, dist_growth / 3.0))
        ov_post = run_overlay_budget_8b(cfg8_post, seed=seed)
        post_overlay_3s = max(ov_post.mc_3s_x_nm, ov_post.mc_3s_y_nm)
        post_overlay_p997 = ov_post.mc_p997_radial_nm
        post_overlay_node = ov_post.node_compatibility

    # 9. STOP Error Budget Breakdown (Gravity vs Vibration vs Thermal 6-DOF vs Thermo-Optic dn/dT vs AF Tilt)
    budget_cats = [
        "1g Gravity Sag",
        "Random Vibration",
        "Thermal 6-DOF",
        "Thermo-Optic dn/dT",
        "AF / Field Tilt",
    ]
    if is_zero_perturbation:
        wfe_imp = np.zeros(5, dtype=np.float64)
        ov_imp = np.zeros(5, dtype=np.float64)
    else:
        # Estimate each physical contributor cleanly (nm)
        g_wfe = float(np.linalg.norm([
            (float(raw_g6.get("M2", {}).get("rx_urad", 0.0)) - float(ref_g.get("rx_urad", 0.0))) * 0.05 * g_scale * g_residual_frac,
            (float(raw_g6.get("M1", {}).get("rx_urad", 0.0)) - float(ref_g.get("rx_urad", 0.0))) * 0.05 * g_scale * g_residual_frac,
        ]))
        vib_wfe = 0.12 * rms_vib_nm  # Equivalent high-frequency phase-blur WFE proxy for bar chart comparison
        t6_wfe = float(np.linalg.norm([
            (float(raw_t6.get("M2", {}).get("rx_urad", 0.0)) - float(ref_t.get("rx_urad", 0.0))) * 0.08 * t_scale,
            (float(raw_t6.get("M2", {}).get("dz_nm", 0.0)) - float(ref_t.get("dz_nm", 0.0))) * 0.015 * t_scale,
        ]))
        dn_wfe = abs(recal_frac * uv_dn_focus_shift_nm) * 0.068  # ~6.8 nm RMS WFE per 100 nm UV defocus
        tilt_wfe = abs(corner_tilt_defocus_nm) * 0.068
        wfe_imp = np.array([g_wfe, vib_wfe, t6_wfe, dn_wfe, tilt_wfe], dtype=np.float64)

        g_ov = 0.02 * abs(float(raw_g6.get("OptionC_Pod", {}).get("dy_nm", 0.0)) - float(ref_g.get("dy_nm", 0.0))) * g_scale
        vib_ov = 3.0 * rms_vib_nm
        t6_ov = optc_drift_eff_nm * np.sqrt(3.0)
        dn_ov = 0.01 * abs(uv_dn_focus_shift_nm)
        tilt_ov = 0.05 * abs(corner_tilt_defocus_nm)
        ov_imp = np.array([g_ov, vib_ov, t6_ov, dn_ov, tilt_ov], dtype=np.float64)

    wfe_sum = max(1e-9, float(np.sum(wfe_imp)))
    ov_sum = max(1e-9, float(np.sum(ov_imp)))
    wfe_pct = 100.0 * wfe_imp / wfe_sum if float(np.sum(wfe_imp)) > 1e-9 else np.zeros(5)
    ov_pct = 100.0 * ov_imp / ov_sum if float(np.sum(ov_imp)) > 1e-9 else np.zeros(5)

    # 10. Evaluate 4 Mandatory STOP Pass/Fail Gates
    sram_topo_ok = post_topo_label == "INTACT"
    sram_gate: GateStatus = (
        evaluate_gate_max(post_sram_epe_nm, cfg.sram_epe_gate_nm) if sram_topo_ok else "FAIL"
    )
    gates: dict[str, GateStatus] = {
        "post_wfe": evaluate_gate_max(post_max_wfe_nm, cfg.wfe_gate_nm),
        "post_strehl": evaluate_gate_min(post_min_strehl, cfg.strehl_gate),
        "post_overlay": evaluate_gate_max(post_overlay_3s, cfg.overlay_3s_gate_nm),
        "post_sram": sram_gate,
    }

    return StopSimulationResult(
        nom_max_wfe_nm=float(nom_opt["max_rms_wfe_nm"]),
        nom_mean_wfe_nm=float(nom_opt["mean_rms_wfe_nm"]),
        nom_min_strehl=float(nom_opt["min_strehl"]),
        nom_telecentricity_deg=float(nom_opt["max_telecentricity_deg"]),
        nom_distortion_nm=float(nom_opt["max_distortion_nm"]),
        nom_overlay_3s_nm=float(nom_overlay_3s),
        nom_sram_epe_nm=float(sram_nom["nom_epe_nm"]),
        nom_sram_fg_count=int(sram_nom["nom_fg_count"]),
        nom_sram_hole_count=int(sram_nom["nom_hole_count"]),
        nom_sram_topology_label=str(sram_nom["nom_topo_label"]),
        post_max_wfe_nm=float(post_max_wfe_nm),
        post_mean_wfe_nm=float(post_mean_wfe_nm),
        post_min_strehl=float(post_min_strehl),
        post_telecentricity_deg=float(post_tel_deg),
        post_distortion_nm=float(post_dist_nm),
        post_overlay_3s_nm=float(post_overlay_3s),
        post_overlay_p997_nm=float(post_overlay_p997),
        post_overlay_node_compat=str(post_overlay_node),
        post_sram_epe_nm=float(post_sram_epe_nm),
        post_sram_fg_count=int(p_fg),
        post_sram_hole_count=int(p_holes),
        post_sram_topology_label=str(post_topo_label),
        rms_vibration_nm=float(rms_vib_nm),
        lens_barrel_dt_k=float(dt_lens_k),
        corning_7980_dn=float(dn_lens),
        option_c_drift_raw_nm=float(optc_drift_raw_nm),
        option_c_drift_effective_nm=float(optc_drift_eff_nm),
        residual_defocus_center_nm=float(residual_defocus_center_nm),
        residual_defocus_corner_nm=float(residual_defocus_corner_nm),
        effective_relative_6dof=rel_6dof,
        fea_source_note=fea_note,
        pupil_grid_xy=ax_p,
        nom_opd_map_nm=nom_opd_nm,
        post_opd_map_nm=post_opd_nm,
        bossung_defocus_nm=boss_dz,
        bossung_cd_nom_nm=boss_cd_nom,
        bossung_cd_post_nm=boss_cd_post,
        sram_target_mask=target_mask,
        nom_sram_resist=sram_nom["nom_resist"],
        post_sram_resist=post_resist_np,
        nom_sram_sem=nom_sem,
        post_sram_sem=post_sem,
        budget_categories=budget_cats,
        budget_wfe_impact_nm=wfe_imp,
        budget_wfe_pct=wfe_pct,
        budget_overlay_impact_nm=ov_imp,
        budget_overlay_pct=ov_pct,
        gate_statuses=gates,
        all_gates_pass=all(v == "PASS" for v in gates.values()),
    )


def save_exp12_artifact(
    result: StopSimulationResult,
    config: Exp12Config,
    output_dir: Path | None = None,
) -> Path:
    """Export artifacts/exp12_stop_summary.json."""
    out_dir = output_dir or (get_project_root() / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "exp12_stop_summary.json"
    payload = {
        "preset_name": config.preset_name,
        "bridge_material": config.bridge_material,
        "coldplates_on": config.coldplates_on,
        "remote_laser_on": config.remote_laser_on,
        "isolators_on": config.isolators_on,
        "autofocus_mode": config.autofocus_mode,
        "fiducial_recal_on": config.fiducial_recal_on,
        "fiducial_recal_interval_min": config.fiducial_recal_interval_min,
        "soak_time_hr": config.soak_time_hr,
        "floor_class": config.floor_class,
        "fea_source_note": result.fea_source_note,
        "nominal_phase1": {
            "max_rms_wfe_nm": result.nom_max_wfe_nm,
            "min_strehl": result.nom_min_strehl,
            "overlay_3s_nm": result.nom_overlay_3s_nm,
            "sram_epe_nm": result.nom_sram_epe_nm,
            "sram_topology": f"{result.nom_sram_topology_label} ({result.nom_sram_fg_count} fg / {result.nom_sram_hole_count} holes)",
        },
        "post_stop": {
            "max_rms_wfe_nm": result.post_max_wfe_nm,
            "mean_rms_wfe_nm": result.post_mean_wfe_nm,
            "min_strehl": result.post_min_strehl,
            "max_telecentricity_deg": result.post_telecentricity_deg,
            "max_distortion_nm": result.post_distortion_nm,
            "overlay_3s_nm": result.post_overlay_3s_nm,
            "overlay_p997_nm": result.post_overlay_p997_nm,
            "overlay_node_compatibility": result.post_overlay_node_compat,
            "sram_epe_nm": result.post_sram_epe_nm,
            "sram_fg_count": result.post_sram_fg_count,
            "sram_hole_count": result.post_sram_hole_count,
            "sram_topology_label": result.post_sram_topology_label,
        },
        "perturbations": {
            "rms_vibration_nm": result.rms_vibration_nm,
            "lens_barrel_dt_k": result.lens_barrel_dt_k,
            "corning_7980_dn": result.corning_7980_dn,
            "option_c_drift_raw_nm": result.option_c_drift_raw_nm,
            "option_c_drift_effective_nm": result.option_c_drift_effective_nm,
            "residual_defocus_center_nm": result.residual_defocus_center_nm,
            "residual_defocus_corner_nm": result.residual_defocus_corner_nm,
        },
        "gate_statuses": result.gate_statuses,
        "all_gates_pass": result.all_gates_pass,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
