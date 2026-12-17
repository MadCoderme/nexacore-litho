"""Unified multi-machine coupled Mechanical-Thermal-Optical (STOP) crash-test simulator."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from b2_sim.common.config import get_project_root
from b2_sim.common.design_loader import DesignSpec, load_builtin_design
from b2_sim.common.machine_profiles import MachineProfile
from b2_sim.common.materials import get_material
from b2_sim.common.plotting import GateStatus, evaluate_gate_max, evaluate_gate_min, synthesize_sem_image
from b2_sim.exp03_vector_aerial.engine import (
    VectorAbbeEngine,
    build_source_pupil,
    evaluate_fringe_zernike_map,
    target_spec_b2_zernike_waves,
)
from b2_sim.exp04_oblique_scanner.scanner import compute_topological_counts
from b2_sim.exp07_mechatronics_dilt.resist_dilt import _mean_epe_nm, krf_car_resist_torch
from b2_sim.exp08_barc_overlay.barc_tmm import load_exp08_config
from b2_sim.exp08_barc_overlay.overlay_budget import run_overlay_budget_8b
from b2_sim.exp12_stop_coupled.stop_simulator import (
    Exp12Config,
    _apply_vibration_mtf,
    _compute_corner_defocus_wfe_nm,
    run_exp12,
)

STOP_CRASH_PRESETS: dict[str, dict[str, Any]] = {
    "Recommended Baseline": {
        "description": "Nominal machine hardware configuration (optimal frame, isolation, thermal & AF settings).",
        "bridge_material": None,
        "coldplates_on": None,
        "remote_laser_on": None,
        "isolators_on": None,
        "floor_class": "VC-C",
        "soak_time_hr": 4.0,
        "autofocus_mode": None,
        "fiducial_recal_on": True,
    },
    "Aluminum Budget Frame": {
        "description": "Replaces precision bridge with Al-6061 (CTE 23.0 ppm/K) & removes active coldplates.",
        "bridge_material": "Al-6061",
        "coldplates_on": False,
        "remote_laser_on": None,
        "isolators_on": None,
        "floor_class": "VC-C",
        "soak_time_hr": 4.0,
        "autofocus_mode": None,
        "fiducial_recal_on": False,
    },
    "No Isolators (Workshop VC-A)": {
        "description": "Turns off pneumatic vibration isolators on a noisy VC-A workshop slab (high floor vibration).",
        "bridge_material": None,
        "coldplates_on": None,
        "remote_laser_on": None,
        "isolators_on": False,
        "floor_class": "Noisy",
        "soak_time_hr": 4.0,
        "autofocus_mode": None,
        "fiducial_recal_on": True,
    },
    "Thermal Runaway (No Coldplates, 8 hr)": {
        "description": "8-hour thermal soak with local laser heating (coldplates OFF, remote fiber OFF, no recalibration).",
        "bridge_material": None,
        "coldplates_on": False,
        "remote_laser_on": False,
        "isolators_on": None,
        "floor_class": "VC-C",
        "soak_time_hr": 8.0,
        "autofocus_mode": None,
        "fiducial_recal_on": False,
    },
}


@dataclass
class MachineStopResult:
    machine_id: str
    machine_name: str
    scenario_name: str
    design_name: str
    bridge_material: str
    coldplates_on: bool
    isolators_on: bool
    remote_laser_on: bool
    autofocus_mode: str
    floor_class: str
    soak_time_hr: float
    # Nominal vs Post-STOP Optics
    nom_wfe_nm: float
    post_wfe_nm: float
    nom_strehl: float
    post_strehl: float
    # Structural & Thermal Perturbations
    f1_hz: float
    rms_vibration_nm: float
    lens_barrel_dt_k: float
    option_c_drift_raw_nm: float
    option_c_drift_eff_nm: float
    residual_defocus_corner_nm: float
    # Overlay
    overlay_3s_nm: float
    overlay_names: list[str]
    overlay_var_pct: np.ndarray
    overlay_node_compat: str
    # Design Printability (Nominal vs Post-STOP)
    nom_design_sem: np.ndarray
    post_design_sem: np.ndarray
    nom_design_epe_nm: float
    post_design_epe_nm: float
    post_design_fg: int
    post_design_holes: int
    post_design_topology: str
    # Gates
    gate_statuses: dict[str, GateStatus] = field(default_factory=dict)
    all_gates_pass: bool = False
    notes: str = ""


def _map_af_mode_to_exp12(af_mode: str) -> str:
    if "3-Axis" in af_mode:
        return "3-Axis (Z, Rx, Ry)"
    if "1-Axis" in af_mode:
        return "1-Axis (Z Only)"
    return "Off"


def _map_floor_label(floor_class: str) -> str:
    if floor_class in {"VC-C", "VC-A", "Noisy"}:
        return floor_class
    if "VC-D" in floor_class or "VC-E" in floor_class:
        return "VC-C"
    return "VC-A"


def run_machine_stop_audit(
    profile: MachineProfile,
    design: DesignSpec | None = None,
    scenario_name: str = "Recommended Baseline",
    bridge_material_override: str | None = None,
    coldplates_override: bool | None = None,
    isolators_override: bool | None = None,
    remote_laser_override: bool | None = None,
    autofocus_override: str | None = None,
    floor_class: str = "VC-C",
    soak_time_hr: float = 4.0,
    fiducial_recal_on: bool = True,
    fiducial_recal_interval_min: float = 30.0,
    seed: int = 42,
) -> MachineStopResult:
    """Run coupled STOP crash-test for any MachineProfile and DesignSpec."""
    active_design = design or load_builtin_design("SKY130 / 130 nm 6T SRAM Bitcell", grid_size=128)
    bridge_mat = bridge_material_override or profile.bridge_material
    cold_on = profile.has_coldplates if coldplates_override is None else bool(coldplates_override)
    iso_on = profile.has_isolators if isolators_override is None else bool(isolators_override)
    rem_on = profile.has_remote_laser if remote_laser_override is None else bool(remote_laser_override)
    af_label = autofocus_override or profile.autofocus_mode

    # Path A: Flagship B2-266 delegates straight to verified Phase 2 Exp 12 solver
    is_b2_sram = active_design.name in {"SKY130 / 130 nm 6T SRAM Bitcell", "130 nm 6T SRAM Bitcell"}
    if profile.preset_id == "flagship_b2_266":
        cfg12 = Exp12Config(
            preset_name=scenario_name,
            bridge_material=bridge_mat,
            coldplates_on=cold_on,
            remote_laser_on=rem_on,
            isolators_on=iso_on,
            autofocus_mode=_map_af_mode_to_exp12(af_label),  # type: ignore[arg-type]
            fiducial_recal_on=bool(fiducial_recal_on),
            fiducial_recal_interval_min=float(fiducial_recal_interval_min),
            soak_time_hr=float(soak_time_hr),
            floor_class=_map_floor_label(floor_class),  # type: ignore[arg-type]
            use_saved_fea_artifacts=True,
        )
        r12 = run_exp12(cfg12, seed=seed)

        if is_b2_sram:
            nom_epe = r12.nom_sram_epe_nm
            post_epe = r12.post_sram_epe_nm
            nom_sem = r12.nom_sram_sem
            post_sem = r12.post_sram_sem
            post_fg = r12.post_sram_fg_count
            post_holes = r12.post_sram_hole_count
            post_topo = r12.post_sram_topology_label
            gate_design = r12.gate_statuses["post_sram"]
        else:
            # Evaluate user-uploaded / custom design through the exact Post-STOP B2 optics + vibration
            nom_sem, post_sem, nom_epe, post_epe, post_fg, post_holes, post_topo, gate_design = _eval_design_stop(
                profile=profile,
                design=active_design,
                nom_z_waves=target_spec_b2_zernike_waves(266.0, r12.nom_max_wfe_nm),
                post_z_waves=target_spec_b2_zernike_waves(266.0, r12.post_max_wfe_nm),
                sigma_vib_nm=r12.rms_vibration_nm,
                extra_defocus_nm=r12.residual_defocus_corner_nm,
                seed=seed,
            )

        base_f1 = 323.15
        exp10_p = get_project_root() / "artifacts" / "exp10_structural_6dof.json"
        if exp10_p.exists():
            try:
                base_f1 = float(json.loads(exp10_p.read_text(encoding="utf-8")).get("f1_elastic_hz", 323.15))
            except Exception:
                pass
        mat_b = get_material(bridge_mat if bridge_mat in {"Granite", "Invar-36", "Steel-304", "Al-6061", "Zerodur"} else "Invar-36")
        mat_ref = get_material("Invar-36")
        stiff_ratio = float(np.sqrt((mat_b.youngs_modulus_gpa / mat_b.density_kg_m3) / (mat_ref.youngs_modulus_gpa / mat_ref.density_kg_m3)))
        f1_hz = float(base_f1 * stiff_ratio * (1.0 if iso_on else 0.85))

        return MachineStopResult(
            machine_id=profile.preset_id,
            machine_name=profile.display_name,
            scenario_name=scenario_name,
            design_name=active_design.name,
            bridge_material=bridge_mat,
            coldplates_on=cold_on,
            isolators_on=iso_on,
            remote_laser_on=rem_on,
            autofocus_mode=af_label,
            floor_class=floor_class,
            soak_time_hr=float(soak_time_hr),
            nom_wfe_nm=r12.nom_max_wfe_nm,
            post_wfe_nm=r12.post_max_wfe_nm,
            nom_strehl=r12.nom_min_strehl,
            post_strehl=r12.post_min_strehl,
            f1_hz=f1_hz,
            rms_vibration_nm=r12.rms_vibration_nm,
            lens_barrel_dt_k=r12.lens_barrel_dt_k,
            option_c_drift_raw_nm=r12.option_c_drift_raw_nm,
            option_c_drift_eff_nm=r12.option_c_drift_effective_nm,
            residual_defocus_corner_nm=r12.residual_defocus_corner_nm,
            overlay_3s_nm=r12.post_overlay_3s_nm,
            overlay_names=list(r12.budget_categories),
            overlay_var_pct=np.asarray(r12.budget_overlay_pct, dtype=np.float64),
            overlay_node_compat=r12.post_overlay_node_compat,
            nom_design_sem=nom_sem,
            post_design_sem=post_sem,
            nom_design_epe_nm=nom_epe,
            post_design_epe_nm=post_epe,
            post_design_fg=post_fg,
            post_design_holes=post_holes,
            post_design_topology=post_topo,
            gate_statuses={
                "post_wfe": r12.gate_statuses["post_wfe"],
                "post_strehl": r12.gate_statuses["post_strehl"],
                "post_overlay": r12.gate_statuses["post_overlay"],
                "post_design": gate_design,
            },
            all_gates_pass=(
                r12.gate_statuses["post_wfe"] == "PASS"
                and r12.gate_statuses["post_strehl"] == "PASS"
                and r12.gate_statuses["post_overlay"] == "PASS"
                and gate_design == "PASS"
            ),
            notes=r12.fea_source_note,
        )

    # Path B: Analytical / FEA-scaled STOP model for Edu-405, Pro-365, Industrial KrF-248 & Custom
    mat_b = get_material(bridge_mat if bridge_mat in {"Granite", "Invar-36", "Steel-304", "Al-6061", "Zerodur"} else "Al-6061")
    mat_ref = get_material("Invar-36")
    cte_ratio = mat_b.cte_ppm_per_k / max(0.05, mat_ref.cte_ppm_per_k)
    stiff_ratio = np.sqrt((mat_b.youngs_modulus_gpa / mat_b.density_kg_m3) / (mat_ref.youngs_modulus_gpa / mat_ref.density_kg_m3))

    base_f1 = 115.0 if profile.preset_id == "edu_405_desktop" else (240.0 if profile.preset_id == "pro_365_iline" else 390.0)
    f1_hz = float(base_f1 * stiff_ratio * (1.0 if iso_on else 0.72))

    floor_vib_mult = 1.0 if _map_floor_label(floor_class) == "VC-C" else (3.5 if _map_floor_label(floor_class) == "VC-A" else 14.0)
    iso_mult = 1.0 if iso_on else 12.0
    base_vib = 0.08 if profile.na_image >= 0.6 else (0.35 if profile.na_image >= 0.4 else 1.8)
    rms_vib_nm = float(base_vib * floor_vib_mult * iso_mult * (320.0 / max(40.0, f1_hz)))

    heat_mult = (1.0 if cold_on else 3.6) * (1.0 if rem_on else 2.2)
    tau_hr = 1.4
    soak_frac = (1.0 - np.exp(-float(soak_time_hr) / tau_hr)) / (1.0 - np.exp(-4.0 / tau_hr)) if soak_time_hr > 0 else 0.0
    dt_lens_k = float(profile.delta_t_k * heat_mult * soak_frac)

    baseline_b = max(15.0, float(profile.option_c_baseline_mm))
    drift_raw_nm = float(mat_b.cte_ppm_per_k * baseline_b * max(0.05, dt_lens_k))
    recal_frac = min(1.0, fiducial_recal_interval_min / max(1.0, soak_time_hr * 60.0)) if (fiducial_recal_on and soak_time_hr > 0) else 1.0
    drift_eff_nm = float(drift_raw_nm * recal_frac)

    # Corner residual defocus from thermal dn/dT + uncompensated wedge tilt
    uv_dn_focus_nm = 380.0 * dt_lens_k
    half_fov = min(500.0, 0.5 * profile.wafer_fov_um)
    if "3-Axis" in af_label:
        tilt_defocus_nm = half_fov * 5.0 * 1e-3
    elif "1-Axis" in af_label:
        tilt_defocus_nm = half_fov * 400.0 * 1e-3
    else:
        tilt_defocus_nm = half_fov * 950.0 * 1e-3
    res_defocus_corner = float((recal_frac * uv_dn_focus_nm if "Off" not in af_label else uv_dn_focus_nm) + tilt_defocus_nm)

    nom_wfe_nm = float(profile.baseline_rms_wfe_nm)
    nom_z = target_spec_b2_zernike_waves(profile.wavelength_nm, target_rms_nm=nom_wfe_nm)
    post_wfe_nm, post_strehl, post_z = _compute_corner_defocus_wfe_nm(
        nom_z, extra_defocus_nm=res_defocus_corner, wavelength_nm=profile.wavelength_nm, na_image=profile.na_image
    )
    nom_strehl = float(np.exp(-(2.0 * np.pi * (nom_wfe_nm / profile.wavelength_nm)) ** 2))

    # Overlay budget
    cfg8 = load_exp08_config().model_copy(
        update={
            "bridge_material": bridge_mat if bridge_mat in {"Invar-36", "Zerodur", "Titanium", "Aluminum", "Al-6061", "Steel-304"} else "Invar-36",
            "bridge_baseline_mm": float(np.clip(baseline_b, 15.0, 80.0)),
            "delta_t_k": float(np.clip(max(0.02, profile.delta_t_k * heat_mult * soak_frac * recal_frac), 0.01, 2.0)),
            "abbe_height_mm": float(np.clip(profile.abbe_offset_mm, 0.0, 60.0)),
            "align_centroid_1s_nm": float(np.clip(profile.align_centroid_1s_nm, 0.5, 20.0)) if profile.align_centroid_1s_nm <= 20.0 else 20.0,
            "stage_tracking_1s_nm": float(np.clip(profile.stage_tracking_1s_nm, 0.5, 25.0)) if profile.stage_tracking_1s_nm <= 25.0 else 25.0,
            "fiducial_cal_1s_nm": float(np.clip(profile.fiducial_cal_1s_nm, 0.5, 15.0)) if profile.fiducial_cal_1s_nm <= 15.0 else 15.0,
            "n_mc_trials": 5000,
        }
    )
    ov = run_overlay_budget_8b(cfg8, seed=seed)
    # Add realistic stage tracking + alignment scale floor for low-cost Edu/Pro stages
    extra_stage_3s = 3.0 * np.hypot(max(0.0, profile.stage_tracking_1s_nm - 25.0), max(0.0, profile.align_centroid_1s_nm - 20.0))
    overlay_3s = float(np.hypot(max(ov.mc_3s_x_nm, ov.mc_3s_y_nm), extra_stage_3s))

    nom_sem, post_sem, nom_epe, post_epe, post_fg, post_holes, post_topo, gate_design = _eval_design_stop(
        profile=profile,
        design=active_design,
        nom_z_waves=nom_z,
        post_z_waves=post_z,
        sigma_vib_nm=rms_vib_nm,
        extra_defocus_nm=0.0,
        seed=seed,
    )

    wfe_gate = max(14.8, 0.07 * profile.wavelength_nm)
    ov_gate = 30.0 if profile.na_image >= 0.55 else (120.0 if profile.na_image >= 0.40 else 800.0)
    g_wfe = evaluate_gate_max(post_wfe_nm, wfe_gate)
    g_str = evaluate_gate_min(post_strehl, 0.85)
    g_ov = evaluate_gate_max(overlay_3s, ov_gate)
    gates = {"post_wfe": g_wfe, "post_strehl": g_str, "post_overlay": g_ov, "post_design": gate_design}

    return MachineStopResult(
        machine_id=profile.preset_id,
        machine_name=profile.display_name,
        scenario_name=scenario_name,
        design_name=active_design.name,
        bridge_material=bridge_mat,
        coldplates_on=cold_on,
        isolators_on=iso_on,
        remote_laser_on=rem_on,
        autofocus_mode=af_label,
        floor_class=floor_class,
        soak_time_hr=float(soak_time_hr),
        nom_wfe_nm=nom_wfe_nm,
        post_wfe_nm=post_wfe_nm,
        nom_strehl=nom_strehl,
        post_strehl=post_strehl,
        f1_hz=f1_hz,
        rms_vibration_nm=rms_vib_nm,
        lens_barrel_dt_k=dt_lens_k,
        option_c_drift_raw_nm=drift_raw_nm,
        option_c_drift_eff_nm=drift_eff_nm,
        residual_defocus_corner_nm=res_defocus_corner,
        overlay_3s_nm=overlay_3s,
        overlay_names=ov.contributor_names,
        overlay_var_pct=ov.variance_pct,
        overlay_node_compat=ov.node_compatibility if extra_stage_3s == 0 else "Micron / MEMS Alignment Tier",
        nom_design_sem=nom_sem,
        post_design_sem=post_sem,
        nom_design_epe_nm=nom_epe,
        post_design_epe_nm=post_epe,
        post_design_fg=post_fg,
        post_design_holes=post_holes,
        post_design_topology=post_topo,
        gate_statuses=gates,
        all_gates_pass=all(v == "PASS" for v in gates.values()),
        notes=f"Analytical coupled STOP model scaled to {profile.display_name} ({bridge_mat}).",
    )


def _eval_design_stop(
    profile: MachineProfile,
    design: DesignSpec,
    nom_z_waves: np.ndarray,
    post_z_waves: np.ndarray,
    sigma_vib_nm: float,
    extra_defocus_nm: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, float, int, int, str, GateStatus]:
    target_np = np.asarray(design.target_mask, dtype=np.float64)
    grid_n = int(target_np.shape[0])
    px_nm = float(design.pixel_size_nm)
    engine = VectorAbbeEngine(wavelength_nm=profile.wavelength_nm, na_image=profile.na_image, pixel_size_nm=px_nm, grid_size=grid_n)
    src_mode = design.recommended_source_mode if profile.enable_dual_dmd_smo else profile.default_source_mode
    sx, sy, w_s, _ = build_source_pupil(src_mode, sigma_in=profile.sigma_in, sigma_out=profile.sigma_out, opening_angle_deg=35.0, n_grid=9)  # type: ignore[arg-type]
    m_t = torch.tensor(target_np, dtype=torch.float32, device=engine.device)
    sig_diff = 16.0 if design.recommended_min_cd_nm <= 350.0 else 25.0
    thresh = 0.48 if profile.wavelength_nm < 300.0 else 0.45
    amc = profile.amc_nh3_ppb if profile.wavelength_nm < 300.0 else 0.0

    with torch.no_grad():
        nom_aer = engine.compute_aerial_image_torch(m_t, sx, sy, w_s, defocus_nm=0.0, polarization="Unpolarized", imaging_model="Vector", zernike_coeffs_waves=nom_z_waves)
        post_aer = engine.compute_aerial_image_torch(m_t, sx, sy, w_s, defocus_nm=float(extra_defocus_nm), polarization="Unpolarized", imaging_model="Vector", zernike_coeffs_waves=post_z_waves)

    post_aer_vib = _apply_vibration_mtf(post_aer.cpu().numpy().astype(np.float64), pixel_size_nm=px_nm, sigma_vib_nm=sigma_vib_nm)
    with torch.no_grad():
        nom_res = krf_car_resist_torch(nom_aer, pixel_size_nm=px_nm, sigma_diff_nm=sig_diff, dev_threshold=thresh, amc_nh3_ppb=amc, ped_minutes=15.0 if amc > 0 else 0.0).cpu().numpy()
        post_res = krf_car_resist_torch(torch.tensor(post_aer_vib, dtype=torch.float32, device=engine.device), pixel_size_nm=px_nm, sigma_diff_nm=sig_diff, dev_threshold=thresh, amc_nh3_ppb=amc, ped_minutes=15.0 if amc > 0 else 0.0).cpu().numpy()

    nom_epe = float(_mean_epe_nm(target_np, nom_res, px_nm))
    post_epe = float(_mean_epe_nm(target_np, post_res, px_nm))
    t_fg, t_holes = compute_topological_counts(target_np >= 0.5)
    p_fg, p_holes = compute_topological_counts(post_res >= 0.5)
    if p_fg < t_fg:
        topo = "SHORT CIRCUIT"
        ok = False
    elif p_fg > t_fg:
        topo = "OPEN CIRCUIT"
        ok = False
    elif p_holes != t_holes:
        topo = "BRIDGED HOLES"
        ok = False
    else:
        topo = "INTACT"
        ok = True

    epe_gate = max(10.0, 0.08 * design.recommended_min_cd_nm)
    g_des: GateStatus = "PASS" if (ok and post_epe <= epe_gate) else ("MARGINAL" if ok else "FAIL")
    return (
        synthesize_sem_image(nom_res, threshold=0.50, steepness=22.0, seed=seed),
        synthesize_sem_image(post_res, threshold=0.50, steepness=22.0, seed=seed),
        nom_epe,
        post_epe,
        p_fg,
        p_holes,
        topo,
        g_des,
    )
