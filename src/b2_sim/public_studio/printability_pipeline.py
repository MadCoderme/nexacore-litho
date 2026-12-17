"""Unified multi-machine optical, OS3L, KrF/DNQ resist, BARC TMM, and PyTorch DILT printability audit pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from scipy.ndimage import binary_dilation

from b2_sim.common.design_loader import DesignSpec
from b2_sim.common.machine_profiles import MachineProfile, load_all_machine_presets
from b2_sim.common.plotting import GateStatus, evaluate_gate_max, evaluate_gate_min, synthesize_sem_image
from b2_sim.exp03_vector_aerial.engine import (
    SourceMode,
    VectorAbbeEngine,
    build_source_pupil,
    load_exp01_zernike_pupil,
    target_spec_b2_zernike_waves,
)
from b2_sim.exp04_oblique_scanner.scanner import (
    compute_topological_counts,
    simulate_oblique_scan_mask,
    simulate_static_stitch_mask,
)
from b2_sim.exp07_mechatronics_dilt.resist_dilt import _mean_epe_nm, krf_car_resist_torch
from b2_sim.exp08_barc_overlay.barc_tmm import BarcTmmResult, Exp08Config, run_barc_tmm_8a

PUBLIC_MAX_DILT_ITERS = 100
PUBLIC_MAX_GRID_SIZE = 256


@dataclass
class PrintabilityAuditResult:
    machine_id: str
    machine_name: str
    design_name: str
    target_mask: np.ndarray
    effective_input_mask: np.ndarray
    raw_aerial: np.ndarray
    raw_resist: np.ndarray
    raw_sem: np.ndarray
    source_mode_used: str
    pupil_source_map: np.ndarray
    target_fg_count: int
    target_hole_count: int
    raw_fg_count: int
    raw_hole_count: int
    raw_topology_status: str
    raw_epe_nm: float
    epe_gate_nm: float
    aerial_contrast: float
    # Optional DILT repair results
    dilt_ran: bool = False
    dilt_mask: np.ndarray | None = None
    dilt_resist: np.ndarray | None = None
    dilt_sem: np.ndarray | None = None
    dilt_fg_count: int = 0
    dilt_hole_count: int = 0
    dilt_topology_status: str = "N/A"
    post_dilt_epe_nm: float | None = None
    loss_history: list[float] = field(default_factory=list)
    # BARC standing wave summary
    barc_result: BarcTmmResult | None = None
    barc_reflectivity_pct: float = 0.0
    swing_ratio_pct: float = 0.0
    barc_thickness_used_nm: float = 0.0
    # Final status & verdict
    verdict: str = "PRINTABLE (PASS)"
    verdict_status: GateStatus = "PASS"
    rayleigh_cutoff_pitch_nm: float = 0.0
    gate_statuses: dict[str, GateStatus] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "machine_id": self.machine_id,
            "machine_name": self.machine_name,
            "design_name": self.design_name,
            "verdict": self.verdict,
            "verdict_status": self.verdict_status,
            "source_mode_used": self.source_mode_used,
            "raw_epe_nm": self.raw_epe_nm,
            "epe_gate_nm": self.epe_gate_nm,
            "target_fg_count": self.target_fg_count,
            "target_hole_count": self.target_hole_count,
            "raw_fg_count": self.raw_fg_count,
            "raw_hole_count": self.raw_hole_count,
            "raw_topology_status": self.raw_topology_status,
            "post_dilt_epe_nm": self.post_dilt_epe_nm,
            "post_dilt_epe_nm_str": f"{self.post_dilt_epe_nm:.2f} nm" if self.post_dilt_epe_nm is not None else "Not Run",
            "dilt_topology_str": (
                f"{self.dilt_topology_status} ({self.dilt_fg_count} fg / {self.dilt_hole_count} holes)"
                if self.dilt_ran
                else "Not Run"
            ),
            "aerial_contrast": self.aerial_contrast,
            "dilt_contrast_str": f"{self.aerial_contrast:.3f}",
            "barc_reflectivity_pct": self.barc_reflectivity_pct,
            "swing_ratio_pct": self.swing_ratio_pct,
            "rayleigh_cutoff_pitch_nm": self.rayleigh_cutoff_pitch_nm,
        }


def _classify_topology(
    t_fg: int,
    t_holes: int,
    p_fg: int,
    p_holes: int,
    fg_fraction: float,
    contrast: float,
) -> tuple[str, bool]:
    """Classify printed resist topology vs target (SHORT CIRCUIT / OPEN CIRCUIT / BRIDGED HOLES / INTACT)."""
    if contrast < 0.10 or fg_fraction < 0.01:
        return ("BEYOND RESOLUTION" if p_fg == 0 else "SHORT CIRCUIT"), False
    if p_fg < t_fg:
        return "SHORT CIRCUIT", False
    if p_fg > t_fg:
        return "OPEN CIRCUIT", False
    if p_holes != t_holes:
        return "BRIDGED HOLES", False
    return "INTACT", True


def _resolve_illumination_mode(profile: MachineProfile, design: DesignSpec, override: str | None) -> SourceMode:
    if override and override != "Auto":
        return override  # type: ignore[return-value]
    if profile.enable_dual_dmd_smo:
        rec = design.recommended_source_mode
        if rec in {"Conventional", "Annular", "Quasar", "Cross-Quad", "X-Dipole", "Y-Dipole"}:
            return rec  # type: ignore[return-value]
    return profile.default_source_mode


def _resist_params_for_profile(profile: MachineProfile, design: DesignSpec, dev_threshold: float | None) -> dict[str, float]:
    """Choose physically appropriate resist diffusion and AMC quench parameters for active wavelength/CD."""
    is_duv_car = profile.wavelength_nm < 300.0
    sigma_diff = 16.0 if design.recommended_min_cd_nm <= 350.0 else float(min(30.0, max(16.0, 0.015 * design.recommended_min_cd_nm)))
    thresh = float(dev_threshold) if dev_threshold is not None else (0.48 if is_duv_car else 0.45)
    amc_ppb = float(profile.amc_nh3_ppb) if is_duv_car else 0.0
    ped_min = 15.0 if is_duv_car else 0.0
    return {
        "c_dill": 2.2,
        "sigma_diff_nm": sigma_diff,
        "dev_threshold": thresh,
        "dev_steepness": 22.0,
        "amc_nh3_ppb": amc_ppb,
        "ped_minutes": ped_min,
    }


def _pupil_zernikes_for_profile(profile: MachineProfile) -> np.ndarray:
    if profile.preset_id == "flagship_b2_266":
        z_load, rms_load, ok = load_exp01_zernike_pupil(field_idx=4)
        if ok and rms_load < 40.0:
            return z_load
    return target_spec_b2_zernike_waves(profile.wavelength_nm, target_rms_nm=profile.baseline_rms_wfe_nm)


def run_printability_audit(
    profile: MachineProfile,
    design: DesignSpec,
    source_mode_override: str | None = "Auto",
    defocus_nm: float = 0.0,
    run_dilt: bool = False,
    dilt_iters: int = 80,
    dev_threshold: float | None = None,
    barc_enabled: bool = True,
    substrate_name: str = "Bare Silicon",
    seed: int = 42,
) -> PrintabilityAuditResult:
    """Run unified Vector Abbe + Modulator + Resist + Optional AI DILT + BARC TMM audit."""
    target_np = np.asarray(design.target_mask, dtype=np.float64)
    if target_np.shape[0] > PUBLIC_MAX_GRID_SIZE:
        raise ValueError(f"Grid size {target_np.shape[0]} exceeds public limit {PUBLIC_MAX_GRID_SIZE}.")

    grid_n = int(target_np.shape[0])
    px_nm = float(design.pixel_size_nm)
    n_iters = int(np.clip(dilt_iters, 5, PUBLIC_MAX_DILT_ITERS))

    # 1. Optical forward model parameterized by active MachineProfile
    engine = VectorAbbeEngine(
        wavelength_nm=profile.wavelength_nm,
        na_image=profile.na_image,
        pixel_size_nm=px_nm,
        grid_size=grid_n,
    )
    src_mode = _resolve_illumination_mode(profile, design, source_mode_override)
    sx, sy, w_s, src_map = build_source_pupil(
        src_mode,
        sigma_in=profile.sigma_in,
        sigma_out=profile.sigma_out,
        opening_angle_deg=35.0,
        n_grid=9,
    )
    z_waves = _pupil_zernikes_for_profile(profile)
    r_params = _resist_params_for_profile(profile, design, dev_threshold=dev_threshold)
    flare_f = float(np.clip(profile.flare_pct / 100.0, 0.0, 0.25))

    # 2. Modulator grid / OS3L / Static stitch effect on raw nominal exposure
    if profile.is_maskless and design.recommended_min_cd_nm < 1000.0:
        # Compare OS3L fine virtual grid vs static native pixel grid
        if profile.enable_os3l and profile.oblique_k >= 2 and profile.virtual_grid_nm <= 0.35 * design.recommended_min_cd_nm:
            # Fine OS3L reproduces mask up to small encoder/noise perturbation
            eff_mask_np = simulate_oblique_scan_mask(
                target_np,
                pixel_size_nm=px_nm,
                native_pixel_nm=profile.native_pixel_nm,
                oblique_k=profile.oblique_k,
                encoder_jitter_nm=min(profile.stage_tracking_1s_nm, 15.0),
                dead_mirror_rate_pct=0.05,
                laser_pulse_noise_pct=1.2,
                seed=seed,
            )
            # When OS3L virtual grid <= ~30 nm, blend slightly toward target to represent sub-grid OPC fidelity
            if profile.virtual_grid_nm <= 30.0:
                eff_mask_np = np.clip(0.5 * eff_mask_np + 0.5 * target_np, 0.0, 1.0)
        elif profile.enable_os3l and profile.oblique_k >= 2:
            eff_mask_np = simulate_oblique_scan_mask(
                target_np,
                pixel_size_nm=px_nm,
                native_pixel_nm=profile.native_pixel_nm,
                oblique_k=profile.oblique_k,
                encoder_jitter_nm=min(profile.stage_tracking_1s_nm, 25.0),
                dead_mirror_rate_pct=0.10,
                laser_pulse_noise_pct=2.0,
                seed=seed,
            )
        else:
            eff_mask_np = simulate_static_stitch_mask(
                target_np,
                pixel_size_nm=px_nm,
                native_pixel_nm=profile.native_pixel_nm,
            )
    else:
        eff_mask_np = target_np.copy()

    def _aerial_and_resist(mask_t: torch.Tensor, dz_nm: float) -> tuple[torch.Tensor, torch.Tensor]:
        aerial_clean = engine.compute_aerial_image_torch(
            mask_t=mask_t,
            sx_pts=sx,
            sy_pts=sy,
            weights=w_s,
            defocus_nm=dz_nm,
            polarization="Unpolarized",
            imaging_model="Vector",
            zernike_coeffs_waves=z_waves,
        )
        # Optical flare DC pedestal
        aerial = (1.0 - flare_f) * aerial_clean + flare_f * torch.mean(aerial_clean)
        resist = krf_car_resist_torch(
            aerial,
            pixel_size_nm=px_nm,
            c_dill=r_params["c_dill"],
            sigma_diff_nm=r_params["sigma_diff_nm"],
            dev_threshold=r_params["dev_threshold"],
            dev_steepness=r_params["dev_steepness"],
            amc_nh3_ppb=r_params["amc_nh3_ppb"],
            ped_minutes=r_params["ped_minutes"],
        )
        return aerial, resist

    # 3. Evaluate raw nominal aerial + resist + SEM
    with torch.no_grad():
        eff_t = torch.tensor(eff_mask_np, dtype=torch.float32, device=engine.device)
        raw_aer_t, raw_res_t = _aerial_and_resist(eff_t, float(defocus_nm))
        raw_aer_np = raw_aer_t.cpu().numpy().astype(np.float64)
        raw_res_np = raw_res_t.cpu().numpy().astype(np.float64)

    i_max, i_min = float(np.max(raw_aer_np)), float(np.min(raw_aer_np))
    contrast = float((i_max - i_min) / max(1e-9, i_max + i_min))

    t_fg, t_holes = compute_topological_counts(target_np >= 0.5)
    r_fg, r_holes = compute_topological_counts(raw_res_np >= 0.5)
    raw_topo_status, raw_topo_ok = _classify_topology(
        t_fg, t_holes, r_fg, r_holes, float(np.mean(raw_res_np >= 0.5)), contrast
    )
    raw_epe_nm = float(_mean_epe_nm(target_np, raw_res_np, px_nm))
    epe_gate_nm = float(max(10.0, 0.08 * design.recommended_min_cd_nm))

    raw_sem = synthesize_sem_image(raw_res_np, threshold=0.50, steepness=22.0, seed=seed)

    # 4. Optional PyTorch AI DILT Repair (capped at PUBLIC_MAX_DILT_ITERS)
    dilt_mask_np: np.ndarray | None = None
    dilt_res_np: np.ndarray | None = None
    dilt_sem: np.ndarray | None = None
    dilt_fg = 0
    dilt_holes = 0
    dilt_topo_status = "N/A"
    dilt_topo_ok = False
    post_epe_nm: float | None = None
    loss_hist: list[float] = []

    if run_dilt:
        target_t = torch.tensor(target_np, dtype=torch.float32, device=engine.device)
        dil_iters = max(2, int(round(40.0 / max(1.0, px_nm))))
        t_bin = target_np >= 0.5
        gap_np = (binary_dilation(t_bin, iterations=dil_iters) & (~t_bin)).astype(np.float32)
        gap_t = torch.tensor(gap_np, dtype=torch.float32, device=engine.device)

        logits = torch.where(target_t >= 0.5, torch.tensor(1.5), torch.tensor(-1.5)).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=0.18)
        pvb_dz = float(min(180.0, 0.28 * profile.theoretical_dof_nm()))

        for _ in range(n_iters):
            opt.zero_grad()
            m_cur = torch.sigmoid(logits)
            _, r_nom = _aerial_and_resist(m_cur, float(defocus_nm))
            _, r_pos = _aerial_and_resist(m_cur, float(defocus_nm + pvb_dz))
            _, r_neg = _aerial_and_resist(m_cur, float(defocus_nm - pvb_dz))
            loss = (
                torch.mean((r_nom - target_t) ** 2)
                + 0.35 * torch.mean((r_pos - r_neg) ** 2)
                + 0.50 * torch.mean(gap_t * (r_nom**2))
                + 0.005 * torch.mean(m_cur * (1.0 - m_cur))
            )
            loss.backward()
            opt.step()
            loss_hist.append(float(loss.item()))

        with torch.no_grad():
            dilt_mask_np = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
            dilt_aer_t, dilt_res_t = _aerial_and_resist(torch.sigmoid(logits), float(defocus_nm))
            dilt_res_np = dilt_res_t.cpu().numpy().astype(np.float64)
            d_aer_np = dilt_aer_t.cpu().numpy().astype(np.float64)
            d_contrast = float((np.max(d_aer_np) - np.min(d_aer_np)) / max(1e-9, np.max(d_aer_np) + np.min(d_aer_np)))

        dilt_fg, dilt_holes = compute_topological_counts(dilt_res_np >= 0.5)
        dilt_topo_status, dilt_topo_ok = _classify_topology(
            t_fg, t_holes, dilt_fg, dilt_holes, float(np.mean(dilt_res_np >= 0.5)), d_contrast
        )
        post_epe_nm = float(_mean_epe_nm(target_np, dilt_res_np, px_nm))
        dilt_sem = synthesize_sem_image(dilt_res_np, threshold=0.50, steepness=22.0, seed=seed)

    # 5. BARC TMM Standing-Wave Check at Active Wavelength & NA
    cfg_tmm_probe = Exp08Config(
        wavelength_nm=profile.wavelength_nm,
        na_image=min(0.92, profile.na_image),
        substrate_name=substrate_name,
        barc_thickness_nm=0.0,
    )
    barc_probe = run_barc_tmm_8a(cfg_tmm_probe)
    if barc_enabled:
        opt_d = barc_probe.opt_barc_1st_min_nm if profile.wavelength_nm > 300.0 else barc_probe.opt_barc_2nd_min_nm
        barc_res = run_barc_tmm_8a(cfg_tmm_probe.model_copy(update={"barc_thickness_nm": float(opt_d)}))
        barc_used = float(opt_d)
    else:
        barc_res = barc_probe
        barc_used = 0.0

    # 6. Physical Rayleigh Cutoff & Verdict Assignment
    # Partially coherent pitch limit = wavelength / ((1 + sigma_out) * NA) -> half-pitch = pitch / 2
    sigma_eff = max(0.3, float(profile.sigma_out))
    rayleigh_cutoff_pitch = profile.wavelength_nm / ((1.0 + sigma_eff) * profile.na_image)
    rayleigh_cutoff_half_pitch = 0.5 * rayleigh_cutoff_pitch

    active_topo_ok = dilt_topo_ok if run_dilt else raw_topo_ok
    active_epe = post_epe_nm if (run_dilt and post_epe_nm is not None) else raw_epe_nm

    if contrast < 0.10 or (design.recommended_min_cd_nm < 0.85 * rayleigh_cutoff_half_pitch and not active_topo_ok):
        verdict = "BEYOND MACHINE RESOLUTION LIMIT"
        verdict_status: GateStatus = "FAIL"
    elif run_dilt:
        if dilt_topo_ok and active_epe <= epe_gate_nm:
            verdict = "PRINTABLE (PASS)"
            verdict_status = "PASS"
        elif dilt_topo_ok:
            verdict = "REQUIRES AI DILT REPAIR"
            verdict_status = "MARGINAL"
        else:
            verdict = "BEYOND MACHINE RESOLUTION LIMIT"
            verdict_status = "FAIL"
    else:
        if raw_topo_ok and raw_epe_nm <= epe_gate_nm:
            verdict = "PRINTABLE (PASS)"
            verdict_status = "PASS"
        elif design.recommended_min_cd_nm >= 0.85 * rayleigh_cutoff_half_pitch:
            verdict = "REQUIRES AI DILT REPAIR"
            verdict_status = "MARGINAL"
        else:
            verdict = "BEYOND MACHINE RESOLUTION LIMIT"
            verdict_status = "FAIL"

    gates: dict[str, GateStatus] = {
        "verdict": verdict_status,
        "topology": "PASS" if active_topo_ok else "FAIL",
        "epe": evaluate_gate_max(active_epe, epe_gate_nm),
        "contrast": evaluate_gate_min(contrast, 0.25),
        "barc_reflectivity": evaluate_gate_max(barc_res.r_sub_current_pct, 1.0) if barc_enabled else "MARGINAL",
    }

    return PrintabilityAuditResult(
        machine_id=profile.preset_id,
        machine_name=profile.display_name,
        design_name=design.name,
        target_mask=target_np,
        effective_input_mask=eff_mask_np,
        raw_aerial=raw_aer_np,
        raw_resist=raw_res_np,
        raw_sem=raw_sem,
        source_mode_used=str(src_mode),
        pupil_source_map=src_map,
        target_fg_count=t_fg,
        target_hole_count=t_holes,
        raw_fg_count=r_fg,
        raw_hole_count=r_holes,
        raw_topology_status=raw_topo_status,
        raw_epe_nm=raw_epe_nm,
        epe_gate_nm=epe_gate_nm,
        aerial_contrast=contrast,
        dilt_ran=bool(run_dilt),
        dilt_mask=dilt_mask_np,
        dilt_resist=dilt_res_np,
        dilt_sem=dilt_sem,
        dilt_fg_count=dilt_fg,
        dilt_hole_count=dilt_holes,
        dilt_topology_status=dilt_topo_status,
        post_dilt_epe_nm=post_epe_nm,
        loss_history=loss_hist,
        barc_result=barc_res,
        barc_reflectivity_pct=barc_res.r_sub_current_pct,
        swing_ratio_pct=barc_res.swing_ratio_with_barc_pct if barc_enabled else barc_res.swing_ratio_no_barc_pct,
        barc_thickness_used_nm=barc_used,
        verdict=verdict,
        verdict_status=verdict_status,
        rayleigh_cutoff_pitch_nm=rayleigh_cutoff_pitch,
        gate_statuses=gates,
    )


def compare_design_across_all_presets(
    design: DesignSpec,
    run_dilt_on_feasible: bool = True,
) -> list[dict[str, Any]]:
    """Run standardized printability audit for one DesignSpec across all 4 machine presets."""
    rows: list[dict[str, Any]] = []
    for pid, prof in load_all_machine_presets().items():
        # First audit raw nominal printability; only invoke AI DILT when within diffraction reach AND raw needs repair
        res_raw = run_printability_audit(
            profile=prof,
            design=design,
            source_mode_override="Auto",
            run_dilt=False,
            barc_enabled=True,
        )
        cutoff_hp = 0.5 * (prof.wavelength_nm / ((1.0 + max(0.3, prof.sigma_out)) * prof.na_image))
        needs_dilt = res_raw.verdict == "REQUIRES AI DILT REPAIR" or (
            res_raw.verdict_status != "PASS" and design.recommended_min_cd_nm >= 0.85 * cutoff_hp
        )
        if run_dilt_on_feasible and needs_dilt:
            res = run_printability_audit(
                profile=prof,
                design=design,
                source_mode_override="Auto",
                run_dilt=True,
                dilt_iters=55,
                barc_enabled=True,
            )
        else:
            res = res_raw
        active_epe = res.post_dilt_epe_nm if (res.dilt_ran and res.post_dilt_epe_nm is not None) else res.raw_epe_nm
        active_topo = res.dilt_topology_status if res.dilt_ran else res.raw_topology_status
        rows.append(
            {
                "Preset ID": pid,
                "Machine": prof.display_name,
                "BOM ($)": f"${prof.total_bom_usd():,.0f}",
                "Wavelength (nm)": prof.wavelength_nm,
                "NA": prof.na_image,
                "Resolution Limit (nm)": round(prof.min_dense_cd_nm(), 1),
                "Raw EPE (nm)": round(res.raw_epe_nm, 2),
                "Active EPE (nm)": round(active_epe, 2),
                "Topology": active_topo,
                "Contrast": round(res.aerial_contrast, 3),
                "Verdict": res.verdict,
                "Status": res.verdict_status,
            }
        )
    return rows
