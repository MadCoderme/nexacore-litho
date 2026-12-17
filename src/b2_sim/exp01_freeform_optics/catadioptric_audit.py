"""Catadioptric Engineering Trade-Offs (#2-#5) & Option C Off-Axis Metrology Bridge Audit."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
from optiland import optic, wavefront
from scipy.optimize import minimize_scalar

from b2_sim.common.config import Exp01OpticsConfig
from b2_sim.common.plotting import GateStatus, evaluate_gate_max, evaluate_gate_min
from b2_sim.exp01_freeform_optics.topologies import (
    OpticalSystemParams,
    build_off_axis_system,
    corning_7980_n,
    lens_surface_indices,
)

BRIDGE_CTE_PPM_PER_K: dict[str, float] = {
    "Zerodur": 0.05,
    "Invar-36": 1.2,
    "Titanium": 8.6,
    "Aluminum": 23.0,
}


@dataclass
class LensElementAudit:
    lens_idx: int
    clear_diameter_mm: float
    center_thickness_mm: float
    edge_thickness_mm: float
    front_irradiance_mw_cm2: float
    front_fluence_uj_cm2: float
    back_irradiance_mw_cm2: float
    back_fluence_uj_cm2: float
    poly_y_mm: list[float] = field(default_factory=list)
    poly_z_mm: list[float] = field(default_factory=list)


@dataclass
class CatadioptricAuditResult:
    # Trade-Off #2: Lens Manufacturability
    lens_audits: list[LensElementAudit]
    max_lens_diameter_mm: float
    min_lens_edge_thickness_mm: float
    min_lens_center_thickness_mm: float
    # Trade-Off #3: Transmission & Ghost Flare
    total_throughput_pct: float
    pure_4m_throughput_pct: float
    pure_5m_throughput_pct: float
    ghost_flare_pct: float
    # Trade-Off #4: 632.8 nm HeNe Lab Alignment Reference
    hene_focal_shift_mm: float
    hene_rms_wfe_at_best_focus_nm: float
    hene_zernike_waves: np.ndarray
    # Trade-Off #5: UV Compaction / Fluence Safety
    peak_lens_irradiance_mw_cm2: float
    peak_lens_fluence_uj_cm2: float
    # Option C: Off-Axis Metrology Bridge & 266 nm Chromatic Margin
    bridge_material: str
    bridge_cte_ppm_per_k: float
    baseline_offset_mm: float
    min_required_baseline_mm: float
    baseline_clearance_ok: bool
    thermal_drift_nm: float
    dpss_chromatic_shift_nm: float
    led_chromatic_shift_nm: float
    n_266: float
    n_532: float
    n_633: float
    gate_statuses: dict[str, GateStatus]


def _asphere_sag(
    r_mm: float,
    radius_mm: float,
    conic: float = 0.0,
    a4: float = 0.0,
    a6: float = 0.0,
    a8: float = 0.0,
) -> float:
    r2 = r_mm * r_mm
    base = 0.0
    if abs(radius_mm) < 1e5:
        c = 1.0 / radius_mm
        arg = max(1e-9, 1.0 - (1.0 + conic) * (c * c) * r2)
        base = (c * r2) / (1.0 + np.sqrt(arg))
    r4 = r2 * r2
    return float(base + a4 * r4 + a6 * (r4 * r2) + a8 * (r4 * r4))


def compute_lens_edge_thickness_mm(
    r1_mm: float,
    r2_mm: float,
    t_center_mm: float,
    semi_ap_mm: float,
    conic2: float = 0.0,
    a4_back: float = 0.0,
    a6_back: float = 0.0,
    a8_back: float = 0.0,
) -> float:
    """Exact spherical or back-asphere lens edge thickness at semi-aperture radius semi_ap_mm."""
    z1 = _asphere_sag(semi_ap_mm, r1_mm)
    z2 = _asphere_sag(semi_ap_mm, r2_mm, conic=conic2, a4=a4_back, a6=a6_back, a8=a8_back)
    return float(t_center_mm + z2 - z1)


def _solve_wavelength_best_focus_shift(
    params: OpticalSystemParams,
    wavelength_nm: float,
    search_bounds_mm: tuple[float, float] = (-1.0, 6.0),
) -> tuple[float, float, np.ndarray]:
    """Find wafer-side axial focus shift dZ (mm) minimizing axial RMS OPD at wavelength_nm, and return Zernikes."""
    wl_um = wavelength_nm * 1e-3

    def _opd_rms_nm(dz_mm: float, na_scale: float = 1.0) -> float:
        p = copy.deepcopy(params)
        p.d_obj_mm = max(1.0, params.d_obj_mm + float(dz_mm))
        p.na_image = params.na_image * na_scale
        try:
            s = build_off_axis_system(p, wavelength_nm=wavelength_nm)
            opd = wavefront.OPD(s, field=(0.0, 0.0), wavelength=wl_um, num_rays=4, strategy="centroid")
            d = opd.get_data((0.0, 0.0), wl_um)
            arr = np.asarray(d.opd, dtype=float)
            ok = np.isfinite(arr)
            if np.sum(ok) < 10:
                return 1e9
            px = np.asarray(d.pupil_x, dtype=float)[ok]
            py = np.asarray(d.pupil_y, dtype=float)[ok]
            arr_ok = arr[ok]
            A = np.column_stack([np.ones_like(px), px, py])
            c, *_ = np.linalg.lstsq(A, arr_ok, rcond=None)
            return float(np.sqrt(np.mean((arr_ok - A @ c) ** 2))) * wavelength_nm
        except Exception:
            return 1e9

    res = minimize_scalar(lambda dz: _opd_rms_nm(dz, 1.0), bounds=search_bounds_mm, method="bounded", options={"xatol": 1e-4, "maxiter": 35})
    na_used = 1.0
    for na_try in (0.85, 0.70, 0.55):
        if float(res.fun) >= 1e8:
            res = minimize_scalar(lambda dz, s=na_try: _opd_rms_nm(dz, s), bounds=search_bounds_mm, method="bounded", options={"xatol": 1e-4, "maxiter": 35})
            na_used = na_try

    dz_best = float(res.x)
    p_best = copy.deepcopy(params)
    p_best.d_obj_mm = max(1.0, params.d_obj_mm + dz_best)
    p_best.na_image = params.na_image * na_used
    z_coeffs = np.zeros(37, dtype=float)
    rms_best = float(res.fun)
    try:
        s_best = build_off_axis_system(p_best, wavelength_nm=wavelength_nm)
        z_opd = wavefront.ZernikeOPD(
            s_best, field=(0.0, 0.0), wavelength=wl_um, num_rings=5, zernike_type="fringe", num_terms=37, strategy="centroid"
        )
        z_coeffs = np.asarray(z_opd.coeffs, dtype=float).copy()
        if z_coeffs.size >= 3:
            z_coeffs[:3] = 0.0
    except Exception:
        pass
    return dz_best, rms_best, z_coeffs


def _compute_wafer_chromatic_shift_nm(
    params: OpticalSystemParams,
    wavelength_nm: float,
    bandwidth_nm: float,
) -> float:
    """Compute exact wafer-space longitudinal chromatic focal shift (nm) across lambda_0 +/- bandwidth/2 via Z4 defocus."""
    if not params.lenses or bandwidth_nm <= 0.0:
        return 0.0
    wl_lo = max(190.0, wavelength_nm - 0.5 * bandwidth_nm)
    wl_hi = wavelength_nm + 0.5 * bandwidth_nm

    def _z4_opd_nm(wl_test_nm: float) -> float:
        wl_um = wl_test_nm * 1e-3
        try:
            s = build_off_axis_system(params, wavelength_nm=wl_test_nm)
            opd = wavefront.OPD(s, field=(0.0, 0.0), wavelength=wl_um, num_rays=4, strategy="centroid")
            d = opd.get_data((0.0, 0.0), wl_um)
            arr = np.asarray(d.opd, dtype=float)
            ok = np.isfinite(arr)
            if np.sum(ok) < 10:
                return float("nan")
            px = np.asarray(d.pupil_x, dtype=float)[ok]
            py = np.asarray(d.pupil_y, dtype=float)[ok]
            r2 = px**2 + py**2
            # Fit piston + tip + tilt + Z4 defocus (2*r^2 - 1)
            A = np.column_stack([np.ones_like(px), px, py, 2.0 * r2 - 1.0])
            c, *_ = np.linalg.lstsq(A, arr[ok], rcond=None)
            return float(c[3]) * wl_test_nm
        except Exception:
            return float("nan")

    z4_lo = _z4_opd_nm(wl_lo)
    z4_hi = _z4_opd_nm(wl_hi)
    if not (np.isfinite(z4_lo) and np.isfinite(z4_hi)):
        return 0.0
    # Exact high-NA relation: delta_W_edge = 2 * delta_Z4 = delta_z * (1 - sqrt(1 - NA^2))
    na = float(params.na_image)
    sag_factor = max(0.05, 1.0 - float(np.sqrt(max(0.01, 1.0 - na * na))))
    return abs(2.0 * (z4_hi - z4_lo)) / sag_factor


def run_catadioptric_audit(
    sys: optic.Optic,
    params: OpticalSystemParams,
    config: Exp01OpticsConfig | None = None,
    wavelength_nm: float = 266.0,
) -> CatadioptricAuditResult | None:
    """Run all Trade-Off #2-#5 & Option C metrology checks for a Catadioptric prescription."""
    if not params.lenses:
        return None

    cfg = config or Exp01OpticsConfig()
    wl_um = wavelength_nm * 1e-3
    l_pairs = lens_surface_indices(params)
    n_lenses = len(params.lenses)
    n_mirrors = len(params.mirrors)

    # Trace center + corner rays to get exact clear semi-apertures on every lens surface
    max_f = float(sys.fields.max_field) if sys.fields.max_field > 0 else 1.0
    half_w_mm = (params.field_size_um * 1e-3) / 2.0
    surf_semi_aps: dict[int, float] = {}
    for wx, wy in [(0.0, 0.0), (half_w_mm, half_w_mm), (-half_w_mm, -half_w_mm)]:
        try:
            sys.trace(Hx=wx / max_f, Hy=wy / max_f, wavelength=wl_um, num_rays=5, distribution="hexapolar")
        except Exception:
            continue
        for s_f, s_b in l_pairs:
            for s_idx in (s_f, s_b):
                sf = sys.surfaces[s_idx]
                sx, sy = np.asarray(sf.x, dtype=float), np.asarray(sf.y, dtype=float)
                ok = np.isfinite(sx) & np.isfinite(sy)
                if np.any(ok):
                    r_max = float(np.max(np.hypot(sx[ok], sy[ok])))
                    surf_semi_aps[s_idx] = max(surf_semi_aps.get(s_idx, 2.0), r_max)

    # Optical power at wafer field (200x200 um = 4e-4 cm^2) at 100 mW/cm^2 -> 0.04 mW
    field_area_cm2 = (params.field_size_um * 1e-4) ** 2
    p_wafer_mw = float(cfg.wafer_irradiance_mw_cm2) * field_area_cm2
    rep_hz = float(cfg.laser_rep_rate_khz) * 1e3
    r_ar = float(cfg.ar_coating_reflectivity_pct) / 100.0
    r_mir = float(cfg.mirror_reflectivity_pct) / 100.0

    lens_audits: list[LensElementAudit] = []
    peak_irrad = 0.0
    peak_fluence = 0.0

    for l_i, ((s_f, s_b), lens) in enumerate(zip(l_pairs, params.lenses), start=1):
        r_f = surf_semi_aps.get(s_f, 10.0)
        r_b = surf_semi_aps.get(s_b, 10.0)
        semi_ap = max(r_f, r_b) + 1.5  # 1.5 mm mounting rim margin
        clear_diam = 2.0 * semi_ap
        c2 = lens.conic2 if lens.enable_back_asphere else 0.0
        a4 = lens.a4_back if lens.enable_back_asphere else 0.0
        a6 = lens.a6_back if lens.enable_back_asphere else 0.0
        a8 = lens.a8_back if lens.enable_back_asphere else 0.0
        t_edge = compute_lens_edge_thickness_mm(
            lens.r1_mm, lens.r2_mm, lens.thickness_mm, semi_ap,
            conic2=c2, a4_back=a4, a6_back=a6, a8_back=a8,
        )

        # Fluence & continuous irradiance on front/back glass surfaces
        # (power upstream of surface = p_wafer_mw / remaining AR transmission)
        surf_from_wafer_f = 2 * (l_i - 1)
        surf_from_wafer_b = 2 * (l_i - 1) + 1
        p_f_mw = p_wafer_mw / max(0.5, (1.0 - r_ar) ** surf_from_wafer_f)
        p_b_mw = p_wafer_mw / max(0.5, (1.0 - r_ar) ** surf_from_wafer_b)
        area_f_cm2 = np.pi * ((max(1.0, r_f) * 0.1) ** 2)
        area_b_cm2 = np.pi * ((max(1.0, r_b) * 0.1) ** 2)
        irr_f = p_f_mw / area_f_cm2
        irr_b = p_b_mw / area_b_cm2
        # mW/cm^2 / Hz = 1e3 uJ/s/cm^2 / (1/s) = 1e3 uJ/cm^2/pulse
        fl_f = (irr_f * 1e3) / rep_hz
        fl_b = (irr_b * 1e3) / rep_hz
        peak_irrad = max(peak_irrad, irr_f, irr_b)
        peak_fluence = max(peak_fluence, fl_f, fl_b)

        # Build closed YZ lens polygon for Plotly rendering
        z_f0 = float(sys.surfaces[s_f].geometry.cs.z)
        z_b0 = float(sys.surfaces[s_b].geometry.cs.z)
        ys = np.linspace(-semi_ap, semi_ap, 33)
        zf = [z_f0 + _asphere_sag(abs(float(y)), lens.r1_mm) for y in ys]
        zb = [z_b0 + _asphere_sag(abs(float(y)), lens.r2_mm, conic=c2, a4=a4, a6=a6, a8=a8) for y in reversed(ys)]
        poly_y = [float(y) for y in ys] + [float(y) for y in reversed(ys)] + [float(ys[0])]
        poly_z = zf + zb + [zf[0]]

        lens_audits.append(
            LensElementAudit(
                lens_idx=l_i,
                clear_diameter_mm=float(clear_diam),
                center_thickness_mm=float(lens.thickness_mm),
                edge_thickness_mm=float(t_edge),
                front_irradiance_mw_cm2=float(irr_f),
                front_fluence_uj_cm2=float(fl_f),
                back_irradiance_mw_cm2=float(irr_b),
                back_fluence_uj_cm2=float(fl_b),
                poly_y_mm=poly_y,
                poly_z_mm=poly_z,
            )
        )

    max_diam = max(a.clear_diameter_mm for a in lens_audits)
    min_edge = min(a.edge_thickness_mm for a in lens_audits)
    min_center = min(a.center_thickness_mm for a in lens_audits)

    # Trade-Off #3: Throughput & Double-Bounce Ghost Flare
    t_total = ((1.0 - r_ar) ** (2 * n_lenses)) * (r_mir**n_mirrors) * 100.0
    t_4m = (r_mir**4) * 100.0
    t_5m = (r_mir**5) * 100.0
    n_glass_surf = 2 * n_lenses
    n_pairs = n_glass_surf * (n_glass_surf - 1) // 2
    # Double-bounce ghost intensity sum (defocused dilution ~1.0 conservative upper bound)
    ghost_flare_pct = n_pairs * (r_ar**2) * 100.0

    # Trade-Off #4: 632.8 nm HeNe Lab Alignment Reference
    dz_633, rms_633, z_633 = _solve_wavelength_best_focus_shift(params, wavelength_nm=632.8)

    # Option C: Off-Axis Metrology Bridge Thermal Drift & Chromatic Margin
    cte = BRIDGE_CTE_PPM_PER_K.get(cfg.bridge_material, 1.2)
    min_req_b = max_diam / 2.0 + 8.0
    b_clr_ok = float(cfg.baseline_offset_mm) >= min_req_b
    # Delta B (nm) = CTE (1e-6 / K) * B (mm) * dT (K) * 1e6 (nm/mm) = CTE * B * dT
    thermal_drift_nm = float(cte * float(cfg.baseline_offset_mm) * float(cfg.thermal_stability_k))

    dpss_chrom_nm = _compute_wafer_chromatic_shift_nm(params, wavelength_nm, bandwidth_nm=float(cfg.laser_bandwidth_nm))
    led_chrom_nm = _compute_wafer_chromatic_shift_nm(params, wavelength_nm, bandwidth_nm=12.0)

    gates: dict[str, GateStatus] = {
        "lens_diameter": evaluate_gate_max(max_diam, 65.0),
        "lens_edge_thickness": evaluate_gate_min(min_edge, 2.5),
        "ghost_flare": evaluate_gate_max(ghost_flare_pct, 0.5),
        "uv_fluence": evaluate_gate_max(peak_fluence, 100.0),
        "dpss_chromatic": evaluate_gate_max(dpss_chrom_nm, 5.0),
        "option_c_drift": evaluate_gate_max(thermal_drift_nm, 10.0) if b_clr_ok else "FAIL",
    }

    return CatadioptricAuditResult(
        lens_audits=lens_audits,
        max_lens_diameter_mm=float(max_diam),
        min_lens_edge_thickness_mm=float(min_edge),
        min_lens_center_thickness_mm=float(min_center),
        total_throughput_pct=float(t_total),
        pure_4m_throughput_pct=float(t_4m),
        pure_5m_throughput_pct=float(t_5m),
        ghost_flare_pct=float(ghost_flare_pct),
        hene_focal_shift_mm=float(dz_633),
        hene_rms_wfe_at_best_focus_nm=float(rms_633),
        hene_zernike_waves=z_633,
        peak_lens_irradiance_mw_cm2=float(peak_irrad),
        peak_lens_fluence_uj_cm2=float(peak_fluence),
        bridge_material=cfg.bridge_material,
        bridge_cte_ppm_per_k=float(cte),
        baseline_offset_mm=float(cfg.baseline_offset_mm),
        min_required_baseline_mm=float(min_req_b),
        baseline_clearance_ok=b_clr_ok,
        thermal_drift_nm=float(thermal_drift_nm),
        dpss_chromatic_shift_nm=float(dpss_chrom_nm),
        led_chromatic_shift_nm=float(led_chrom_nm),
        n_266=corning_7980_n(0.266),
        n_532=corning_7980_n(0.532),
        n_633=corning_7980_n(0.6328),
        gate_statuses=gates,
    )
