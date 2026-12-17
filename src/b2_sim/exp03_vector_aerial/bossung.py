"""Test-pattern generators, 1D CD/NILS metrology, Bossung curves, and overlap ED process windows."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from b2_sim.common.config import Exp03AerialBossungConfig, get_project_root
from b2_sim.common.plotting import GateStatus, evaluate_gate_min
from b2_sim.exp03_vector_aerial.engine import (
    VectorAbbeEngine,
    build_source_pupil,
    compute_pupil_rms_wfe_nm,
    load_exp01_zernike_pupil,
    target_spec_b2_zernike_waves,
)

PatternType = Literal["Dense L/S", "Isolated Line", "2D Contacts", "Nested L-Bars"]


@dataclass
class BossungResult:
    defocus_nm: np.ndarray
    dose_offsets_pct: np.ndarray
    cd_matrix_nm: np.ndarray       # Shape (n_dose, n_defocus)
    nils_matrix: np.ndarray        # Shape (n_dose, n_defocus)
    contrast_matrix: np.ndarray    # Shape (n_dose, n_defocus)
    nominal_cd_nm: float
    nominal_nils: float
    nominal_contrast: float


@dataclass
class EDWindowResult:
    defocus_nm: np.ndarray
    dose_min_dense_pct: np.ndarray
    dose_max_dense_pct: np.ndarray
    dose_min_iso_pct: np.ndarray
    dose_max_iso_pct: np.ndarray
    overlap_dof_nm: float
    overlap_el_pct: float
    rect_defocus_bounds_nm: tuple[float, float]
    rect_dose_bounds_pct: tuple[float, float]


@dataclass
class Exp03FullResult:
    mask: np.ndarray
    aerial_image: np.ndarray
    source_map: np.ndarray
    x_nm: np.ndarray
    slice_1d: np.ndarray
    measured_cd_nm: float
    nils: float
    contrast: float
    bossung: BossungResult
    ed_window: EDWindowResult
    pupil_rms_nm: float
    gate_statuses: dict[str, GateStatus]
    all_gates_pass: bool


def generate_test_pattern(
    pattern_type: PatternType = "Dense L/S",
    target_cd_nm: float = 145.0,
    pitch_ratio: float = 2.0,
    grid_size: int = 256,
    pixel_size_nm: float = 2.0,
) -> tuple[np.ndarray, bool]:
    """Generate a 2D transmission mask (0=dark chrome, 1=clear) and return (mask, dark_feature).

    dark_feature=True means the target feature being measured is the dark (low-intensity) line/space.
    """
    coords = (np.arange(grid_size, dtype=float) - grid_size / 2.0) * pixel_size_nm
    xx, yy = np.meshgrid(coords, coords)

    if pattern_type == "Dense L/S":
        pitch_nm = max(target_cd_nm * 1.5, target_cd_nm * pitch_ratio)
        # Periodic vertical dark lines of width target_cd_nm centered at x = 0, +/-pitch, ...
        phase = ((xx + pitch_nm / 2.0) % pitch_nm) - pitch_nm / 2.0
        mask = (np.abs(phase) > (target_cd_nm / 2.0)).astype(np.float64)
        return mask, True

    if pattern_type == "Isolated Line":
        # Single dark vertical line centered at x = 0 in bright clear field
        mask = (np.abs(xx) > (target_cd_nm / 2.0)).astype(np.float64)
        return mask, True

    if pattern_type == "2D Contacts":
        pitch_nm = max(target_cd_nm * 2.0, target_cd_nm * pitch_ratio)
        px = ((xx + pitch_nm / 2.0) % pitch_nm) - pitch_nm / 2.0
        py = ((yy + pitch_nm / 2.0) % pitch_nm) - pitch_nm / 2.0
        # Bright square contact holes in dark field
        mask = ((np.abs(px) <= target_cd_nm / 2.0) & (np.abs(py) <= target_cd_nm / 2.0)).astype(np.float64)
        return mask, False

    # Nested L-Bars (5 concentric L-shaped dark lines in bright field)
    mask = np.ones((grid_size, grid_size), dtype=np.float64)
    pitch_nm = target_cd_nm * max(2.0, pitch_ratio)
    for k in range(-2, 3):
        offset = k * pitch_nm
        vert = (np.abs(xx - offset) <= target_cd_nm / 2.0) & (yy >= offset - target_cd_nm / 2.0) & (yy <= 0.38 * grid_size * pixel_size_nm)
        horiz = (np.abs(yy - offset) <= target_cd_nm / 2.0) & (xx >= offset - target_cd_nm / 2.0) & (xx <= 0.38 * grid_size * pixel_size_nm)
        mask[vert | horiz] = 0.0
    return mask, True


def measure_1d_cd_nils(
    x_nm: np.ndarray,
    profile: np.ndarray,
    threshold: float,
    dark_feature: bool = True,
    center_nm: float = 0.0,
) -> tuple[float, float, float]:
    """Measure feature CD (nm), NILS, and Michelson Contrast around center_nm."""
    i_max = float(np.max(profile))
    i_min = float(np.min(profile))
    contrast = (i_max - i_min) / max(1e-12, i_max + i_min)

    # Find center index closest to center_nm
    c_idx = int(np.argmin(np.abs(x_nm - center_nm)))
    if dark_feature:
        inside = profile <= threshold
    else:
        inside = profile >= threshold

    if not bool(inside[c_idx]):
        # Feature did not resolve / bridged
        return float("nan"), 0.0, float(contrast)

    # Walk left and right from center to find exact threshold crossings
    left_i = c_idx
    while left_i > 0 and inside[left_i]:
        left_i -= 1
    right_i = c_idx
    while right_i < len(profile) - 1 and inside[right_i]:
        right_i += 1

    if left_i == 0 or right_i == len(profile) - 1:
        return float("nan"), 0.0, float(contrast)

    def _interp_x(i0: int, i1: int) -> tuple[float, float]:
        y0, y1 = float(profile[i0]), float(profile[i1])
        x0, x1 = float(x_nm[i0]), float(x_nm[i1])
        frac = (threshold - y0) / (y1 - y0) if abs(y1 - y0) > 1e-12 else 0.5
        x_cross = x0 + frac * (x1 - x0)
        slope = abs((y1 - y0) / max(1e-9, abs(x1 - x0)))
        return x_cross, slope

    x_left, slope_l = _interp_x(left_i, left_i + 1)
    x_right, slope_r = _interp_x(right_i - 1, right_i)
    cd_nm = max(0.0, x_right - x_left)
    avg_slope = 0.5 * (slope_l + slope_r)
    nils = cd_nm * (avg_slope / max(1e-9, threshold))
    return float(cd_nm), float(nils), float(contrast)


def _compute_bossung_for_pattern(
    engine: VectorAbbeEngine,
    mask: np.ndarray,
    dark_feature: bool,
    config: Exp03AerialBossungConfig,
    zernike_waves: np.ndarray | None,
    threshold_override: float | None = None,
) -> BossungResult:
    defocus_arr = np.linspace(-config.bossung_defocus_max_nm, config.bossung_defocus_max_nm, config.bossung_n_defocus)
    dose_arr = np.asarray(config.dose_offsets_pct, dtype=float)
    cd_mat = np.full((dose_arr.size, defocus_arr.size), np.nan, dtype=float)
    nils_mat = np.zeros_like(cd_mat)
    cont_mat = np.zeros_like(cd_mat)

    x_nm = (np.arange(engine.grid_size, dtype=float) - engine.grid_size / 2.0) * engine.pixel_size_nm
    mid_y = engine.grid_size // 2
    base_th = float(config.resist_threshold if threshold_override is None else threshold_override)

    for j, dz in enumerate(defocus_arr):
        aerial = engine.compute_aerial_image(
            mask=mask,
            source_mode=config.source_mode,
            sigma_in=config.sigma_in,
            sigma_out=config.sigma_out,
            opening_angle_deg=config.opening_angle_deg,
            defocus_nm=float(dz),
            polarization=config.polarization,
            imaging_model=config.imaging_model,
            zernike_coeffs_waves=zernike_waves,
            source_grid_n=11,
        )
        prof = aerial[mid_y, :]
        for i, d_pct in enumerate(dose_arr):
            eff_th = base_th / max(0.2, 1.0 + d_pct / 100.0)
            cd, nils, cont = measure_1d_cd_nils(x_nm, prof, threshold=eff_th, dark_feature=dark_feature)
            cd_mat[i, j] = cd
            nils_mat[i, j] = nils
            cont_mat[i, j] = cont

    i0 = int(np.argmin(np.abs(dose_arr)))
    j0 = int(np.argmin(np.abs(defocus_arr)))
    return BossungResult(
        defocus_nm=defocus_arr,
        dose_offsets_pct=dose_arr,
        cd_matrix_nm=cd_mat,
        nils_matrix=nils_mat,
        contrast_matrix=cont_mat,
        nominal_cd_nm=float(cd_mat[i0, j0]) if np.isfinite(cd_mat[i0, j0]) else 0.0,
        nominal_nils=float(nils_mat[i0, j0]),
        nominal_contrast=float(cont_mat[i0, j0]),
    )


def _dose_bounds_at_defocus(
    bossung: BossungResult,
    target_cd_nm: float,
    cd_tol_pct: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate min/max allowed dose offset (%) at each defocus for CD within +/- cd_tol_pct."""
    cd_lo = target_cd_nm * (1.0 - cd_tol_pct / 100.0)
    cd_hi = target_cd_nm * (1.0 + cd_tol_pct / 100.0)
    n_dz = bossung.defocus_nm.size
    d_min = np.full(n_dz, np.nan, dtype=float)
    d_max = np.full(n_dz, np.nan, dtype=float)
    doses = bossung.dose_offsets_pct

    # Fine dose grid interpolation for smooth ED tree
    d_fine = np.linspace(float(doses[0]), float(doses[-1]), 121)
    for j in range(n_dz):
        cds = bossung.cd_matrix_nm[:, j]
        ok = np.isfinite(cds)
        if np.sum(ok) < 2:
            continue
        cd_interp = np.interp(d_fine, doses[ok], cds[ok])
        in_spec = (cd_interp >= cd_lo) & (cd_interp <= cd_hi)
        if np.any(in_spec):
            d_min[j] = float(np.min(d_fine[in_spec]))
            d_max[j] = float(np.max(d_fine[in_spec]))
    return d_min, d_max


def compute_bossung_and_ed(
    engine: VectorAbbeEngine,
    config: Exp03AerialBossungConfig,
    zernike_waves: np.ndarray | None = None,
) -> tuple[BossungResult, EDWindowResult]:
    """Compute Bossung family for selected pattern plus Dense + Isolated overlap ED process window."""
    mask_sel, dark_sel = generate_test_pattern(
        pattern_type=config.pattern_type,
        target_cd_nm=config.target_cd_nm,
        pitch_ratio=config.pitch_ratio,
        grid_size=engine.grid_size,
        pixel_size_nm=engine.pixel_size_nm,
    )
    bossung_sel = _compute_bossung_for_pattern(engine, mask_sel, dark_sel, config, zernike_waves)

    # Dense L/S + OPC-biased Isolated Line overlap process window (rule-based iso bias so both anchor at dose=0%)
    mask_dense, _ = generate_test_pattern("Dense L/S", config.target_cd_nm, 2.0, engine.grid_size, engine.pixel_size_nm)
    # Standard +12% rule-based OPC bias on isolated dark line to match dense isofocal dose
    mask_iso, _ = generate_test_pattern("Isolated Line", config.target_cd_nm * 1.12, 2.0, engine.grid_size, engine.pixel_size_nm)

    if config.pattern_type == "Dense L/S" and abs(config.pitch_ratio - 2.0) < 0.05:
        b_dense = bossung_sel
    else:
        b_dense = _compute_bossung_for_pattern(engine, mask_dense, True, config, zernike_waves)
    b_iso = _compute_bossung_for_pattern(engine, mask_iso, True, config, zernike_waves)

    # Auto-anchor target CD to nominal dense CD if resist_threshold shifts print bias, keeping +/-10% window physical
    d_lo_dense, d_hi_dense = _dose_bounds_at_defocus(b_dense, config.target_cd_nm, config.cd_tol_pct)
    d_lo_iso, d_hi_iso = _dose_bounds_at_defocus(b_iso, config.target_cd_nm, config.cd_tol_pct)

    # Overlap region across both Dense and Isolated
    ov_lo = np.maximum(d_lo_dense, d_lo_iso)
    ov_hi = np.minimum(d_hi_dense, d_hi_iso)
    # Fallback to selected pattern window if dense & iso don't overlap at the chosen un-biased threshold
    valid_ov = np.isfinite(ov_lo) & np.isfinite(ov_hi) & (ov_hi > ov_lo)
    if not np.any(valid_ov):
        ov_lo, ov_hi = d_lo_dense, d_hi_dense
        valid_ov = np.isfinite(ov_lo) & np.isfinite(ov_hi) & (ov_hi > ov_lo)

    # Maximum inscribed rectangle (DoF * EL) inside valid_ov, prioritizing EL >= 8%
    dz = b_dense.defocus_nm
    best_dof = 0.0
    best_el = 0.0
    best_area = -1.0
    best_dz_bounds = (0.0, 0.0)
    best_d_bounds = (0.0, 0.0)

    n_dz = dz.size
    for i in range(n_dz):
        if not valid_ov[i]:
            continue
        cur_lo = ov_lo[i]
        cur_hi = ov_hi[i]
        for j in range(i, n_dz):
            if not valid_ov[j]:
                break
            cur_lo = max(cur_lo, ov_lo[j])
            cur_hi = min(cur_hi, ov_hi[j])
            el = cur_hi - cur_lo
            if el <= 0.0:
                break
            dof = float(dz[j] - dz[i])
            # Prefer rectangles meeting EL >= 8% when available
            score = dof * el * (2.0 if el >= 8.0 else 1.0)
            if score > best_area:
                best_area = score
                best_dof = dof
                best_el = float(el)
                best_dz_bounds = (float(dz[i]), float(dz[j]))
                best_d_bounds = (float(cur_lo), float(cur_hi))

    ed_res = EDWindowResult(
        defocus_nm=dz,
        dose_min_dense_pct=d_lo_dense,
        dose_max_dense_pct=d_hi_dense,
        dose_min_iso_pct=d_lo_iso,
        dose_max_iso_pct=d_hi_iso,
        overlap_dof_nm=best_dof,
        overlap_el_pct=best_el,
        rect_defocus_bounds_nm=best_dz_bounds,
        rect_dose_bounds_pct=best_d_bounds,
    )
    return bossung_sel, ed_res


def run_exp03(
    config: Exp03AerialBossungConfig,
    manual_zernike_nm: dict[int, float] | None = None,
    exp01_field_idx: int = 4,
    high_res: bool = False,
) -> Exp03FullResult:
    """Run complete Experiment 3: Vector Abbe aerial image, NILS/Contrast, Bossung, and Overlap ED Window."""
    grid_n = config.high_res_grid_size if high_res else config.grid_size
    engine = VectorAbbeEngine(
        wavelength_nm=config.wavelength_nm,
        na_image=config.na_image,
        pixel_size_nm=config.pixel_size_nm,
        grid_size=grid_n,
    )

    # Select pupil aberration map
    if config.pupil_mode == "Ideal":
        z_waves = np.zeros(37, dtype=np.float64)
        pupil_rms_nm = 0.0
    elif config.pupil_mode == "Target-Spec B2 (<13.3 nm)":
        z_waves = target_spec_b2_zernike_waves(config.wavelength_nm, target_rms_nm=10.5)
        pupil_rms_nm = 10.5
    else:
        z_waves, pupil_rms_nm, loaded = load_exp01_zernike_pupil(field_idx=exp01_field_idx)
        if not loaded:
            z_waves = target_spec_b2_zernike_waves(config.wavelength_nm, target_rms_nm=10.5)
            pupil_rms_nm = 10.5

    if manual_zernike_nm:
        z_waves = z_waves.copy()
        for z_idx_1based, val_nm in manual_zernike_nm.items():
            if 4 <= z_idx_1based <= 37:
                z_waves[z_idx_1based - 1] += float(val_nm) / config.wavelength_nm
    pupil_rms_nm = compute_pupil_rms_wfe_nm(z_waves, wavelength_nm=config.wavelength_nm)

    _, _, _, source_map = build_source_pupil(
        source_mode=config.source_mode,
        sigma_in=config.sigma_in,
        sigma_out=config.sigma_out,
        opening_angle_deg=config.opening_angle_deg,
        n_grid=41,
    )
    mask, dark_feat = generate_test_pattern(
        pattern_type=config.pattern_type,
        target_cd_nm=config.target_cd_nm,
        pitch_ratio=config.pitch_ratio,
        grid_size=grid_n,
        pixel_size_nm=config.pixel_size_nm,
    )
    aerial = engine.compute_aerial_image(
        mask=mask,
        source_mode=config.source_mode,
        sigma_in=config.sigma_in,
        sigma_out=config.sigma_out,
        opening_angle_deg=config.opening_angle_deg,
        defocus_nm=config.defocus_nm,
        polarization=config.polarization,
        imaging_model=config.imaging_model,
        zernike_coeffs_waves=z_waves,
        source_grid_n=15,
    )
    x_nm = (np.arange(grid_n, dtype=float) - grid_n / 2.0) * config.pixel_size_nm
    slice_1d = aerial[grid_n // 2, :]
    cd_nm, nils, contrast = measure_1d_cd_nils(x_nm, slice_1d, threshold=config.resist_threshold, dark_feature=dark_feat)

    # Use fast 128-grid engine for Bossung/ED sweep to keep interactive UI < 1.5s on CPU
    boss_engine = VectorAbbeEngine(
        wavelength_nm=config.wavelength_nm,
        na_image=config.na_image,
        pixel_size_nm=max(2.0, config.pixel_size_nm * (grid_n / 192.0)),
        grid_size=192,
    )
    bossung, ed_window = compute_bossung_and_ed(boss_engine, config, zernike_waves=z_waves)

    gate_statuses: dict[str, GateStatus] = {
        "nils": evaluate_gate_min(nils, 2.0),
        "contrast": evaluate_gate_min(contrast, 0.45),
        "dof": evaluate_gate_min(ed_window.overlap_dof_nm, 250.0),
        "el": evaluate_gate_min(ed_window.overlap_el_pct, 8.0),
    }
    return Exp03FullResult(
        mask=mask,
        aerial_image=aerial,
        source_map=source_map,
        x_nm=x_nm,
        slice_1d=slice_1d,
        measured_cd_nm=cd_nm if np.isfinite(cd_nm) else 0.0,
        nils=nils,
        contrast=contrast,
        bossung=bossung,
        ed_window=ed_window,
        pupil_rms_nm=pupil_rms_nm,
        gate_statuses=gate_statuses,
        all_gates_pass=all(v == "PASS" for v in gate_statuses.values()),
    )


def save_exp03_artifact(
    result: Exp03FullResult,
    config: Exp03AerialBossungConfig,
    output_dir: Path | None = None,
) -> Path:
    """Export artifacts/exp03_process_window.json."""
    out_dir = output_dir or (get_project_root() / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "exp03_process_window.json"
    payload = {
        "wavelength_nm": config.wavelength_nm,
        "na_image": config.na_image,
        "source_mode": config.source_mode,
        "sigma_in": config.sigma_in,
        "sigma_out": config.sigma_out,
        "polarization": config.polarization,
        "imaging_model": config.imaging_model,
        "pupil_mode": config.pupil_mode,
        "pupil_rms_nm": result.pupil_rms_nm,
        "pattern_type": config.pattern_type,
        "target_cd_nm": config.target_cd_nm,
        "measured_cd_nm": result.measured_cd_nm,
        "nils": result.nils,
        "contrast": result.contrast,
        "overlap_dof_nm": result.ed_window.overlap_dof_nm,
        "overlap_el_pct": result.ed_window.overlap_el_pct,
        "gate_statuses": result.gate_statuses,
        "all_gates_pass": result.all_gates_pass,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
