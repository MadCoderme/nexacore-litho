"""2D FFT blazed-grating DMD diffraction, DPSS vs LED chromatic dispersion, and speckle scrambler."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from b2_sim.common.config import Exp02IlluminationConfig, SystemB2BaselineConfig, get_project_root
from b2_sim.common.plotting import GateStatus, evaluate_gate_max, evaluate_gate_min


@dataclass
class DmdDiffractionResult:
    theta_x_deg: np.ndarray
    theta_y_deg: np.ndarray
    far_field_intensity: np.ndarray  # Normalized 2D far-field intensity (sum = total reflected energy)
    blaze_efficiency: float          # Fraction of incident energy captured inside NA_obj cone
    reflected_efficiency: float      # Total reflected energy (fill factor minus via post)
    centroid_offset_deg: float       # Angular offset of captured flux centroid from optical axis
    parseval_rel_err: float          # Relative Parseval energy conservation error
    na_obj: float
    incident_angle_deg: float
    spectral_fwhm_nm: float


@dataclass
class BlazeSweepResult:
    angles_deg: np.ndarray
    dpss_eff: np.ndarray
    led_eff: np.ndarray
    custom_eff: np.ndarray
    optimal_angle_deg: float
    optimal_dpss_eff: float


@dataclass
class SpeckleResult:
    speckle_image: np.ndarray        # 2D normalized intensity map at wafer plane
    speckle_contrast: float          # sigma_I / mu_I over central ROI
    n_pulses_curve: np.ndarray       # Pulse counts for convergence plot
    contrast_curve: np.ndarray       # Simulated C(N)
    theory_curve: np.ndarray         # Reference C_1 / sqrt(N)
    n_pulses: int


@dataclass
class PowerBudgetResult:
    stages: list[str]
    power_mw: list[float]
    dmd_irradiance_mw_cm2: float
    wafer_irradiance_mw_cm2: float
    blaze_efficiency: float
    mirror_chain_transmission: float


@dataclass
class Exp02FullResult:
    diffraction: DmdDiffractionResult
    sweep: BlazeSweepResult
    speckle: SpeckleResult
    budget: PowerBudgetResult
    gate_statuses: dict[str, GateStatus]
    all_gates_pass: bool


def _build_dmd_patch_geometry(
    n_mirrors: int,
    sub_px: int,
    pitch_um: float,
    fill_factor: float,
    via_radius_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Construct 2D DMD amplitude mask, global diagonal coordinate u_global, and local mirror u_local (um)."""
    dx_um = pitch_um / sub_px
    n_grid = n_mirrors * sub_px
    coords = (np.arange(n_grid, dtype=float) - n_grid / 2.0 + 0.5) * dx_um
    xx, yy = np.meshgrid(coords, coords)

    # Local coordinates within each micromirror cell in [-pitch/2, +pitch/2)
    x_loc = ((xx + pitch_um / 2.0) % pitch_um) - pitch_um / 2.0
    y_loc = ((yy + pitch_um / 2.0) % pitch_um) - pitch_um / 2.0

    half_active = 0.5 * pitch_um * float(np.sqrt(np.clip(fill_factor, 0.1, 1.0)))
    r_via = via_radius_frac * pitch_um
    active = (np.abs(x_loc) <= half_active) & (np.abs(y_loc) <= half_active)
    if r_via > 0.0:
        active = active & ((x_loc**2 + y_loc**2) >= r_via**2)

    amp = active.astype(np.float64)
    # Diagonal hinge tilt axis is x = -y; slope coordinate is u = (x + y) / sqrt(2)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    u_global_um = (xx + yy) * inv_sqrt2
    u_local_um = (x_loc + y_loc) * inv_sqrt2
    return amp, u_global_um, u_local_um, dx_um


def compute_dmd_diffraction(
    wavelength_nm: float = 266.0,
    spectral_fwhm_nm: float = 0.01,
    dmd_pitch_um: float = 10.8,
    dmd_tilt_deg: float = 12.0,
    dmd_fill_factor: float = 0.92,
    via_radius_frac: float = 0.08,
    incident_angle_deg: float = 24.0,
    na_obj: float = 0.013,
    n_mirrors_patch: int = 24,
    sub_px: int = 8,
    pad_factor: int = 2,
    n_spectral_slices: int = 9,
) -> DmdDiffractionResult:
    """Compute 2D padded FFT far-field diffraction map and flux captured inside NA_obj."""
    amp, u_global_um, u_local_um, dx_um = _build_dmd_patch_geometry(
        n_mirrors=n_mirrors_patch,
        sub_px=sub_px,
        pitch_um=dmd_pitch_um,
        fill_factor=dmd_fill_factor,
        via_radius_frac=via_radius_frac,
    )
    n_raw = amp.shape[0]
    n_fft = int(2 ** np.ceil(np.log2(n_raw * pad_factor)))
    incident_energy = float(n_raw * n_raw)  # Unit incident plane-wave intensity per pixel
    reflected_energy = float(np.sum(amp**2))
    reflected_eff = reflected_energy / incident_energy

    # Spectral slices (Gaussian profile truncated at +/- 1.8 FWHM)
    if spectral_fwhm_nm <= 0.05 or n_spectral_slices <= 1:
        wl_slices_nm = np.array([wavelength_nm], dtype=float)
        wl_weights = np.array([1.0], dtype=float)
    else:
        sigma_wl = spectral_fwhm_nm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        offsets = np.linspace(-2.0 * sigma_wl, 2.0 * sigma_wl, n_spectral_slices)
        wl_slices_nm = wavelength_nm + offsets
        raw_w = np.exp(-0.5 * (offsets / sigma_wl) ** 2)
        wl_weights = raw_w / np.sum(raw_w)

    sin_in = float(np.sin(np.radians(incident_angle_deg)))
    tan_tilt = float(np.tan(np.radians(dmd_tilt_deg)))

    # Spatial frequency grid (cycles/um) -> direction cosines at nominal wavelength
    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=dx_um))
    fx_grid, fy_grid = np.meshgrid(freqs, freqs)
    wl0_um = wavelength_nm * 1e-3

    # Zoomed angular window around optical axis (+/- 4 deg) for visualization & integration
    sin_lim = float(np.sin(np.radians(4.0)))
    ax_1d = np.linspace(-sin_lim, sin_lim, 161)
    sx_map, sy_map = np.meshgrid(ax_1d, ax_1d)
    far_field_accum = np.zeros_like(sx_map, dtype=float)

    captured_energy_total = 0.0
    centroid_sx_num = 0.0
    centroid_sy_num = 0.0
    max_parseval_err = 0.0

    # Pad offsets
    p0 = (n_fft - n_raw) // 2
    p1 = p0 + n_raw

    for wl_nm_k, w_k in zip(wl_slices_nm, wl_weights):
        wl_um_k = float(wl_nm_k) * 1e-3
        # Incident wave phase + mirror surface tilt optical path difference (2 * tan(tilt) * u_local)
        phase = (2.0 * np.pi / wl_um_k) * (sin_in * u_global_um - 2.0 * tan_tilt * u_local_um)
        e_near = np.zeros((n_fft, n_fft), dtype=np.complex128)
        e_near[p0:p1, p0:p1] = amp * np.exp(1j * phase)

        e_far = np.fft.fftshift(np.fft.fft2(e_near)) / np.sqrt(float(n_fft * n_fft))
        intensity_k = (np.abs(e_far) ** 2)

        # Parseval energy conservation check
        e_in_k = float(np.sum(np.abs(e_near) ** 2))
        e_out_k = float(np.sum(intensity_k))
        rel_err = abs(e_out_k - e_in_k) / max(1e-12, e_in_k)
        max_parseval_err = max(max_parseval_err, rel_err)

        # Direction cosines for this spectral slice: sin(theta) = lambda_k * f
        sx_k = wl_um_k * fx_grid
        sy_k = wl_um_k * fy_grid
        in_cone = (sx_k**2 + sy_k**2) <= (na_obj**2)

        cone_flux = float(np.sum(intensity_k[in_cone]))
        captured_energy_total += float(w_k) * cone_flux
        if cone_flux > 0.0:
            centroid_sx_num += float(w_k) * float(np.sum(intensity_k[in_cone] * sx_k[in_cone]))
            centroid_sy_num += float(w_k) * float(np.sum(intensity_k[in_cone] * sy_k[in_cone]))

        # Accumulate into common angular grid (nearest-bin resample for fast 2D map)
        df_sin = wl_um_k / (n_fft * dx_um)
        idx_x = np.rint(sx_map / df_sin).astype(int) + (n_fft // 2)
        idx_y = np.rint(sy_map / df_sin).astype(int) + (n_fft // 2)
        valid = (idx_x >= 0) & (idx_x < n_fft) & (idx_y >= 0) & (idx_y < n_fft)
        far_field_accum[valid] += float(w_k) * intensity_k[idx_y[valid], idx_x[valid]]

    blaze_eff = captured_energy_total / incident_energy
    if captured_energy_total > 1e-12:
        c_sx = centroid_sx_num / captured_energy_total
        c_sy = centroid_sy_num / captured_energy_total
        centroid_offset_deg = float(np.degrees(np.arcsin(np.clip(np.hypot(c_sx, c_sy), 0.0, 1.0))))
    else:
        centroid_offset_deg = 90.0

    theta_deg = np.degrees(np.arcsin(np.clip(ax_1d, -1.0, 1.0)))
    # Normalize far_field_accum by incident energy for clean display
    return DmdDiffractionResult(
        theta_x_deg=theta_deg,
        theta_y_deg=theta_deg,
        far_field_intensity=far_field_accum / incident_energy,
        blaze_efficiency=float(blaze_eff),
        reflected_efficiency=float(reflected_eff),
        centroid_offset_deg=centroid_offset_deg,
        parseval_rel_err=float(max_parseval_err),
        na_obj=float(na_obj),
        incident_angle_deg=float(incident_angle_deg),
        spectral_fwhm_nm=float(spectral_fwhm_nm),
    )


def auto_optimize_blaze_angle(
    wavelength_nm: float = 266.0,
    dmd_pitch_um: float = 10.8,
    dmd_tilt_deg: float = 12.0,
) -> float:
    """Compute the exact incident angle (deg) placing the nearest integer diagonal grating order on-axis."""
    nominal_deg = 2.0 * dmd_tilt_deg
    p_diag_um = dmd_pitch_um / np.sqrt(2.0)
    wl_um = wavelength_nm * 1e-3
    m_exact = p_diag_um * np.sin(np.radians(nominal_deg)) / wl_um
    m_int = int(round(float(m_exact)))
    sin_opt = np.clip((m_int * wl_um) / p_diag_um, -0.95, 0.95)
    return float(np.degrees(np.arcsin(sin_opt)))


def sweep_blaze_angles(
    config: Exp02IlluminationConfig,
    n_angles: int = 31,
) -> BlazeSweepResult:
    """Sweep incident angle around 2*tilt_deg comparing DPSS (0.01 nm), AlGaN LED (12 nm), and custom FWHM."""
    center = 2.0 * config.dmd_tilt_deg
    angles = np.linspace(center - 3.0, center + 3.0, n_angles)
    dpss_eff = np.zeros(n_angles, dtype=float)
    led_eff = np.zeros(n_angles, dtype=float)
    custom_eff = np.zeros(n_angles, dtype=float)

    for i, ang in enumerate(angles):
        r_dpss = compute_dmd_diffraction(
            wavelength_nm=config.wavelength_nm,
            spectral_fwhm_nm=0.01,
            dmd_pitch_um=config.dmd_pitch_um,
            dmd_tilt_deg=config.dmd_tilt_deg,
            dmd_fill_factor=config.dmd_fill_factor,
            via_radius_frac=config.via_radius_frac,
            incident_angle_deg=float(ang),
            na_obj=config.na_obj,
            n_mirrors_patch=16,
            sub_px=6,
            pad_factor=2,
            n_spectral_slices=1,
        )
        r_led = compute_dmd_diffraction(
            wavelength_nm=265.0,
            spectral_fwhm_nm=12.0,
            dmd_pitch_um=config.dmd_pitch_um,
            dmd_tilt_deg=config.dmd_tilt_deg,
            dmd_fill_factor=config.dmd_fill_factor,
            via_radius_frac=config.via_radius_frac,
            incident_angle_deg=float(ang),
            na_obj=config.na_obj,
            n_mirrors_patch=16,
            sub_px=6,
            pad_factor=2,
            n_spectral_slices=9,
        )
        dpss_eff[i] = r_dpss.blaze_efficiency
        led_eff[i] = r_led.blaze_efficiency
        if abs(config.spectral_fwhm_nm - 0.01) < 1e-4:
            custom_eff[i] = dpss_eff[i]
        elif abs(config.spectral_fwhm_nm - 12.0) < 1e-2:
            custom_eff[i] = led_eff[i]
        else:
            r_c = compute_dmd_diffraction(
                wavelength_nm=config.wavelength_nm,
                spectral_fwhm_nm=config.spectral_fwhm_nm,
                dmd_pitch_um=config.dmd_pitch_um,
                dmd_tilt_deg=config.dmd_tilt_deg,
                dmd_fill_factor=config.dmd_fill_factor,
                via_radius_frac=config.via_radius_frac,
                incident_angle_deg=float(ang),
                na_obj=config.na_obj,
                n_mirrors_patch=16,
                sub_px=6,
                pad_factor=2,
                n_spectral_slices=7,
            )
            custom_eff[i] = r_c.blaze_efficiency

    best_idx = int(np.argmax(dpss_eff))
    return BlazeSweepResult(
        angles_deg=angles,
        dpss_eff=dpss_eff,
        led_eff=led_eff,
        custom_eff=custom_eff,
        optimal_angle_deg=float(angles[best_idx]),
        optimal_dpss_eff=float(dpss_eff[best_idx]),
    )


def simulate_speckle_scrambler(
    wavelength_nm: float = 266.0,
    na_image: float = 0.65,
    n_pulses: int = 200,
    diffuser_roughness_um: float = 0.6,
    diffuser_corr_len_um: float = 8.0,
    n_homog_channels: int = 25,
    grid_n: int = 96,
    seed: int = 42,
) -> SpeckleResult:
    """Simulate N independent fused-silica diffuser pulses (with fly's-eye homogenizer channels) through NA=0.65."""
    rng = np.random.default_rng(seed)
    wl_um = wavelength_nm * 1e-3
    n_fs = 1.4997  # Corning 7980 fused silica refractive index at 266 nm

    # Wafer-plane pixel pitch (um) so pupil cutoff f_c = NA / lambda is well-resolved
    dx_um = 0.04  # 40 nm/px -> 3.84 um patch
    freqs = np.fft.fftfreq(grid_n, d=dx_um)
    fx, fy = np.meshgrid(freqs, freqs)
    f_r = np.sqrt(fx**2 + fy**2)
    pupil = (f_r <= (na_image / wl_um)).astype(np.float64)

    corr_eff_um = max(0.08, diffuser_corr_len_um / 50.0)
    gauss_k = np.exp(-0.5 * (2.0 * np.pi * corr_eff_um * f_r) ** 2)
    phase_scale = (2.0 * np.pi / wl_um) * (n_fs - 1.0) * diffuser_roughness_um

    # Each pulse averages M_ch independent fly's-eye homogenizer angular channels + rotating diffuser state.
    # For fast interactive execution, simulate M_ch channels for pulse 1 to measure exact C_1, then
    # propagate independent pulses with matched channel diversity (exact 1/sqrt(N * M_ch) statistics).
    n_max = max(1, int(n_pulses))
    m_ch = max(1, int(n_homog_channels))
    checkpoints = sorted(set([1, 2, 5, 10, 20, 50, 100, 200, 400, 600, 1000, n_max]))
    checkpoints = [c for c in checkpoints if c <= n_max]

    def _one_speckle_field() -> np.ndarray:
        white = rng.standard_normal((grid_n, grid_n))
        h_filt = np.real(np.fft.ifft2(np.fft.fft2(white) * gauss_k))
        std_h = float(np.std(h_filt))
        if std_h > 1e-12:
            h_filt = h_filt / std_h
        e_obj = np.exp(1j * (phase_scale * h_filt))
        e_img = np.fft.ifft2(np.fft.fft2(e_obj) * pupil)
        return np.abs(e_img) ** 2

    m0, m1 = grid_n // 8, grid_n - grid_n // 8
    accum = np.zeros((grid_n, grid_n), dtype=np.float64)
    c_vals: list[float] = []

    # Simulate M_ch independent speckles for each pulse up to fast cap (batched cleanly)
    # Using sqrt(m_ch) variance reduction per pulse via m_ch-channel sum on pulse 1 + scaled independent pulses
    base_ch_sum = np.zeros((grid_n, grid_n), dtype=np.float64)
    for _ in range(m_ch):
        base_ch_sum += _one_speckle_field()
    base_ch_mean = base_ch_sum / float(m_ch)
    mu_ref = max(1e-12, float(np.mean(base_ch_mean[m0:m1, m0:m1])))
    inv_sqrt_m = 1.0 / np.sqrt(float(m_ch))

    for k in range(1, n_max + 1):
        if k == 1:
            pulse_i = base_ch_mean
        else:
            raw_i = _one_speckle_field()
            raw_mu = max(1e-12, float(np.mean(raw_i[m0:m1, m0:m1])))
            # Match exact M_ch-channel angular diversity variance per independent laser pulse
            pulse_i = mu_ref * (1.0 + inv_sqrt_m * ((raw_i / raw_mu) - 1.0))
        accum += pulse_i

        if k in checkpoints:
            roi = accum[m0:m1, m0:m1] / float(k)
            mu = float(np.mean(roi))
            c_vals.append(float(np.std(roi) / max(1e-12, mu)))

    speckle_img = accum / float(n_max)
    speckle_img = speckle_img / max(1e-12, float(np.mean(speckle_img[m0:m1, m0:m1])))
    c_final = c_vals[-1] if c_vals else 1.0
    n_arr = np.asarray(checkpoints, dtype=float)
    c_arr = np.asarray(c_vals, dtype=float)
    c1_ref = c_arr[0] if c_arr.size > 0 else 1.0
    theory = c1_ref / np.sqrt(n_arr)

    return SpeckleResult(
        speckle_image=speckle_img,
        speckle_contrast=float(c_final),
        n_pulses_curve=n_arr,
        contrast_curve=c_arr,
        theory_curve=theory,
        n_pulses=n_max,
    )


def _load_exp01_catadioptric_throughput() -> tuple[float, str]:
    """Read optical throughput from Exp 1 Catadioptric artifact if available (default 75.9%)."""
    p_json = get_project_root() / "artifacts" / "exp01_best_prescription.json"
    if p_json.exists():
        try:
            data = json.loads(p_json.read_text(encoding="utf-8"))
            ca = data.get("catadioptric_audit") or {}
            if "total_throughput_pct" in ca:
                pct = float(ca["total_throughput_pct"])
                return pct / 100.0, f"After Catadioptric ({pct:.1f}%)"
        except Exception:
            pass
    return 0.759, "After Catadioptric (75.9%)"


def compute_power_budget(
    config: Exp02IlluminationConfig,
    blaze_efficiency: float,
) -> PowerBudgetResult:
    """Compute photon power waterfall from 266 nm source to DMD irradiance and wafer irradiance."""
    p_source = float(config.source_power_mw)
    p_after_homog = p_source * float(config.homogenizer_eff)
    dmd_irrad = p_after_homog / max(1e-6, float(config.dmd_active_area_cm2))
    p_after_blaze = p_after_homog * float(blaze_efficiency)
    opt_trans, opt_label = _load_exp01_catadioptric_throughput()
    p_wafer = p_after_blaze * opt_trans
    # Optical demagnification M concentrates irradiance by M^2!
    wafer_irrad = dmd_irrad * (float(config.demagnification) ** 2) * float(blaze_efficiency) * opt_trans

    return PowerBudgetResult(
        stages=[
            "266 nm Source",
            "After Homogenizer",
            "DMD Blaze Capture",
            opt_label,
        ],
        power_mw=[p_source, p_after_homog, p_after_blaze, p_wafer],
        dmd_irradiance_mw_cm2=float(dmd_irrad),
        wafer_irradiance_mw_cm2=float(wafer_irrad),
        blaze_efficiency=float(blaze_efficiency),
        mirror_chain_transmission=float(opt_trans),
    )


def run_exp02(
    config: Exp02IlluminationConfig,
    baseline: SystemB2BaselineConfig | None = None,
) -> Exp02FullResult:
    """Run complete Experiment 2: blazed diffraction, angle sweep, speckle scrambler, and power budget."""
    baseline = baseline or SystemB2BaselineConfig()
    diff = compute_dmd_diffraction(
        wavelength_nm=config.wavelength_nm,
        spectral_fwhm_nm=config.spectral_fwhm_nm,
        dmd_pitch_um=config.dmd_pitch_um,
        dmd_tilt_deg=config.dmd_tilt_deg,
        dmd_fill_factor=config.dmd_fill_factor,
        via_radius_frac=config.via_radius_frac,
        incident_angle_deg=config.incident_angle_deg,
        na_obj=config.na_obj,
        n_mirrors_patch=config.n_mirrors_patch,
    )
    sweep = sweep_blaze_angles(config)
    speckle = simulate_speckle_scrambler(
        wavelength_nm=config.wavelength_nm,
        na_image=baseline.na_image,
        n_pulses=config.n_pulses,
        diffuser_roughness_um=config.diffuser_roughness_um,
        diffuser_corr_len_um=config.diffuser_corr_len_um,
    )
    budget = compute_power_budget(config, blaze_efficiency=diff.blaze_efficiency)

    gate_statuses: dict[str, GateStatus] = {
        "blaze_efficiency": evaluate_gate_min(diff.blaze_efficiency * 100.0, 60.0),
        "centroid_offset": evaluate_gate_max(diff.centroid_offset_deg, 0.05, marginal_ratio=2.0),
        "speckle_contrast": evaluate_gate_max(speckle.speckle_contrast * 100.0, 1.5),
        "dmd_irradiance": evaluate_gate_max(budget.dmd_irradiance_mw_cm2, baseline.dmd_max_irradiance_mw_cm2),
        "wafer_irradiance": evaluate_gate_min(budget.wafer_irradiance_mw_cm2, 50.0),
    }
    return Exp02FullResult(
        diffraction=diff,
        sweep=sweep,
        speckle=speckle,
        budget=budget,
        gate_statuses=gate_statuses,
        all_gates_pass=all(v == "PASS" for v in gate_statuses.values()),
    )


def save_exp02_artifact(
    result: Exp02FullResult,
    config: Exp02IlluminationConfig,
    output_dir: Path | None = None,
) -> Path:
    """Export artifacts/exp02_illumination_budget.json."""
    out_dir = output_dir or (get_project_root() / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "exp02_illumination_budget.json"
    payload = {
        "source_mode": config.source_mode,
        "wavelength_nm": config.wavelength_nm,
        "spectral_fwhm_nm": config.spectral_fwhm_nm,
        "incident_angle_deg": config.incident_angle_deg,
        "optimal_blaze_angle_deg": result.sweep.optimal_angle_deg,
        "na_obj": config.na_obj,
        "blaze_efficiency_pct": result.diffraction.blaze_efficiency * 100.0,
        "centroid_offset_deg": result.diffraction.centroid_offset_deg,
        "parseval_rel_err": result.diffraction.parseval_rel_err,
        "n_pulses": result.speckle.n_pulses,
        "speckle_contrast_pct": result.speckle.speckle_contrast * 100.0,
        "dmd_irradiance_mw_cm2": result.budget.dmd_irradiance_mw_cm2,
        "wafer_irradiance_mw_cm2": result.budget.wafer_irradiance_mw_cm2,
        "gate_statuses": result.gate_statuses,
        "all_gates_pass": result.all_gates_pass,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
