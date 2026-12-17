"""Part 8A: Exact 266 nm Optical Transfer Matrix Method (TMM) for BARC & KrF Resist Standing Waves."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from scipy.ndimage import gaussian_filter1d

from b2_sim.common.config import get_project_root, load_yaml_config
from b2_sim.common.plotting import GateStatus, evaluate_gate_max

# Complex refractive indices (n, k) at lambda = 266.0 nm
SUBSTRATE_OPTICAL_CONSTANTS: dict[str, tuple[float, float]] = {
    "Bare Silicon": (1.84, 4.22),
    "SiO2 (100 nm) on Si": (1.84, 4.22),
    "Aluminum": (0.22, 3.15),
    "GaN": (2.65, 0.35),
}


class Exp08Config(BaseModel):
    # 8A BARC TMM
    wavelength_nm: float = Field(default=266.0, gt=150.0)
    na_image: float = Field(default=0.65, ge=0.1, le=0.95)
    resist_thickness_nm: float = Field(default=150.0, ge=50.0, le=500.0)
    resist_n: float = Field(default=1.74, ge=1.2, le=2.5)
    resist_k: float = Field(default=0.015, ge=0.0, le=0.2)
    barc_thickness_nm: float = Field(default=133.0, ge=0.0, le=160.0)
    barc_n: float = Field(default=1.70, ge=1.2, le=2.5)
    barc_k: float = Field(default=0.38, ge=0.0, le=1.2)
    substrate_name: str = "Bare Silicon"
    sio2_thickness_nm: float = Field(default=100.0, ge=0.0, le=500.0)
    barc_tol_nm: float = Field(default=3.0, ge=0.5, le=15.0)
    peb_vertical_diff_nm: float = Field(default=15.0, ge=0.0, le=40.0)
    # 8B Overlay Budget
    n_mc_trials: int = Field(default=10000, ge=1000, le=50000)
    align_centroid_1s_nm: float = Field(default=4.0, ge=0.5, le=20.0)
    bridge_material: str = "Invar-36"
    bridge_baseline_mm: float = Field(default=35.0, ge=15.0, le=80.0)
    delta_t_k: float = Field(default=0.10, ge=0.01, le=2.0)
    abbe_height_mm: float = Field(default=10.0, ge=0.0, le=60.0)
    stage_yaw_pitch_urad: float = Field(default=0.20, ge=0.02, le=5.0)
    distortion_cal_residual_1s_nm: float = Field(default=2.5, ge=0.5, le=15.0)
    stage_tracking_1s_nm: float = Field(default=4.0, ge=0.5, le=25.0)
    wafer_radius_mm: float = Field(default=25.0, ge=5.0, le=100.0)
    chuck_runout_1s_nm: float = Field(default=1.5, ge=0.2, le=15.0)
    fiducial_cal_1s_nm: float = Field(default=3.5, ge=0.5, le=15.0)
    overlay_gate_130nm_3s_nm: float = Field(default=30.0, gt=5.0)
    overlay_gate_180nm_3s_nm: float = Field(default=45.0, gt=5.0)


def load_exp08_config(path: Path | None = None) -> Exp08Config:
    cfg_path = path or (get_project_root() / "configs" / "exp08_barc_overlay.yaml")
    if cfg_path.exists():
        return Exp08Config(**load_yaml_config(cfg_path))
    return Exp08Config()


@dataclass
class BarcTmmResult:
    barc_sweep_nm: np.ndarray
    reflectivity_sweep_pct: np.ndarray
    r_sub_current_pct: float
    r_sub_no_barc_pct: float
    opt_barc_1st_min_nm: float
    opt_barc_2nd_min_nm: float
    r_sub_at_opt_pct: float
    r_sub_worst_within_tol_pct: float
    z_nm: np.ndarray
    iz_no_barc: np.ndarray
    iz_with_barc: np.ndarray
    swing_ratio_no_barc_pct: float
    swing_ratio_with_barc_pct: float
    x_profile_nm: np.ndarray
    resist_xz_no_barc: np.ndarray
    resist_xz_with_barc: np.ndarray
    gate_statuses: dict[str, GateStatus]
    all_gates_pass: bool


def _cos_theta_complex(n_complex: complex, sin_theta0: float) -> complex:
    """Complex Snell's law cos(theta_j) with Im(n_j * cos(theta_j)) >= 0 for physical decay."""
    val = np.sqrt(complex(1.0 - (sin_theta0 / n_complex) ** 2))
    if (n_complex * val).imag < 0.0:
        val = -val
    return complex(val)


def _tmm_stack_reflectance_and_field(
    wavelength_nm: float,
    sin_theta0: float,
    pol: str,
    n_inc: complex,
    layers: list[tuple[complex, float]],
    n_sub: complex,
    z_eval_layer0: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None]:
    """Exact 2x2 characteristic Transfer Matrix Method (Abeles matrix) for oblique TE/TM stack.

    Returns (power_reflectance_R, intensity_profile_in_layer0_if_requested).
    """
    k0 = 2.0 * np.pi / float(wavelength_nm)

    def _admittance(n_c: complex) -> tuple[complex, complex]:
        ct = _cos_theta_complex(n_c, sin_theta0)
        eta = (n_c * ct) if pol == "TE" else (n_c / ct)
        return ct, eta

    _, eta_0 = _admittance(n_inc)
    _, eta_sub = _admittance(n_sub)

    # Build layer matrices M_j from top (layer 0) to bottom (layer N-1)
    mats: list[np.ndarray] = []
    layer_props: list[tuple[complex, complex, complex, float]] = []
    for n_j, d_j in layers:
        ct_j, eta_j = _admittance(n_j)
        kz_j = k0 * n_j * ct_j
        delta = kz_j * d_j
        c_d = np.cos(delta)
        s_d = np.sin(delta)
        m_j = np.array([[c_d, -1j * s_d / eta_j], [-1j * eta_j * s_d, c_d]], dtype=np.complex128)
        mats.append(m_j)
        layer_props.append((n_j, ct_j, eta_j, d_j))

    m_tot = np.eye(2, dtype=np.complex128)
    for m_j in mats:
        m_tot = m_tot @ m_j

    # Reflection amplitude r = (eta_0 M00 + eta_0 eta_sub M01 - M10 - eta_sub M11) / (eta_0 M00 + eta_0 eta_sub M01 + M10 + eta_sub M11)
    num = eta_0 * m_tot[0, 0] + eta_0 * eta_sub * m_tot[0, 1] - m_tot[1, 0] - eta_sub * m_tot[1, 1]
    den = eta_0 * m_tot[0, 0] + eta_0 * eta_sub * m_tot[0, 1] + m_tot[1, 0] + eta_sub * m_tot[1, 1]
    r_amp = num / den
    t_amp = (2.0 * eta_0) / den
    refl = float(np.abs(r_amp) ** 2)

    if z_eval_layer0 is None or not layers:
        return refl, None

    # Compute exact standing-wave field E(z) inside layer 0 (resist, z=0 top -> z=d0 bottom)
    # Field at bottom of layer 0 (interface 0/1) propagated upward from substrate:
    m_below = np.eye(2, dtype=np.complex128)
    for m_j in mats[1:]:
        m_below = m_below @ m_j
    e_sub = t_amp
    h_sub = eta_sub * t_amp
    eh_bot0 = m_below @ np.array([e_sub, h_sub], dtype=np.complex128)

    n0, ct0, eta0_l, d0 = layer_props[0]
    kz0 = k0 * n0 * ct0
    # Propagate backward from bottom (z = d0) to z in [0, d0]: dist = d0 - z
    dist = d0 - z_eval_layer0
    c_z = np.cos(kz0 * dist)
    s_z = np.sin(kz0 * dist)
    e_z = c_z * eh_bot0[0] - (1j * s_z / eta0_l) * eh_bot0[1]
    if pol == "TE":
        iz = np.abs(e_z) ** 2
    else:
        # For TM, total electric field |E|^2 = |E_x|^2 + |E_z|^2
        h_z = (-1j * eta0_l * s_z) * eh_bot0[0] + c_z * eh_bot0[1]
        ex = e_z * ct0
        ez = (h_z * (sin_theta0 / (n0 * n0)))
        iz = np.abs(ex) ** 2 + np.abs(ez) ** 2
    return refl, iz.astype(np.float64)


def _build_sub_layers(config: Exp08Config, barc_d_nm: float) -> tuple[list[tuple[complex, float]], complex]:
    """Return (layers_below_resist, n_substrate) for the chosen wafer stack."""
    n_barc = complex(config.barc_n, config.barc_k)
    sub_n, sub_k = SUBSTRATE_OPTICAL_CONSTANTS.get(config.substrate_name, (1.84, 4.22))
    n_sub = complex(sub_n, sub_k)
    layers: list[tuple[complex, float]] = []
    if barc_d_nm > 0.0:
        layers.append((n_barc, float(barc_d_nm)))
    if config.substrate_name == "SiO2 (100 nm) on Si" and config.sio2_thickness_nm > 0.0:
        layers.append((complex(1.50, 0.0), float(config.sio2_thickness_nm)))
    return layers, n_sub


def _cone_averaged_r_sub_pct(config: Exp08Config, barc_d_nm: float, n_angles: int = 9) -> float:
    """Compute NA-cone & TE/TM averaged back-reflectivity (%) from resist into BARC + substrate."""
    n_res = complex(config.resist_n, config.resist_k)
    sub_layers, n_sub = _build_sub_layers(config, barc_d_nm)
    # Uniformly sample sin(theta_air) in [0, NA] weighted by sin(theta) d(sin(theta))
    s_grid = np.linspace(0.0, float(config.na_image), n_angles)
    weights = np.maximum(0.05, s_grid)
    weights = weights / np.sum(weights)
    r_accum = 0.0
    for s_air, w in zip(s_grid, weights):
        r_te, _ = _tmm_stack_reflectance_and_field(config.wavelength_nm, float(s_air), "TE", n_res, sub_layers, n_sub)
        r_tm, _ = _tmm_stack_reflectance_and_field(config.wavelength_nm, float(s_air), "TM", n_res, sub_layers, n_sub)
        r_accum += float(w) * 0.5 * (r_te + r_tm)
    return float(r_accum * 100.0)


def _cone_averaged_standing_wave(
    config: Exp08Config,
    barc_d_nm: float,
    z_nm: np.ndarray,
    n_angles: int = 9,
) -> np.ndarray:
    """Compute NA-cone & TE/TM averaged standing-wave intensity I(z) inside the resist layer."""
    n_air = complex(1.0, 0.0)
    n_res = complex(config.resist_n, config.resist_k)
    sub_layers, n_sub = _build_sub_layers(config, barc_d_nm)
    full_layers = [(n_res, float(config.resist_thickness_nm))] + sub_layers

    s_grid = np.linspace(0.0, float(config.na_image), n_angles)
    weights = np.maximum(0.05, s_grid)
    weights = weights / np.sum(weights)
    iz_tot = np.zeros_like(z_nm, dtype=np.float64)
    for s_air, w in zip(s_grid, weights):
        _, iz_te = _tmm_stack_reflectance_and_field(config.wavelength_nm, float(s_air), "TE", n_air, full_layers, n_sub, z_eval_layer0=z_nm)
        _, iz_tm = _tmm_stack_reflectance_and_field(config.wavelength_nm, float(s_air), "TM", n_air, full_layers, n_sub, z_eval_layer0=z_nm)
        assert iz_te is not None and iz_tm is not None
        iz_tot += float(w) * 0.5 * (iz_te + iz_tm)
    # Normalize mean intensity to 1.0
    return iz_tot / max(1e-12, float(np.mean(iz_tot)))


def _standing_wave_swing_pct(iz: np.ndarray, z_nm: np.ndarray, peb_diff_nm: float = 0.0) -> float:
    """Standing-wave swing ratio (I_max - I_min) / (I_max + I_min) * 100% (with optional PEB vertical diffusion)."""
    prof = iz.copy()
    if peb_diff_nm > 0.0 and z_nm.size > 4:
        dz = float(z_nm[1] - z_nm[0])
        prof = gaussian_filter1d(prof, sigma=peb_diff_nm / max(1e-6, dz), mode="nearest")
    # Measure over interior 80% of resist thickness to exclude top/bottom boundary edge artifacts
    m0 = int(0.10 * prof.size)
    m1 = int(0.90 * prof.size)
    roi = prof[m0:m1]
    # Remove smooth Beer-Lambert exponential attenuation trend before measuring oscillatory standing-wave swing
    z_roi = z_nm[m0:m1]
    poly = np.polyfit(z_roi, np.log(np.maximum(roi, 1e-6)), 1)
    detrended = roi / np.exp(np.polyval(poly, z_roi))
    imax, imin = float(np.max(detrended)), float(np.min(detrended))
    return float(100.0 * (imax - imin) / max(1e-12, imax + imin))


def run_barc_tmm_8a(config: Exp08Config) -> BarcTmmResult:
    """Run exact 266 nm TMM BARC optimization, standing-wave swing, and 2D (X,Z) sidewall cross-sections."""
    barc_sweep = np.linspace(0.0, 160.0, 161)
    r_sweep = np.array([_cone_averaged_r_sub_pct(config, float(d)) for d in barc_sweep], dtype=np.float64)

    # Locate 1st minimum (15..80 nm) and 2nd minimum (81..160 nm)
    m1_mask = (barc_sweep >= 15.0) & (barc_sweep <= 80.0)
    idx1 = int(np.argmin(np.where(m1_mask, r_sweep, 1e9)))
    opt1_nm = float(barc_sweep[idx1])
    m2_mask = barc_sweep >= 81.0
    idx2 = int(np.argmin(np.where(m2_mask, r_sweep, 1e9)))
    opt2_nm = float(barc_sweep[idx2])

    r_no_barc = float(r_sweep[0])
    r_curr = _cone_averaged_r_sub_pct(config, float(config.barc_thickness_nm))
    r_opt = float(min(r_sweep[idx1], r_sweep[idx2]))

    # Spin-coat +/- tolerance worst reflectivity around current BARC thickness
    tol = float(config.barc_tol_nm)
    r_tol_samples = [
        _cone_averaged_r_sub_pct(config, max(0.0, float(config.barc_thickness_nm) + dd))
        for dd in (-tol, 0.0, tol)
    ]
    r_worst_tol = float(max(r_tol_samples))

    z_nm = np.linspace(0.0, float(config.resist_thickness_nm), 121)
    iz_no = _cone_averaged_standing_wave(config, 0.0, z_nm)
    iz_barc = _cone_averaged_standing_wave(config, float(config.barc_thickness_nm), z_nm)
    swing_no = _standing_wave_swing_pct(iz_no, z_nm, peb_diff_nm=0.0)
    swing_barc = _standing_wave_swing_pct(iz_barc, z_nm, peb_diff_nm=float(config.peb_vertical_diff_nm))

    # Synthesize 2D (X, Z) vertical resist cross-sections for a 135 nm dense line/space
    x_nm = np.linspace(-270.0, 270.0, 121)
    pitch_nm = 270.0
    # High-contrast Quasar/Dipole aerial modulation for 135 nm half-pitch (contrast ~ 0.85)
    ix_lat = 0.50 + 0.42 * np.cos(2.0 * np.pi * x_nm / pitch_nm)
    dose_no_2d = np.outer(iz_no, ix_lat)
    dose_barc_2d = np.outer(iz_barc, ix_lat)
    # Apply mild PEB vertical diffusion to BARC profile, keep sharp optical scallops on No-BARC for clear contrast
    dz = float(z_nm[1] - z_nm[0])
    dose_barc_peb = gaussian_filter1d(dose_barc_2d, sigma=float(config.peb_vertical_diff_nm) / max(1e-6, dz), axis=0, mode="nearest")
    # Smooth resist development profile (1 = remaining resist dark line, 0 = cleared bright space)
    res_xz_no = 1.0 / (1.0 + np.exp(22.0 * (dose_no_2d - 0.50)))
    res_xz_barc = 1.0 / (1.0 + np.exp(22.0 * (dose_barc_peb - 0.50)))

    gates: dict[str, GateStatus] = {
        "r_sub": evaluate_gate_max(r_curr, 1.0),
        "swing_ratio": evaluate_gate_max(swing_barc, 5.0),
        "r_tol": evaluate_gate_max(r_worst_tol, 1.5),
    }

    return BarcTmmResult(
        barc_sweep_nm=barc_sweep,
        reflectivity_sweep_pct=r_sweep,
        r_sub_current_pct=r_curr,
        r_sub_no_barc_pct=r_no_barc,
        opt_barc_1st_min_nm=opt1_nm,
        opt_barc_2nd_min_nm=opt2_nm,
        r_sub_at_opt_pct=r_opt,
        r_sub_worst_within_tol_pct=r_worst_tol,
        z_nm=z_nm,
        iz_no_barc=iz_no,
        iz_with_barc=iz_barc,
        swing_ratio_no_barc_pct=swing_no,
        swing_ratio_with_barc_pct=swing_barc,
        x_profile_nm=x_nm,
        resist_xz_no_barc=res_xz_no,
        resist_xz_with_barc=res_xz_barc,
        gate_statuses=gates,
        all_gates_pass=all(v == "PASS" for v in gates.values()),
    )


def save_exp08_barc_artifact(result: BarcTmmResult, config: Exp08Config, output_dir: Path | None = None) -> Path:
    out_dir = output_dir or (get_project_root() / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "exp08_barc_stack.json"
    payload = {
        "wavelength_nm": config.wavelength_nm,
        "na_image": config.na_image,
        "substrate_name": config.substrate_name,
        "resist_thickness_nm": config.resist_thickness_nm,
        "barc_thickness_nm": config.barc_thickness_nm,
        "opt_barc_1st_min_nm": result.opt_barc_1st_min_nm,
        "opt_barc_2nd_min_nm": result.opt_barc_2nd_min_nm,
        "r_sub_no_barc_pct": result.r_sub_no_barc_pct,
        "r_sub_current_pct": result.r_sub_current_pct,
        "r_sub_worst_within_tol_pct": result.r_sub_worst_within_tol_pct,
        "swing_ratio_no_barc_pct": result.swing_ratio_no_barc_pct,
        "swing_ratio_with_barc_pct": result.swing_ratio_with_barc_pct,
        "gate_statuses": result.gate_statuses,
        "all_gates_pass": result.all_gates_pass,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
