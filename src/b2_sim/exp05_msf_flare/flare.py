"""Synthetic SPDT vs MRF mirror PSD roughness generator, Rayleigh-Rice TIS, and Kirk dark-box flare."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from b2_sim.common.config import get_project_root, load_yaml_config
from b2_sim.common.plotting import GateStatus, evaluate_gate_max
from b2_sim.exp03_vector_aerial.bossung import generate_test_pattern, measure_1d_cd_nils
from b2_sim.exp03_vector_aerial.engine import VectorAbbeEngine


class Exp05Config(BaseModel):
    wavelength_nm: float = Field(default=266.0, gt=150.0)
    na_image: float = Field(default=0.65, gt=0.1, lt=1.0)
    polish_process: Literal["MRF Superpolished Zerodur", "SPDT Electroless-Nickel", "Custom"] = "MRF Superpolished Zerodur"
    n_mirrors: int = Field(default=2, ge=1, le=6)
    msf_rms_nm: float = Field(default=0.45, ge=0.05, le=10.0)
    hsf_rms_nm: float = Field(default=0.25, ge=0.05, le=10.0)
    psd_slope: float = Field(default=2.2, ge=1.2, le=4.0)
    spdt_ripple_nm: float = Field(default=0.0, ge=0.0, le=5.0)
    ghost_flare_pct: float = Field(default=0.0175, ge=0.0, le=2.0)
    target_cd_nm: float = Field(default=140.0, ge=90.0, le=220.0)
    grid_size: int = Field(default=256, ge=128, le=512)


def load_exp05_config(path: Path | None = None) -> Exp05Config:
    cfg_path = path or (get_project_root() / "configs" / "exp05_msf_flare.yaml")
    if cfg_path.exists():
        return Exp05Config(**load_yaml_config(cfg_path))
    return Exp05Config()


@dataclass
class Exp05FullResult:
    height_map_nm: np.ndarray
    psd_freq_inv_mm: np.ndarray
    psd_1d_nm2_mm2: np.ndarray
    tis_per_mirror_analytical_pct: float
    tis_per_mirror_numerical_pct: float
    total_tis_system_pct: float
    kirk_flare_pct: float
    nils_ideal: float
    nils_flared: float
    nils_degradation_pct: float
    kirk_box_image: np.ndarray
    spdt_comparison_flare_pct: float
    max_allowed_sigma_per_mirror_nm: float
    gate_statuses: dict[str, GateStatus]
    all_gates_pass: bool


def compute_analytical_tis(sigma_rms_nm: float, wavelength_nm: float = 266.0) -> float:
    """Exact Rayleigh-Rice Total Integrated Scatter: TIS = 1 - exp(-(4*pi*sigma/lambda)^2)."""
    arg = (4.0 * np.pi * float(sigma_rms_nm) / float(wavelength_nm)) ** 2
    return float(1.0 - np.exp(-arg))


def generate_mirror_roughness_map(
    sigma_rms_nm: float,
    psd_slope: float = 2.2,
    spdt_ripple_nm: float = 0.0,
    grid_n: int = 256,
    aperture_mm: float = 40.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a 2D synthetic mirror surface height map h(x,y) (nm) from an isotropic fractal PSD."""
    rng = np.random.default_rng(seed)
    dx_mm = aperture_mm / float(grid_n)
    freqs = np.fft.fftfreq(grid_n, d=dx_mm)
    fx, fy = np.meshgrid(freqs, freqs)
    f_r = np.hypot(fx, fy)
    f0 = 1.0 / aperture_mm

    # ABC / power-law PSD envelope (zero DC piston)
    amp_spec = np.where(f_r > 0.0, (f_r / f0) ** (-0.5 * (psd_slope + 1.0)), 0.0)
    # Band-limit low-order figure errors (< 2 cycles/aperture) so this represents MSF/HSF roughness
    amp_spec = np.where(f_r >= 2.0 * f0, amp_spec, 0.0)

    white = rng.standard_normal((grid_n, grid_n))
    h_raw = np.real(np.fft.ifft2(np.fft.fft2(white) * amp_spec))
    h_raw -= float(np.mean(h_raw))
    std_raw = float(np.std(h_raw))
    h_nm = (h_raw / max(1e-12, std_raw)) * float(sigma_rms_nm) if sigma_rms_nm > 0 else np.zeros_like(h_raw)

    # Optional periodic SPDT diamond-turning concentric grooves
    if spdt_ripple_nm > 0.0:
        coords = (np.arange(grid_n, dtype=float) - grid_n / 2.0) * dx_mm
        xx, yy = np.meshgrid(coords, coords)
        rr = np.hypot(xx, yy)
        groove = np.sin(2.0 * np.pi * rr / 0.65)
        groove *= float(spdt_ripple_nm) * np.sqrt(2.0)
        h_nm = h_nm + groove
        h_nm -= float(np.mean(h_nm))

    # Radially averaged 1D PSD for plotting
    fft2_pow = (np.abs(np.fft.fft2(h_nm)) ** 2) * (dx_mm**2) / float(grid_n * grid_n)
    f_bins = np.linspace(2.0 * f0, 0.5 / dx_mm, 40)
    psd_1d = np.zeros(len(f_bins) - 1, dtype=float)
    f_mid = 0.5 * (f_bins[:-1] + f_bins[1:])
    for i in range(len(f_mid)):
        m = (f_r >= f_bins[i]) & (f_r < f_bins[i + 1])
        psd_1d[i] = float(np.mean(fft2_pow[m])) if np.any(m) else 1e-12
    return h_nm, f_mid, np.maximum(psd_1d, 1e-12)


def compute_numerical_tis_from_height_map(
    height_map_nm: np.ndarray,
    wavelength_nm: float = 266.0,
) -> float:
    """Compute numerical Total Integrated Scatter from 2D FFT of reflected phase screen exp(i*4*pi*h/lambda)."""
    phase = (4.0 * np.pi / float(wavelength_nm)) * height_map_nm
    e_field = np.exp(1j * phase)
    spec = np.fft.fft2(e_field) / float(e_field.size)
    # Specular (unscattered) fraction is the DC (0,0) intensity |<exp(i*phi)>|^2
    specular_frac = float(np.abs(spec[0, 0]) ** 2)
    return float(np.clip(1.0 - specular_frac, 0.0, 1.0))


def run_exp05(config: Exp05Config) -> Exp05FullResult:
    """Run Experiment 5: synthetic roughness PSD, TIS check, Kirk dark-box flare, and 140 nm NILS impact."""
    sigma_eff = float(np.hypot(config.msf_rms_nm, config.hsf_rms_nm))
    h_map, f_mid, psd_1d = generate_mirror_roughness_map(
        sigma_rms_nm=sigma_eff,
        psd_slope=config.psd_slope,
        spdt_ripple_nm=config.spdt_ripple_nm,
        grid_n=config.grid_size,
    )
    sigma_total_map = float(np.std(h_map))
    tis_ana = compute_analytical_tis(sigma_total_map, config.wavelength_nm)
    tis_num = compute_numerical_tis_from_height_map(h_map, config.wavelength_nm)

    # Multi-mirror incoherent scatter accumulation + Catadioptric double-bounce ghost flare
    sys_tis_frac = 1.0 - (1.0 - tis_num) ** int(config.n_mirrors)
    total_flare_frac = float(np.clip(sys_tis_frac + config.ghost_flare_pct / 100.0, 0.0, 0.95))

    # Kirk dark-box image (128x128 wafer field, central dark chrome square in bright clear field)
    kn = 128
    box = np.ones((kn, kn), dtype=float)
    b0, b1 = kn // 2 - kn // 6, kn // 2 + kn // 6
    box[b0:b1, b0:b1] = 0.0
    # Wide-angle flare fills the dark box center with uniform background proportion F * I_clear
    from scipy.ndimage import gaussian_filter
    psf_core = gaussian_filter(box, sigma=1.2)
    kirk_img = (1.0 - total_flare_frac) * psf_core + total_flare_frac * 1.0
    kirk_flare_pct = float(kirk_img[kn // 2, kn // 2] / max(1e-9, float(kirk_img[4, 4]))) * 100.0

    # NILS degradation on 140 nm dense L/S via VectorAbbeEngine
    engine = VectorAbbeEngine(wavelength_nm=config.wavelength_nm, na_image=config.na_image, pixel_size_nm=2.0, grid_size=192)
    mask, dark_feat = generate_test_pattern("Dense L/S", config.target_cd_nm, 2.0, grid_size=192, pixel_size_nm=2.0)
    aerial_ideal = engine.compute_aerial_image(
        mask=mask, source_mode="X-Dipole", sigma_in=0.60, sigma_out=0.90, polarization="TE", source_grid_n=11
    )
    aerial_flared = (1.0 - total_flare_frac) * aerial_ideal + total_flare_frac * float(np.mean(aerial_ideal))
    x_nm = (np.arange(192, dtype=float) - 96.0) * 2.0
    _, nils_ideal, _ = measure_1d_cd_nils(x_nm, aerial_ideal[96, :], threshold=0.46, dark_feature=dark_feat)
    _, nils_flared, _ = measure_1d_cd_nils(x_nm, aerial_flared[96, :], threshold=0.46, dark_feature=dark_feat)
    nils_deg_pct = 100.0 * max(0.0, (nils_ideal - nils_flared) / max(1e-9, nils_ideal))

    # SPDT electroless-nickel comparison (3.0 nm RMS roughness per mirror)
    spdt_tis = 1.0 - (1.0 - compute_analytical_tis(3.0, config.wavelength_nm)) ** int(config.n_mirrors)
    spdt_flare_pct = (spdt_tis + config.ghost_flare_pct / 100.0) * 100.0

    # Derived RFQ spec: max RMS roughness per mirror to stay under 2.5% total flare
    avail_tis = max(1e-4, 0.025 - config.ghost_flare_pct / 100.0)
    per_m_tis = 1.0 - (1.0 - avail_tis) ** (1.0 / max(1, config.n_mirrors))
    max_sigma_rfq_nm = float((config.wavelength_nm / (4.0 * np.pi)) * np.sqrt(-np.log(max(1e-6, 1.0 - per_m_tis))))

    gates: dict[str, GateStatus] = {
        "kirk_flare": evaluate_gate_max(kirk_flare_pct, 2.5),
        "nils_degradation": evaluate_gate_max(nils_deg_pct, 8.0),
    }
    return Exp05FullResult(
        height_map_nm=h_map,
        psd_freq_inv_mm=f_mid,
        psd_1d_nm2_mm2=psd_1d,
        tis_per_mirror_analytical_pct=tis_ana * 100.0,
        tis_per_mirror_numerical_pct=tis_num * 100.0,
        total_tis_system_pct=sys_tis_frac * 100.0,
        kirk_flare_pct=kirk_flare_pct,
        nils_ideal=nils_ideal,
        nils_flared=nils_flared,
        nils_degradation_pct=nils_deg_pct,
        kirk_box_image=kirk_img,
        spdt_comparison_flare_pct=spdt_flare_pct,
        max_allowed_sigma_per_mirror_nm=max_sigma_rfq_nm,
        gate_statuses=gates,
        all_gates_pass=all(v == "PASS" for v in gates.values()),
    )


def save_exp05_artifact(result: Exp05FullResult, config: Exp05Config, output_dir: Path | None = None) -> Path:
    """Export artifacts/exp05_mirror_polish_rfq.json."""
    out_dir = output_dir or (get_project_root() / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "exp05_mirror_polish_rfq.json"
    payload = {
        "polish_process": config.polish_process,
        "wavelength_nm": config.wavelength_nm,
        "n_mirrors": config.n_mirrors,
        "msf_rms_nm": config.msf_rms_nm,
        "hsf_rms_nm": config.hsf_rms_nm,
        "tis_per_mirror_analytical_pct": result.tis_per_mirror_analytical_pct,
        "tis_per_mirror_numerical_pct": result.tis_per_mirror_numerical_pct,
        "kirk_flare_pct": result.kirk_flare_pct,
        "spdt_comparison_flare_pct": result.spdt_comparison_flare_pct,
        "nils_ideal": result.nils_ideal,
        "nils_flared": result.nils_flared,
        "nils_degradation_pct": result.nils_degradation_pct,
        "derived_rfq_max_sigma_per_mirror_nm": result.max_allowed_sigma_per_mirror_nm,
        "gate_statuses": result.gate_statuses,
        "all_gates_pass": result.all_gates_pass,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
