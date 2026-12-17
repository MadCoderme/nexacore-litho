"""Pydantic configuration schemas and YAML loaders for Architecture B2."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[3]


class B2GatesConfig(BaseModel):
    rms_wfe_max_nm: float = 13.3
    strehl_min: float = 0.90
    na_tol: float = 0.005
    magnification_tol: float = 0.5
    telecentricity_max_deg: float = 0.30
    distortion_max_nm: float = 15.0
    min_clearance_mm: float = 5.0
    working_distance_min_mm: float = 10.0
    max_freeform_departure_um: float = 100.0


class SystemB2BaselineConfig(BaseModel):
    optics_architecture: str = "catadioptric_fused_silica_mirror"
    glass_material: str = "Corning_7980_UV_Fused_Silica"
    ar_coating_reflectivity_pct: float = Field(default=0.25, ge=0.05, le=5.0)
    alignment_architecture: str = "off_axis_dedicated_invar_bridge"
    baseline_offset_mm: float = Field(default=35.0, ge=15.0, le=80.0)
    bridge_material: str = "Invar-36"
    cte_ppm_per_k: float = Field(default=1.2, ge=0.01, le=30.0)
    wavelength_nm: float = Field(default=266.0, gt=0)
    align_wavelength_nm: float = Field(default=632.8, gt=0)
    inspect_wavelength_nm: float = Field(default=532.0, gt=0)
    na_image: float = Field(default=0.65, gt=0.1, lt=1.0)
    demagnification: float = Field(default=50.0, gt=1.0)
    field_size_um: float = Field(default=200.0, gt=10.0)
    working_distance_min_mm: float = Field(default=10.0, gt=0.0)
    dmd_pitch_um: float = Field(default=10.8, gt=0.0)
    dmd_cols: int = Field(default=1920, gt=0)
    dmd_rows: int = Field(default=1080, gt=0)
    dmd_tilt_deg: float = Field(default=12.0, gt=0.0)
    dmd_fill_factor: float = Field(default=0.92, gt=0.0, le=1.0)
    dmd_max_irradiance_mw_cm2: float = Field(default=2.0, gt=0.0)
    gates: B2GatesConfig = Field(default_factory=B2GatesConfig)


class Exp01WeightsConfig(BaseModel):
    wfe: float = 1.0
    telecentricity: float = 2.0
    distortion: float = 1.5
    clearance: float = 5.0
    working_distance: float = 3.0
    freeform_departure: float = 0.25
    magnification: float = 2.0


class Exp01OpticsConfig(BaseModel):
    topology: Literal["Catadioptric", "2-Mirror", "3-Mirror", "4-Mirror"] = "Catadioptric"
    freeform_basis: Literal["Conic", "Zernike", "Chebyshev"] = "Zernike"
    max_poly_order: int = Field(default=6, ge=0, le=15)
    na_image: float = Field(default=0.65, ge=0.45, le=0.75)
    demagnification: float = Field(default=50.0, ge=30.0, le=80.0)
    field_size_um: float = Field(default=200.0, ge=100.0, le=350.0)
    field_grid_n: int = Field(default=3, ge=3, le=5)
    max_iterations: int = Field(default=80, ge=5, le=500)
    num_pupil_rings: int = Field(default=6, ge=3, le=16)
    weights: Exp01WeightsConfig = Field(default_factory=Exp01WeightsConfig)
    off_axis_tilt_deg: float = Field(default=12.0, ge=0.0, le=35.0)
    decenter_scale_mm: float = Field(default=20.0, ge=0.0, le=150.0)
    # Catadioptric & Option C Metrology Audit Controls
    ar_coating_reflectivity_pct: float = Field(default=0.25, ge=0.1, le=4.0)
    mirror_reflectivity_pct: float = Field(default=88.0, ge=70.0, le=98.0)
    laser_bandwidth_nm: float = Field(default=0.01, ge=0.001, le=15.0)
    laser_rep_rate_khz: float = Field(default=50.0, ge=10.0, le=200.0)
    wafer_irradiance_mw_cm2: float = Field(default=100.0, ge=10.0, le=500.0)
    bridge_material: Literal["Invar-36", "Zerodur", "Titanium", "Aluminum"] = "Invar-36"
    baseline_offset_mm: float = Field(default=35.0, ge=25.0, le=60.0)
    thermal_stability_k: float = Field(default=0.10, ge=0.02, le=1.0)


class Exp02IlluminationConfig(BaseModel):
    source_mode: Literal["266 nm DPSS Laser", "265 nm AlGaN LED", "Custom Bandwidth"] = "266 nm DPSS Laser"
    wavelength_nm: float = Field(default=266.0, gt=150.0, lt=500.0)
    spectral_fwhm_nm: float = Field(default=0.01, ge=0.001, le=30.0)
    dmd_pitch_um: float = Field(default=10.8, ge=5.0, le=20.0)
    dmd_tilt_deg: float = Field(default=12.0, ge=8.0, le=18.0)
    dmd_fill_factor: float = Field(default=0.92, ge=0.75, le=0.98)
    via_radius_frac: float = Field(default=0.08, ge=0.0, le=0.20)
    incident_angle_deg: float = Field(default=24.0, ge=15.0, le=36.0)
    na_obj: float = Field(default=0.013, ge=0.005, le=0.030)
    demagnification: float = Field(default=50.0, ge=30.0, le=80.0)
    n_mirrors_patch: int = Field(default=32, ge=16, le=64)
    n_pulses: int = Field(default=200, ge=1, le=1000)
    diffuser_roughness_um: float = Field(default=0.6, ge=0.05, le=3.0)
    diffuser_corr_len_um: float = Field(default=8.0, ge=1.0, le=40.0)
    source_power_mw: float = Field(default=4.0, ge=0.2, le=500.0)
    homogenizer_eff: float = Field(default=0.80, ge=0.3, le=0.98)
    n_reflective_mirrors: int = Field(default=4, ge=2, le=6)
    mirror_reflectivity: float = Field(default=0.89, ge=0.70, le=0.98)
    dmd_active_area_cm2: float = Field(default=2.4, ge=0.5, le=5.0)
    wafer_field_um: float = Field(default=200.0, ge=100.0, le=350.0)


class Exp03AerialBossungConfig(BaseModel):
    wavelength_nm: float = Field(default=266.0, gt=150.0, lt=500.0)
    na_image: float = Field(default=0.65, ge=0.40, le=0.85)
    pixel_size_nm: float = Field(default=2.0, ge=1.0, le=8.0)
    grid_size: int = Field(default=256, ge=128, le=1024)
    high_res_grid_size: int = Field(default=512, ge=256, le=1024)
    source_mode: Literal["Conventional", "Annular", "Quasar", "X-Dipole", "Y-Dipole"] = "X-Dipole"
    sigma_in: float = Field(default=0.55, ge=0.0, le=0.90)
    sigma_out: float = Field(default=0.88, ge=0.10, le=0.98)
    opening_angle_deg: float = Field(default=35.0, ge=10.0, le=80.0)
    polarization: Literal["Unpolarized", "TE", "TM", "X-Pol", "Y-Pol"] = "Unpolarized"
    imaging_model: Literal["Vector", "Scalar"] = "Vector"
    pupil_mode: Literal["Ideal", "Target-Spec B2 (<13.3 nm)", "Loaded Exp 1 Pupil"] = "Target-Spec B2 (<13.3 nm)"
    pattern_type: Literal["Dense L/S", "Isolated Line", "2D Contacts", "Nested L-Bars"] = "Dense L/S"
    target_cd_nm: float = Field(default=145.0, ge=80.0, le=300.0)
    pitch_ratio: float = Field(default=2.0, ge=1.8, le=6.0)
    defocus_nm: float = Field(default=0.0, ge=-600.0, le=600.0)
    resist_threshold: float = Field(default=0.30, ge=0.10, le=0.60)
    bossung_defocus_max_nm: float = Field(default=450.0, ge=150.0, le=600.0)
    bossung_n_defocus: int = Field(default=11, ge=5, le=21)
    dose_offsets_pct: list[float] = Field(default_factory=lambda: [-12.0, -6.0, 0.0, 6.0, 12.0])
    cd_tol_pct: float = Field(default=10.0, ge=5.0, le=20.0)


class Exp04ObliqueScanConfig(BaseModel):
    wavelength_nm: float = Field(default=266.0, gt=150.0, lt=500.0)
    na_image: float = Field(default=0.65, ge=0.40, le=0.85)
    demagnification: float = Field(default=50.0, ge=30.0, le=80.0)
    dmd_pitch_um: float = Field(default=10.8, ge=5.0, le=20.0)
    oblique_k: int = Field(default=8, ge=2, le=32)
    layout_name: str = "130 nm 6T SRAM Bitcell"
    source_mode: Literal["Conventional", "Annular", "Quasar", "X-Dipole", "Y-Dipole"] = "Quasar"
    sigma_in: float = Field(default=0.55, ge=0.0, le=0.90)
    sigma_out: float = Field(default=0.88, ge=0.10, le=0.98)
    opening_angle_deg: float = Field(default=35.0, ge=10.0, le=80.0)
    polarization: Literal["Unpolarized", "TE", "TM"] = "Unpolarized"
    encoder_jitter_nm: float = Field(default=15.0, ge=0.0, le=45.0)
    dead_mirror_rate_pct: float = Field(default=0.10, ge=0.0, le=3.0)
    laser_pulse_noise_pct: float = Field(default=2.0, ge=0.0, le=10.0)
    dmd_preset: str = "TI DLP9500UV (10.8 µm, 23.1 kHz)"
    dmd_max_rate_khz: float = Field(default=23.1, ge=0.5, le=100.0)
    fpga_sync_latency_us: float = Field(default=0.50, ge=0.05, le=5.0)
    laser_rep_rate_khz: float = Field(default=50.0, ge=10.0, le=500.0)
    scan_speed_mm_s: float = Field(default=4.5, ge=0.5, le=25.0)
    die_size_mm: float = Field(default=10.0, ge=2.0, le=25.0)
    resist_threshold: float = Field(default=0.40, ge=0.10, le=0.60)
    pixel_size_nm: float = Field(default=4.0, ge=2.0, le=8.0)


def load_yaml_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml_config(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def load_system_baseline(path: Path | None = None) -> SystemB2BaselineConfig:
    cfg_path = path or (get_project_root() / "configs" / "system_b2_baseline.yaml")
    if cfg_path.exists():
        return SystemB2BaselineConfig(**load_yaml_config(cfg_path))
    return SystemB2BaselineConfig()


def load_exp01_config(path: Path | None = None) -> Exp01OpticsConfig:
    cfg_path = path or (get_project_root() / "configs" / "exp01_optics.yaml")
    if cfg_path.exists():
        return Exp01OpticsConfig(**load_yaml_config(cfg_path))
    return Exp01OpticsConfig()


def load_exp02_config(path: Path | None = None) -> Exp02IlluminationConfig:
    cfg_path = path or (get_project_root() / "configs" / "exp02_illumination.yaml")
    if cfg_path.exists():
        return Exp02IlluminationConfig(**load_yaml_config(cfg_path))
    return Exp02IlluminationConfig()


def load_exp03_config(path: Path | None = None) -> Exp03AerialBossungConfig:
    cfg_path = path or (get_project_root() / "configs" / "exp03_aerial_bossung.yaml")
    if cfg_path.exists():
        return Exp03AerialBossungConfig(**load_yaml_config(cfg_path))
    return Exp03AerialBossungConfig()


def load_exp04_config(path: Path | None = None) -> Exp04ObliqueScanConfig:
    cfg_path = path or (get_project_root() / "configs" / "exp04_oblique_scan.yaml")
    if cfg_path.exists():
        return Exp04ObliqueScanConfig(**load_yaml_config(cfg_path))
    return Exp04ObliqueScanConfig()
