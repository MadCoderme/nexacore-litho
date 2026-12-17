"""Part 7A: 3-Axis Piezo Leveling (Z, Rx, Ry) Closed-Loop Autofocus Dynamics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from b2_sim.common.config import get_project_root, load_yaml_config
from b2_sim.common.plotting import GateStatus, evaluate_gate_max


class Exp07Config(BaseModel):
    leveling_mode: Literal["3-Axis (Z, Rx, Ry)", "1-Axis (Z Only)"] = "3-Axis (Z, Rx, Ry)"
    scan_speed_mm_s: float = Field(default=8.0, ge=1.0, le=20.0)
    wafer_bow_um: float = Field(default=15.0, ge=0.0, le=40.0)
    local_topo_nm: float = Field(default=120.0, ge=0.0, le=400.0)
    floor_class: Literal["Quiet Lab VC-C", "Standard Lab VC-A", "Noisy Floor"] = "Quiet Lab VC-C"
    iso_cutoff_hz: float = Field(default=2.5, ge=1.0, le=10.0)
    piezo_res_hz: float = Field(default=350.0, ge=100.0, le=800.0)
    piezo_damping: float = Field(default=0.65, ge=0.2, le=1.5)
    sensor_latency_ms: float = Field(default=0.30, ge=0.05, le=2.0)
    kp: float = Field(default=0.65, ge=0.05, le=5.0)
    ki: float = Field(default=180.0, ge=0.0, le=1000.0)
    kd: float = Field(default=0.00015, ge=0.0, le=0.005)
    field_size_um: float = Field(default=200.0, ge=100.0, le=350.0)
    # Part 7B
    resist_diff_nm: float = Field(default=18.0, ge=5.0, le=40.0)
    c_dill: float = Field(default=2.2, ge=0.5, le=6.0)
    dev_threshold: float = Field(default=0.56, ge=0.2, le=0.8)
    dev_steepness: float = Field(default=22.0, ge=5.0, le=60.0)
    amc_nh3_ppb: float = Field(default=1.0, ge=0.2, le=30.0)
    ped_minutes: float = Field(default=15.0, ge=0.0, le=60.0)
    dilt_iterations: int = Field(default=100, ge=10, le=200)
    dilt_lr: float = Field(default=0.12, ge=0.01, le=0.30)
    pvb_weight: float = Field(default=0.35, ge=0.0, le=2.0)
    gap_weight: float = Field(default=0.60, ge=0.0, le=3.0)
    defocus_pvb_nm: float = Field(default=150.0, ge=50.0, le=300.0)
    dilt_source_mode: str = "Auto"
    violate_45deg_drc: bool = False
    layout_name: str = "130 nm 6T SRAM Bitcell"


def load_exp07_config(path: Path | None = None) -> Exp07Config:
    cfg_path = path or (get_project_root() / "configs" / "exp07_mechatronics_dilt.yaml")
    if cfg_path.exists():
        return Exp07Config(**load_yaml_config(cfg_path))
    return Exp07Config()


@dataclass
class MechatronicsResult:
    time_s: np.ndarray
    wafer_z_nm: np.ndarray
    residual_z_only_nm: np.ndarray
    residual_3axis_nm: np.ndarray
    active_residual_nm: np.ndarray
    rms_z_only_nm: float
    rms_3axis_nm: float
    active_rms_nm: float
    peak_error_nm: float
    freq_hz: np.ndarray
    error_psd_nm2_hz: np.ndarray
    gate_statuses: dict[str, GateStatus]
    all_gates_pass: bool


def run_mechatronics_7a(config: Exp07Config, seed: int = 42) -> MechatronicsResult:
    """Simulate continuous-scan closed-loop 1-axis Z vs 3-axis (Z, Rx, Ry) piezo chuck focus tracking."""
    rng = np.random.default_rng(seed)
    fs = 8000.0  # 8 kHz servo loop for clean stability margin at 350 Hz piezo resonance
    dt = 1.0 / fs
    t_dur = 0.50  # 0.5 s scan window (4 mm at 8 mm/s)
    n_steps = int(t_dur * fs)
    t = np.arange(n_steps, dtype=float) * dt
    x_scan_mm = t * float(config.scan_speed_mm_s)

    # 1. Wafer bow (parabolic over 100 mm wafer -> slope across 4 mm scan) + local die topography
    wafer_r_mm = 50.0
    x_pos_mm = 25.0 + x_scan_mm  # Mid-radius where local slope is steep!
    z_bow_nm = float(config.wafer_bow_um) * 1000.0 * ((x_pos_mm / wafer_r_mm) ** 2 - (25.0 / wafer_r_mm) ** 2)
    # Local die topography (smooth 2 mm spatial period + 0.5 mm ripple)
    z_topo_nm = float(config.local_topo_nm) * (0.65 * np.sin(2.0 * np.pi * x_scan_mm / 1.8) + 0.35 * np.cos(2.0 * np.pi * x_scan_mm / 0.6))
    # Local wafer slope dz/dx (rad) -> creates field-edge tilt defocus = slope * (FOV / 2)!
    slope_rad = np.gradient(z_bow_nm + z_topo_nm, x_scan_mm * 1e6 + 1e-12)
    half_fov_nm = 0.5 * float(config.field_size_um) * 1000.0
    tilt_edge_err_nm = slope_rad * half_fov_nm

    # 2. Floor vibration (VC-C = 12.5 um/s, VC-A = 50 um/s, Noisy = 200 um/s) filtered by pneumatic table
    floor_rms_nm = {"Quiet Lab VC-C": 22.0, "Standard Lab VC-A": 85.0, "Noisy Floor": 320.0}[config.floor_class]
    freqs = np.fft.rfftfreq(n_steps, d=dt)
    spec = rng.standard_normal(freqs.size) + 1j * rng.standard_normal(freqs.size)
    # Table transmissibility T(f) = sqrt(1 + (2*zeta*r)^2) / sqrt((1-r^2)^2 + (2*zeta*r)^2)
    r_iso = freqs / max(0.5, float(config.iso_cutoff_hz))
    zeta_iso = 0.25
    trans = np.sqrt(1.0 + (2.0 * zeta_iso * r_iso) ** 2) / np.sqrt((1.0 - r_iso**2) ** 2 + (2.0 * zeta_iso * r_iso) ** 2 + 1e-9)
    # 1/f floor velocity spectrum (1-100 Hz)
    floor_env = np.where((freqs >= 1.0) & (freqs <= 120.0), 1.0 / np.maximum(1.0, freqs), 0.0)
    z_vib = np.fft.irfft(spec * floor_env * trans, n=n_steps)
    z_vib = (z_vib / max(1e-12, float(np.std(z_vib)))) * floor_rms_nm

    z_ref = z_bow_nm + z_topo_nm + z_vib

    # 3. Discrete-time 2nd-order piezo plant + sensor latency + PID closed-loop tracking
    wn = 2.0 * np.pi * float(config.piezo_res_hz)
    zeta = float(config.piezo_damping)
    delay_steps = max(1, int(round((config.sensor_latency_ms * 1e-3) / dt)))

    def _simulate_pid_loop(ref: np.ndarray) -> np.ndarray:
        y = np.zeros(n_steps, dtype=float)
        v = 0.0
        integ = 0.0
        prev_e = 0.0
        err_buf = np.zeros(delay_steps, dtype=float)
        for k in range(1, n_steps):
            e_now = ref[k] - y[k - 1]
            e_meas = err_buf[0]
            err_buf[:-1] = err_buf[1:]
            err_buf[-1] = e_now
            integ = float(np.clip(integ + e_meas * dt, -5e4, 5e4))
            deriv = (e_meas - prev_e) / dt
            prev_e = e_meas
            u_cmd = y[k - 1] + float(config.kp * e_meas + config.ki * integ + config.kd * deriv)
            # 2nd-order piezo chuck acceleration (damped actuator following position command u_cmd)
            a = (wn**2) * (u_cmd - y[k - 1]) - 2.0 * zeta * wn * v
            v += a * dt
            y[k] = y[k - 1] + v * dt
        return ref - y

    res_z_track = _simulate_pid_loop(z_ref)
    # 1-Axis Z-Only leaves field-edge wafer tilt completely uncorrected!
    res_1axis = res_z_track + tilt_edge_err_nm
    # 3-Axis (Z, Rx, Ry) tracks tilt dynamically with the same piezo servo bandwidth!
    res_tilt_track = _simulate_pid_loop(tilt_edge_err_nm)
    res_3axis = res_z_track + res_tilt_track

    # Discard initial 10% transient
    s0 = n_steps // 10
    rms_1ax = float(np.sqrt(np.mean(res_1axis[s0:] ** 2)))
    rms_3ax = float(np.sqrt(np.mean(res_3axis[s0:] ** 2)))
    active_res = res_3axis if config.leveling_mode.startswith("3-Axis") else res_1axis
    active_rms = rms_3ax if config.leveling_mode.startswith("3-Axis") else rms_1ax

    # Error PSD
    psd_f = np.fft.rfftfreq(n_steps - s0, d=dt)
    psd_val = (np.abs(np.fft.rfft(active_res[s0:])) ** 2) / (fs * (n_steps - s0))

    gates: dict[str, GateStatus] = {
        "focus_rms": evaluate_gate_max(active_rms, 40.0),
    }
    return MechatronicsResult(
        time_s=t[s0:],
        wafer_z_nm=z_ref[s0:],
        residual_z_only_nm=res_1axis[s0:],
        residual_3axis_nm=res_3axis[s0:],
        active_residual_nm=active_res[s0:],
        rms_z_only_nm=rms_1ax,
        rms_3axis_nm=rms_3ax,
        active_rms_nm=active_rms,
        peak_error_nm=float(np.max(np.abs(active_res[s0:]))),
        freq_hz=psd_f[1:],
        error_psd_nm2_hz=np.maximum(psd_val[1:], 1e-12),
        gate_statuses=gates,
        all_gates_pass=all(v == "PASS" for v in gates.values()),
    )


def save_exp07_mechatronics_artifact(result: MechatronicsResult, config: Exp07Config, output_dir: Path | None = None) -> Path:
    out_dir = output_dir or (get_project_root() / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "exp07_mechatronics_budget.json"
    payload = {
        "leveling_mode": config.leveling_mode,
        "scan_speed_mm_s": config.scan_speed_mm_s,
        "floor_class": config.floor_class,
        "rms_1axis_z_only_nm": result.rms_z_only_nm,
        "rms_3axis_z_rx_ry_nm": result.rms_3axis_nm,
        "active_rms_nm": result.active_rms_nm,
        "peak_error_nm": result.peak_error_nm,
        "gate_statuses": result.gate_statuses,
        "all_gates_pass": result.all_gates_pass,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
