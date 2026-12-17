"""Oblique Continuous-Scanning (OS3L) frame compiler, error injection, and static stitch comparison."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import label, map_coordinates

from b2_sim.common.config import Exp04ObliqueScanConfig, get_project_root
from b2_sim.common.gds_library import load_layout_mask
from b2_sim.common.plotting import GateStatus, evaluate_gate_max
from b2_sim.exp03_vector_aerial.engine import (
    VectorAbbeEngine,
    load_exp01_zernike_pupil,
    target_spec_b2_zernike_waves,
)


DMD_PRESETS: dict[str, tuple[float, float]] = {
    "TI DLP9500UV (10.8 µm, 23.1 kHz)": (10.8, 23.1),
    "TI DLP7000UV (13.68 µm, 32.5 kHz)": (13.68, 32.5),
    "Fraunhofer IPMS ASLM1M (2.0 kHz)": (10.8, 2.0),
    "Custom Modulator": (10.8, 23.1),
}


@dataclass
class ThroughputMetrics:
    virtual_grid_nm: float
    tilt_angle_deg: float
    native_pixel_nm: float
    oblique_write_time_min: float
    static_write_time_min: float
    speedup_factor: float
    n_swaths: int
    required_dmd_rate_khz: float = 0.0
    dmd_max_rate_khz: float = 23.1
    fpga_sync_error_nm: float = 0.0
    pulses_per_pixel_dwell: float = 0.0
    timing_ok: bool = True


@dataclass
class Exp04FullResult:
    target_mask: np.ndarray
    static_dmd_mask: np.ndarray
    oblique_dmd_mask: np.ndarray
    static_dose_map: np.ndarray
    oblique_dose_map: np.ndarray
    x_nm: np.ndarray
    gds_bytes: bytes
    blank_field_ripple_pct: float
    oblique_epe_rms_nm: float
    static_epe_rms_nm: float
    oblique_iou: float
    static_iou: float
    throughput: ThroughputMetrics
    gate_statuses: dict[str, GateStatus]
    all_gates_pass: bool
    target_fg_count: int = 1
    target_hole_count: int = 0
    oblique_fg_count: int = 1
    oblique_hole_count: int = 0
    topology_intact: bool = True


def simulate_static_stitch_mask(
    target_mask: np.ndarray,
    pixel_size_nm: float,
    native_pixel_nm: float = 216.0,
    stitch_seam_nm: float = 20.0,
) -> np.ndarray:
    """Quantize target layout onto coarse 216 nm native DMD pixels + central swath stitch seam."""
    h, w = target_mask.shape
    block = max(1, int(round(native_pixel_nm / pixel_size_nm)))
    out = np.zeros_like(target_mask, dtype=np.float64)
    for y0 in range(0, h, block):
        for x0 in range(0, w, block):
            patch = target_mask[y0 : min(h, y0 + block), x0 : min(w, x0 + block)]
            val = 1.0 if float(np.mean(patch)) >= 0.5 else 0.0
            out[y0 : min(h, y0 + block), x0 : min(w, x0 + block)] = val

    # Inject a realistic 20 nm swath stitch misalignment seam down the middle of the field
    seam_px = max(1, int(round(stitch_seam_nm / pixel_size_nm)))
    mid_x = w // 2
    out[:, mid_x : min(w, mid_x + seam_px)] *= 0.65
    return out


def simulate_oblique_scan_mask(
    target_mask: np.ndarray,
    pixel_size_nm: float,
    native_pixel_nm: float = 216.0,
    oblique_k: int = 8,
    encoder_jitter_nm: float = 15.0,
    dead_mirror_rate_pct: float = 0.10,
    laser_pulse_noise_pct: float = 2.0,
    seed: int = 42,
) -> np.ndarray:
    """Simulate K-pass oblique continuous scanning (alpha = arctan(1/K)) with error injection.

    Each wafer pixel is exposed by K distinct tilted DMD micromirrors across K encoder-triggered passes,
    synthesizing a virtual address grid of native_pixel_nm / K and averaging out dead pixels & pulse noise.
    """
    rng = np.random.default_rng(seed)
    h, w = target_mask.shape
    k_passes = max(2, int(oblique_k))
    alpha = float(np.arctan(1.0 / float(k_passes)))
    cos_a, sin_a = float(np.cos(alpha)), float(np.sin(alpha))

    # Effective sub-pixel virtual grid pitch in pixels
    sub_pitch_nm = native_pixel_nm / float(k_passes)
    sub_px = max(1.0, sub_pitch_nm / pixel_size_nm)

    # Coordinate grid in wafer nm
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    accum = np.zeros((h, w), dtype=np.float64)

    # Pre-sample binary mask onto tilted virtual grid for each pass
    dead_prob = float(np.clip(dead_mirror_rate_pct, 0.0, 20.0)) / 100.0
    jitter_px = float(encoder_jitter_nm) / pixel_size_nm
    pulse_sigma = float(laser_pulse_noise_pct) / 100.0

    # Block size of one DMD mirror in wafer pixels (used for dead-mirror defect footprint)
    mirror_px = max(2, int(round(native_pixel_nm / pixel_size_nm)))
    n_my = int(np.ceil(h / mirror_px)) + 2
    n_mx = int(np.ceil(w / mirror_px)) + 2

    for m in range(k_passes):
        # Encoder trigger jitter along scan axis Y + sub-pixel phase offset
        dy_j = float(rng.normal(0.0, jitter_px)) if jitter_px > 0.0 else 0.0
        # Sub-pixel oblique phase shift along tilted grid
        phase_x = (m / float(k_passes)) * sub_px
        phase_y = (m / float(k_passes)) * sub_px + dy_j

        # Quantize coordinates to virtual sub-grid cell centers in the tilted DMD frame
        xr = (xx - w / 2.0) * cos_a + (yy - h / 2.0) * sin_a
        yr = -(xx - w / 2.0) * sin_a + (yy - h / 2.0) * cos_a
        xq = np.floor((xr + phase_x) / sub_px) * sub_px + 0.5 * sub_px - phase_x
        yq = np.floor((yr + phase_y) / sub_px) * sub_px + 0.5 * sub_px - phase_y

        # Map quantized tilted centers back to wafer coordinates
        x_sample = np.clip(xq * cos_a - yq * sin_a + w / 2.0, 0.0, w - 1.0)
        y_sample = np.clip(xq * sin_a + yq * cos_a + h / 2.0, 0.0, h - 1.0)
        frame = map_coordinates(target_mask, [y_sample, x_sample], order=1, mode="nearest")
        frame = (frame >= 0.5).astype(np.float64)

        # Inject stuck-ON (half) and stuck-OFF (half) dead micromirrors on this pass's DMD mirror grid
        if dead_prob > 0.0:
            defect_roll = rng.random((n_my, n_mx))
            stuck_off = defect_roll < (0.5 * dead_prob)
            stuck_on = (defect_roll >= (0.5 * dead_prob)) & (defect_roll < dead_prob)
            if np.any(stuck_off) or np.any(stuck_on):
                # Shift mirror grid per pass because the wafer moves under different mirrors each pass!
                iy = ((yy.astype(int) + m * (mirror_px // max(1, k_passes))) // mirror_px) % n_my
                ix = (xx.astype(int) // mirror_px) % n_mx
                frame = np.where(stuck_off[iy, ix], 0.0, frame)
                frame = np.where(stuck_on[iy, ix], 1.0, frame)

        # Laser pulse energy noise (multiplicative per pass)
        pulse_gain = max(0.5, 1.0 + float(rng.normal(0.0, pulse_sigma))) if pulse_sigma > 0.0 else 1.0
        accum += pulse_gain * frame

    return accum / float(k_passes)


def compute_blank_field_ripple(
    oblique_k: int = 8,
    pixel_size_nm: float = 4.0,
    native_pixel_nm: float = 216.0,
    grid_size: int = 128,
) -> float:
    """Measure uniform bright-field dose ripple (%) under error-free oblique scanning."""
    blank = np.ones((grid_size, grid_size), dtype=np.float64)
    dose = simulate_oblique_scan_mask(
        target_mask=blank,
        pixel_size_nm=pixel_size_nm,
        native_pixel_nm=native_pixel_nm,
        oblique_k=oblique_k,
        encoder_jitter_nm=0.0,
        dead_mirror_rate_pct=0.0,
        laser_pulse_noise_pct=0.0,
        seed=0,
    )
    m0, m1 = grid_size // 8, grid_size - grid_size // 8
    roi = dose[m0:m1, m0:m1]
    mu = max(1e-12, float(np.mean(roi)))
    ripple_pct = 100.0 * float((np.max(roi) - np.min(roi)) / (2.0 * mu))
    return ripple_pct


def compute_throughput(config: Exp04ObliqueScanConfig, wafer_field_um: float = 200.0) -> ThroughputMetrics:
    """Compute virtual grid, tilt angle, and 10x10 mm die write time (OS3L vs static step-and-stitch)."""
    native_px_nm = (config.dmd_pitch_um * 1000.0) / config.demagnification
    k = max(2, int(config.oblique_k))
    virtual_grid_nm = native_px_nm / float(k)
    tilt_deg = float(np.degrees(np.arctan(1.0 / float(k))))

    swath_width_mm = (wafer_field_um * 1e-3) * float(np.cos(np.radians(tilt_deg)))
    n_swaths = int(np.ceil(config.die_size_mm / max(1e-4, swath_width_mm)))
    # Continuous linear scan + 0.15s stage turnaround per swath
    t_oblique_s = n_swaths * (config.die_size_mm / max(0.5, config.scan_speed_mm_s) + 0.15)
    oblique_min = t_oblique_s / 60.0

    # Static step-and-stitch baseline: (die / 0.2 mm)^2 = 2500 tiles * ~1.15s settle+expose = ~48 min
    n_tiles_static = int(np.ceil(config.die_size_mm / (wafer_field_um * 1e-3))) ** 2
    static_min = (n_tiles_static * 1.15) / 60.0

    # Hardware DMD frame-rate, FPGA trigger sync latency, and laser pulse dwell budget
    # f_req (kHz) = v_scan (mm/s) / native_pixel_mm = (v_scan * 1e6 nm/s) / native_px_nm / 1e3
    f_req_khz = (float(config.scan_speed_mm_s) * 1e3) / max(1e-6, float(native_px_nm))
    f_max_khz = float(config.dmd_max_rate_khz)
    # delta_x_FPGA (nm) = v_scan (mm/s = nm/us) * t_FPGA (us)
    fpga_err_nm = float(config.scan_speed_mm_s) * float(config.fpga_sync_latency_us)
    pulses_dwell = float(config.laser_rep_rate_khz) / max(1e-6, f_req_khz)
    timing_ok = (f_req_khz <= f_max_khz + 1e-6) and (fpga_err_nm < 5.0)

    return ThroughputMetrics(
        virtual_grid_nm=float(virtual_grid_nm),
        tilt_angle_deg=tilt_deg,
        native_pixel_nm=float(native_px_nm),
        oblique_write_time_min=float(oblique_min),
        static_write_time_min=float(static_min),
        speedup_factor=float(static_min / max(1e-6, oblique_min)),
        n_swaths=n_swaths,
        required_dmd_rate_khz=float(f_req_khz),
        dmd_max_rate_khz=float(f_max_khz),
        fpga_sync_error_nm=float(fpga_err_nm),
        pulses_per_pixel_dwell=float(pulses_dwell),
        timing_ok=timing_ok,
    )


def compute_topological_counts(mask_bin: np.ndarray) -> tuple[int, int]:
    """Count foreground connected components and interior holes (background components not touching image border)."""
    _, n_fg = label(mask_bin)
    bg_lbl, n_bg = label(~mask_bin)
    border_labels = set(
        np.unique(np.concatenate([bg_lbl[0, :], bg_lbl[-1, :], bg_lbl[:, 0], bg_lbl[:, -1]]))
    )
    n_holes = sum(1 for lbl in range(1, n_bg + 1) if lbl not in border_labels)
    return int(n_fg), int(n_holes)


def _contour_fidelity_metrics(
    target_mask: np.ndarray,
    dose_map: np.ndarray,
    threshold: float,
    pixel_size_nm: float,
) -> tuple[float, float]:
    """Compute IoU and approximate RMS Edge Placement Error (nm) between printed contour and target mask."""
    t_bin = target_mask >= 0.5
    p_bin = dose_map >= threshold
    inter = float(np.sum(t_bin & p_bin))
    union = float(np.sum(t_bin | p_bin))
    iou = inter / max(1.0, union)

    # Approximate EPE from XOR area divided by target perimeter (exact geometric mean edge shift)
    xor_area_nm2 = float(np.sum(t_bin ^ p_bin)) * (pixel_size_nm**2)
    gy, gx = np.gradient(target_mask)
    perim_px = float(np.sum(np.hypot(gx, gy) > 0.25))
    perim_nm = max(pixel_size_nm, perim_px * pixel_size_nm)
    epe_nm = xor_area_nm2 / perim_nm
    return float(iou), float(epe_nm)


def run_exp04(
    config: Exp04ObliqueScanConfig,
    custom_gds_bytes: bytes | None = None,
    grid_size: int = 256,
    use_target_b2_pupil: bool = True,
) -> Exp04FullResult:
    """Run complete Experiment 4: GDSII rasterization, static vs OS3L scan, Vector Abbe imaging, and KPIs."""
    target_mask, gds_bytes = load_layout_mask(
        layout_name=config.layout_name,
        grid_size=grid_size,
        pixel_size_nm=config.pixel_size_nm,
        custom_gds_bytes=custom_gds_bytes,
    )
    native_px_nm = (config.dmd_pitch_um * 1000.0) / config.demagnification
    static_dmd = simulate_static_stitch_mask(
        target_mask=target_mask,
        pixel_size_nm=config.pixel_size_nm,
        native_pixel_nm=native_px_nm,
    )
    oblique_dmd = simulate_oblique_scan_mask(
        target_mask=target_mask,
        pixel_size_nm=config.pixel_size_nm,
        native_pixel_nm=native_px_nm,
        oblique_k=config.oblique_k,
        encoder_jitter_nm=config.encoder_jitter_nm,
        dead_mirror_rate_pct=config.dead_mirror_rate_pct,
        laser_pulse_noise_pct=config.laser_pulse_noise_pct,
    )

    engine = VectorAbbeEngine(
        wavelength_nm=config.wavelength_nm,
        na_image=config.na_image,
        pixel_size_nm=config.pixel_size_nm,
        grid_size=grid_size,
    )
    if use_target_b2_pupil:
        z_exp1, _, loaded_exp1 = load_exp01_zernike_pupil(field_idx=4)
        z_waves = z_exp1 if loaded_exp1 else target_spec_b2_zernike_waves(config.wavelength_nm, target_rms_nm=10.5)
    else:
        z_waves = None
    static_dose = engine.compute_aerial_image(
        mask=static_dmd,
        source_mode=config.source_mode,
        sigma_in=config.sigma_in,
        sigma_out=config.sigma_out,
        opening_angle_deg=config.opening_angle_deg,
        polarization=config.polarization,
        zernike_coeffs_waves=z_waves,
        source_grid_n=11,
    )
    oblique_dose = engine.compute_aerial_image(
        mask=oblique_dmd,
        source_mode=config.source_mode,
        sigma_in=config.sigma_in,
        sigma_out=config.sigma_out,
        opening_angle_deg=config.opening_angle_deg,
        polarization=config.polarization,
        zernike_coeffs_waves=z_waves,
        source_grid_n=11,
    )

    ripple_pct = compute_blank_field_ripple(
        oblique_k=config.oblique_k,
        pixel_size_nm=config.pixel_size_nm,
        native_pixel_nm=native_px_nm,
    )
    tp = compute_throughput(config)
    ob_iou, ob_epe = _contour_fidelity_metrics(target_mask, oblique_dose, config.resist_threshold, config.pixel_size_nm)
    st_iou, st_epe = _contour_fidelity_metrics(target_mask, static_dose, config.resist_threshold, config.pixel_size_nm)

    t_fg, t_holes = compute_topological_counts(target_mask >= 0.5)
    ob_fg, ob_holes = compute_topological_counts(oblique_dose >= config.resist_threshold)
    topo_ok = (ob_fg == t_fg) and (ob_holes == t_holes)

    x_nm = (np.arange(grid_size, dtype=float) - grid_size / 2.0) * config.pixel_size_nm
    gate_statuses: dict[str, GateStatus] = {
        "virtual_grid": evaluate_gate_max(tp.virtual_grid_nm, 54.0),
        "blank_ripple": evaluate_gate_max(ripple_pct, 0.5),
        "write_time": evaluate_gate_max(tp.oblique_write_time_min, 5.0),
        "oblique_epe": evaluate_gate_max(ob_epe, 20.0),
        "topology": "PASS" if topo_ok else "FAIL",
        "dmd_timing": "PASS" if tp.timing_ok else "FAIL",
    }

    return Exp04FullResult(
        target_mask=target_mask,
        static_dmd_mask=static_dmd,
        oblique_dmd_mask=oblique_dmd,
        static_dose_map=static_dose,
        oblique_dose_map=oblique_dose,
        x_nm=x_nm,
        gds_bytes=gds_bytes,
        blank_field_ripple_pct=ripple_pct,
        oblique_epe_rms_nm=ob_epe,
        static_epe_rms_nm=st_epe,
        oblique_iou=ob_iou,
        static_iou=st_iou,
        throughput=tp,
        gate_statuses=gate_statuses,
        all_gates_pass=all(v == "PASS" for v in gate_statuses.values()),
        target_fg_count=t_fg,
        target_hole_count=t_holes,
        oblique_fg_count=ob_fg,
        oblique_hole_count=ob_holes,
        topology_intact=topo_ok,
    )


def save_exp04_artifacts(
    result: Exp04FullResult,
    config: Exp04ObliqueScanConfig,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Export artifacts/exp04_oblique_dose_map.npy and artifacts/exp04_scanner_specs.json."""
    out_dir = output_dir or (get_project_root() / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    npy_path = out_dir / "exp04_oblique_dose_map.npy"
    json_path = out_dir / "exp04_scanner_specs.json"
    np.save(npy_path, result.oblique_dose_map)
    payload = {
        "layout_name": config.layout_name,
        "oblique_k": config.oblique_k,
        "tilt_angle_deg": result.throughput.tilt_angle_deg,
        "native_pixel_nm": result.throughput.native_pixel_nm,
        "dmd_preset": config.dmd_preset,
        "scan_speed_mm_s": config.scan_speed_mm_s,
        "required_dmd_rate_khz": result.throughput.required_dmd_rate_khz,
        "dmd_max_rate_khz": result.throughput.dmd_max_rate_khz,
        "fpga_sync_error_nm": result.throughput.fpga_sync_error_nm,
        "pulses_per_pixel_dwell": result.throughput.pulses_per_pixel_dwell,
        "virtual_grid_nm": result.throughput.virtual_grid_nm,
        "encoder_jitter_nm": config.encoder_jitter_nm,
        "dead_mirror_rate_pct": config.dead_mirror_rate_pct,
        "laser_pulse_noise_pct": config.laser_pulse_noise_pct,
        "scan_speed_mm_s": config.scan_speed_mm_s,
        "oblique_write_time_min": result.throughput.oblique_write_time_min,
        "static_write_time_min": result.throughput.static_write_time_min,
        "speedup_factor": result.throughput.speedup_factor,
        "blank_field_ripple_pct": result.blank_field_ripple_pct,
        "oblique_epe_rms_nm": result.oblique_epe_rms_nm,
        "static_epe_rms_nm": result.static_epe_rms_nm,
        "oblique_iou": result.oblique_iou,
        "static_iou": result.static_iou,
        "gate_statuses": result.gate_statuses,
        "all_gates_pass": result.all_gates_pass,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return npy_path, json_path
