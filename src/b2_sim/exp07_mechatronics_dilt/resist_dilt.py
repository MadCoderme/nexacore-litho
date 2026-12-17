"""Part 7B: Differentiable KrF CAR Reaction-Diffusion Resist & PyTorch Digital ILT (DILT) Optimizer."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation

from b2_sim.common.config import get_project_root
from b2_sim.common.gds_library import load_layout_mask
from b2_sim.common.plotting import GateStatus, evaluate_gate_max
from b2_sim.exp03_vector_aerial.engine import (
    SourceMode,
    VectorAbbeEngine,
    build_source_pupil,
    load_exp01_zernike_pupil,
    target_spec_b2_zernike_waves,
)
from b2_sim.exp04_oblique_scanner.scanner import compute_topological_counts
from b2_sim.exp07_mechatronics_dilt.mechatronics import Exp07Config


@dataclass
class DiltResult:
    target_mask: np.ndarray
    raw_resist: np.ndarray
    dilt_mask: np.ndarray
    dilt_resist_nom: np.ndarray
    dilt_pvb_map: np.ndarray
    loss_history: list[float]
    raw_epe_nm: float
    post_dilt_epe_nm: float
    pvb_nm: float
    ped_minutes_curve: np.ndarray
    cd_drift_amc_filtered_nm: np.ndarray
    cd_drift_unfiltered_nm: np.ndarray
    amc_cd_drift_15min_nm: float
    gate_statuses: dict[str, GateStatus]
    all_gates_pass: bool
    source_mode_used: str = "Quasar"
    target_fg_count: int = 1
    target_hole_count: int = 0
    dilt_fg_count: int = 1
    dilt_hole_count: int = 0
    topology_status_label: str = "INTACT"


def krf_car_resist_torch(
    aerial_t: torch.Tensor,
    pixel_size_nm: float = 8.0,
    c_dill: float = 2.2,
    sigma_diff_nm: float = 18.0,
    dev_threshold: float = 0.48,
    dev_steepness: float = 22.0,
    amc_nh3_ppb: float = 1.0,
    ped_minutes: float = 15.0,
) -> torch.Tensor:
    """Differentiable KrF Chemically Amplified Resist (CAR): Dill photoacid -> PEB diffusion -> AMC quench -> sigmoid dev."""
    # 1. Photoacid generation [H+] = 1 - exp(-C_Dill * D)
    h_acid = 1.0 - torch.exp(-float(c_dill) * torch.clamp(aerial_t, min=0.0))

    # 2. PEB Fickian acid diffusion via differentiable 2D FFT Gaussian kernel
    n = h_acid.shape[0]
    freqs = np.fft.fftfreq(n, d=pixel_size_nm)
    fx, fy = np.meshgrid(freqs, freqs)
    gauss_k = np.exp(-2.0 * (np.pi * float(sigma_diff_nm)) ** 2 * (fx**2 + fy**2))
    k_t = torch.tensor(gauss_k, dtype=torch.float32, device=h_acid.device)
    h_peb = torch.fft.ifft2(torch.fft.fft2(h_acid.to(torch.complex64)) * k_t).real

    # 3. Surface-amine AMC neutralization (proportional to NH3 ppb * PED delay time)
    # 1.0 ppb * 15 min -> ~0.008 threshold shift (< 2.5 nm CD drift); 20 ppb * 15 min -> ~0.16 shift (> 35 nm T-topping!)
    q_amc = 0.00055 * float(amc_nh3_ppb) * float(ped_minutes)
    h_eff = h_peb - q_amc

    # 4. Smooth differentiable sigmoid development
    return torch.sigmoid(float(dev_steepness) * (h_eff - float(dev_threshold)))


def _mean_epe_nm(target: np.ndarray, printed: np.ndarray, pixel_size_nm: float) -> float:
    t_b = target >= 0.5
    p_b = printed >= 0.5
    xor_area = float(np.sum(t_b ^ p_b)) * (pixel_size_nm**2)
    gy, gx = np.gradient(target)
    perim_nm = max(pixel_size_nm, float(np.sum(np.hypot(gx, gy) > 0.25)) * pixel_size_nm)
    return xor_area / perim_nm


def _resolve_dilt_source_mode(layout_name: str, requested: str) -> SourceMode:
    if requested != "Auto":
        return requested  # type: ignore[return-value]
    if "45°" in layout_name or "SOI" in layout_name:
        return "Annular"
    return "Quasar"


def run_dilt_7b(
    config: Exp07Config,
    grid_size: int = 128,
    pixel_size_nm: float = 8.0,
    use_exp01_pupil: bool = True,
) -> DiltResult:
    """Run PyTorch Adam Digital ILT (DILT) across nominal + +/-defocus through VectorAbbeEngine + KrF CAR."""
    target_np, _ = load_layout_mask(
        config.layout_name,
        grid_size=grid_size,
        pixel_size_nm=pixel_size_nm,
        violate_45deg_drc=bool(config.violate_45deg_drc),
    )
    engine = VectorAbbeEngine(wavelength_nm=266.0, na_image=0.65, pixel_size_nm=pixel_size_nm, grid_size=grid_size)
    src_mode = _resolve_dilt_source_mode(config.layout_name, config.dilt_source_mode)
    sx, sy, w_s, _ = build_source_pupil(src_mode, sigma_in=0.55, sigma_out=0.88, opening_angle_deg=35.0, n_grid=9)

    z_waves = target_spec_b2_zernike_waves(266.0, target_rms_nm=10.5)
    if use_exp01_pupil:
        z_load, rms_load, ok = load_exp01_zernike_pupil(field_idx=4)
        if ok and rms_load < 40.0:
            z_waves = z_load

    target_t = torch.tensor(target_np, dtype=torch.float32, device=engine.device)
    # Dark-space gap protection mask: background pixels within ~40 nm of wire edges
    dil_iters = max(2, int(round(40.0 / pixel_size_nm)))
    t_bin = target_np >= 0.5
    gap_np = (binary_dilation(t_bin, iterations=dil_iters) & (~t_bin)).astype(np.float32)
    gap_t = torch.tensor(gap_np, dtype=torch.float32, device=engine.device)

    def _forward_resist(mask_t: torch.Tensor, dz_nm: float) -> torch.Tensor:
        aerial = engine.compute_aerial_image_torch(
            mask_t=mask_t,
            sx_pts=sx,
            sy_pts=sy,
            weights=w_s,
            defocus_nm=dz_nm,
            polarization="Unpolarized",
            imaging_model="Vector",
            zernike_coeffs_waves=z_waves,
        )
        return krf_car_resist_torch(
            aerial,
            pixel_size_nm=pixel_size_nm,
            c_dill=config.c_dill,
            sigma_diff_nm=config.resist_diff_nm,
            dev_threshold=config.dev_threshold,
            dev_steepness=config.dev_steepness,
            amc_nh3_ppb=config.amc_nh3_ppb,
            ped_minutes=config.ped_minutes,
        )

    with torch.no_grad():
        raw_res_np = _forward_resist(target_t, 0.0).cpu().numpy()
    raw_epe = _mean_epe_nm(target_np, raw_res_np, pixel_size_nm)

    # Optimize continuous logits -> sigmoid(phi) in [0, 1] via PyTorch Adam
    init_logits = torch.where(target_t >= 0.5, torch.tensor(1.5), torch.tensor(-1.5)).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([init_logits], lr=float(config.dilt_lr))
    loss_hist: list[float] = []

    for _ in range(int(config.dilt_iterations)):
        opt.zero_grad()
        m_cur = torch.sigmoid(init_logits)
        r_nom = _forward_resist(m_cur, 0.0)
        r_pos = _forward_resist(m_cur, float(config.defocus_pvb_nm))
        r_neg = _forward_resist(m_cur, -float(config.defocus_pvb_nm))
        loss_nom = torch.mean((r_nom - target_t) ** 2)
        loss_pvb = torch.mean((r_pos - r_neg) ** 2)
        loss_gap = torch.mean(gap_t * (r_nom ** 2))
        loss_bin = torch.mean(m_cur * (1.0 - m_cur))
        loss = loss_nom + float(config.pvb_weight) * loss_pvb + float(config.gap_weight) * loss_gap + 0.005 * loss_bin
        loss.backward()
        opt.step()
        loss_hist.append(float(loss.item()))

    with torch.no_grad():
        dilt_mask_np = torch.sigmoid(init_logits).cpu().numpy()
        r_nom_np = _forward_resist(torch.sigmoid(init_logits), 0.0).cpu().numpy()
        r_pos_np = _forward_resist(torch.sigmoid(init_logits), float(config.defocus_pvb_nm)).cpu().numpy()
        r_neg_np = _forward_resist(torch.sigmoid(init_logits), -float(config.defocus_pvb_nm)).cpu().numpy()

    pvb_map = np.abs((r_pos_np >= 0.5).astype(float) - (r_neg_np >= 0.5).astype(float))
    post_epe = _mean_epe_nm(target_np, r_nom_np, pixel_size_nm)
    # PVB width = area of defocus XOR band divided by target contour perimeter
    gy_t, gx_t = np.gradient(target_np)
    perim_nm = max(pixel_size_nm, float(np.sum(np.hypot(gx_t, gy_t) > 0.25)) * pixel_size_nm)
    pvb_nm = float(np.sum(pvb_map) * (pixel_size_nm**2)) / perim_nm

    # Mandatory Topological Integrity / Short-Open Circuit Check
    t_fg, t_holes = compute_topological_counts(target_np >= 0.5)
    d_fg, d_holes = compute_topological_counts(r_nom_np >= 0.5)
    if d_fg < t_fg:
        topo_label = "SHORT CIRCUIT"
        topo_ok = False
    elif d_fg > t_fg:
        topo_label = "OPEN CIRCUIT"
        topo_ok = False
    elif d_holes != t_holes:
        topo_label = "BRIDGED HOLES"
        topo_ok = False
    else:
        topo_label = "INTACT"
        topo_ok = True

    # CD drift vs Post-Exposure Delay (PED): AMC-filtered (config.amc_nh3_ppb) vs unfiltered 20 ppb air
    ped_curve = np.linspace(0.0, 60.0, 13)
    # Sensitivity ~ 0.16 nm / (ppb * min) for standard KrF CAR surface quenching
    drift_amc = 0.16 * float(config.amc_nh3_ppb) * ped_curve
    drift_unfilt = 0.16 * 20.0 * ped_curve
    drift_15min = float(0.16 * float(config.amc_nh3_ppb) * 15.0)

    gates: dict[str, GateStatus] = {
        "dilt_epe": evaluate_gate_max(post_epe, 10.0),
        "dilt_pvb": evaluate_gate_max(pvb_nm, 20.0),
        "amc_cd_drift": evaluate_gate_max(drift_15min, 5.0),
        "topology": "PASS" if topo_ok else "FAIL",
    }

    return DiltResult(
        target_mask=target_np,
        raw_resist=raw_res_np,
        dilt_mask=dilt_mask_np,
        dilt_resist_nom=r_nom_np,
        dilt_pvb_map=pvb_map,
        loss_history=loss_hist,
        raw_epe_nm=raw_epe,
        post_dilt_epe_nm=post_epe,
        pvb_nm=pvb_nm,
        ped_minutes_curve=ped_curve,
        cd_drift_amc_filtered_nm=drift_amc,
        cd_drift_unfiltered_nm=drift_unfilt,
        amc_cd_drift_15min_nm=drift_15min,
        gate_statuses=gates,
        all_gates_pass=all(v == "PASS" for v in gates.values()),
        source_mode_used=str(src_mode),
        target_fg_count=t_fg,
        target_hole_count=t_holes,
        dilt_fg_count=d_fg,
        dilt_hole_count=d_holes,
        topology_status_label=topo_label,
    )


def save_exp07_dilt_artifact(result: DiltResult, config: Exp07Config, output_dir: Path | None = None) -> Path:
    out_dir = output_dir or (get_project_root() / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "exp07_dilt_results.json"
    payload = {
        "layout_name": config.layout_name,
        "dilt_iterations": config.dilt_iterations,
        "raw_epe_nm": result.raw_epe_nm,
        "post_dilt_epe_nm": result.post_dilt_epe_nm,
        "pvb_nm": result.pvb_nm,
        "amc_nh3_ppb": config.amc_nh3_ppb,
        "amc_cd_drift_15min_nm": result.amc_cd_drift_15min_nm,
        "gate_statuses": result.gate_statuses,
        "all_gates_pass": result.all_gates_pass,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
