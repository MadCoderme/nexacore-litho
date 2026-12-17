"""Physics verification tests for Experiments 5, 6, and 7 (TIS, SVD MC Yield, 3-Axis Focus, PyTorch DILT Autograd)."""

from __future__ import annotations

import numpy as np
import torch

from b2_sim.exp03_vector_aerial.engine import VectorAbbeEngine, build_source_pupil
from b2_sim.exp05_msf_flare import (
    compute_analytical_tis,
    compute_numerical_tis_from_height_map,
    generate_mirror_roughness_map,
    load_exp05_config,
    run_exp05,
    save_exp05_artifact,
)
from b2_sim.exp06_alignment_svd import load_exp06_config, run_exp06, save_exp06_artifact
from b2_sim.exp07_mechatronics_dilt import (
    krf_car_resist_torch,
    load_exp07_config,
    run_dilt_7b,
    run_mechatronics_7a,
    save_exp07_dilt_artifact,
    save_exp07_mechatronics_artifact,
)


def test_exp05_tis_analytical_matches_numerical_and_gates_pass() -> None:
    """Verify TIS = (4*pi*sigma/lambda)^2 matches numerical pupil-scatter integration within 10%."""
    h_map, _, _ = generate_mirror_roughness_map(sigma_rms_nm=0.60, psd_slope=2.2, grid_n=192)
    sigma_actual = float(np.std(h_map))
    tis_ana = compute_analytical_tis(sigma_actual, wavelength_nm=266.0)
    tis_num = compute_numerical_tis_from_height_map(h_map, wavelength_nm=266.0)
    rel_err = abs(tis_num - tis_ana) / max(1e-12, tis_ana)
    assert rel_err < 0.10, f"Numerical TIS {tis_num:.6f} deviates from analytical {tis_ana:.6f} by {rel_err*100:.1f}%"

    cfg = load_exp05_config()
    res = run_exp05(cfg)
    assert res.kirk_flare_pct < 2.5
    assert res.nils_degradation_pct < 8.0
    assert res.spdt_comparison_flare_pct > 2.5  # SPDT must fail!
    save_exp05_artifact(res, cfg)


def test_exp06_monte_carlo_svd_alignment_yield_above_90_pct() -> None:
    """Verify Monte Carlo Tikhonov SVD alignment achieves >90% yield (<14.8 nm) within piezo stroke limits."""
    cfg = load_exp06_config()
    res = run_exp06(cfg)
    assert res.yield_post_align_pct > 90.0, f"Yield {res.yield_post_align_pct:.1f}% <= 90%"
    assert res.condition_number < 100.0, f"SVD kappa(J)={res.condition_number:.1f} >= 100"
    assert res.max_trans_stroke_p95_um < 200.0
    assert res.max_tilt_stroke_p95_deg < 0.10
    save_exp06_artifact(res, cfg)


def test_exp07_mechatronics_and_dilt_autograd_gradient_flow() -> None:
    """Verify 3-axis piezo focus < 40 nm RMS and clean PyTorch autograd through KrF CAR + VectorAbbeEngine."""
    cfg = load_exp07_config()
    r7a = run_mechatronics_7a(cfg)
    assert r7a.rms_3axis_nm < 40.0, f"3-axis focus RMS {r7a.rms_3axis_nm:.1f} nm >= 40 nm"
    assert r7a.rms_3axis_nm < r7a.rms_z_only_nm
    save_exp07_mechatronics_artifact(r7a, cfg)

    # Exact PyTorch autograd check from resist loss back to mask pixels
    engine = VectorAbbeEngine(wavelength_nm=266.0, na_image=0.65, pixel_size_nm=8.0, grid_size=64)
    sx, sy, w_s, _ = build_source_pupil("Quasar", sigma_in=0.50, sigma_out=0.85, n_grid=7)
    mask_t = torch.full((64, 64), 0.5, dtype=torch.float32, requires_grad=True)
    aerial_t = engine.compute_aerial_image_torch(mask_t, sx, sy, w_s)
    resist_t = krf_car_resist_torch(aerial_t, pixel_size_nm=8.0)
    target_t = torch.zeros_like(resist_t)
    target_t[20:44, 20:44] = 1.0
    loss = torch.mean((resist_t - target_t) ** 2)
    loss.backward()
    assert mask_t.grad is not None
    assert torch.all(torch.isfinite(mask_t.grad))
    assert float(mask_t.grad.abs().sum()) > 1e-6

    # Fast DILT end-to-end check
    cfg.dilt_iterations = 25
    r7b = run_dilt_7b(cfg, grid_size=96, pixel_size_nm=8.0)
    assert r7b.post_dilt_epe_nm < r7b.raw_epe_nm
    assert r7b.amc_cd_drift_15min_nm < 5.0


def test_exp07b_45deg_routed_bus_topology_and_short_circuit_detection() -> None:
    """Verify DRC-clean 45-deg Routed Bus passes 3 fg -> 3 fg zero-short (<10 nm EPE) and DRC violation flags SHORT CIRCUIT."""
    cfg_ok = load_exp07_config()
    cfg_ok.layout_name = "45° Routed Bus / Nested L-Bars"
    cfg_ok.violate_45deg_drc = False
    cfg_ok.dilt_iterations = 50
    r_ok = run_dilt_7b(cfg_ok)
    assert r_ok.target_fg_count == 3
    assert r_ok.dilt_fg_count == 3
    assert r_ok.topology_status_label == "INTACT"
    assert r_ok.gate_statuses["topology"] == "PASS"
    assert r_ok.post_dilt_epe_nm < 10.0

    # Deliberate 45-deg DRC violation must trigger SHORT CIRCUIT (FAIL)
    cfg_bad = load_exp07_config()
    cfg_bad.layout_name = "45° Routed Bus / Nested L-Bars"
    cfg_bad.violate_45deg_drc = True
    cfg_bad.dilt_iterations = 30
    r_bad = run_dilt_7b(cfg_bad)
    assert r_bad.dilt_fg_count < r_bad.target_fg_count
    assert r_bad.topology_status_label == "SHORT CIRCUIT"
    assert r_bad.gate_statuses["topology"] == "FAIL"


def test_exp04_dlp9500uv_hardware_timing_flags_overclock() -> None:
    """Verify Exp 4 flags 8.0 mm/s (37.0 kHz > 23.1 kHz DLP9500UV limit) as FAIL and 4.5 mm/s (20.8 kHz) as PASS."""
    from b2_sim.common.config import load_exp04_config
    from b2_sim.exp04_oblique_scanner.scanner import compute_throughput

    cfg_safe = load_exp04_config()
    tp_safe = compute_throughput(cfg_safe)
    assert tp_safe.required_dmd_rate_khz <= 23.1
    assert tp_safe.fpga_sync_error_nm < 5.0
    assert tp_safe.timing_ok is True

    cfg_fast = load_exp04_config()
    cfg_fast.scan_speed_mm_s = 8.0
    tp_fast = compute_throughput(cfg_fast)
    assert tp_fast.required_dmd_rate_khz > 35.0
    assert tp_fast.timing_ok is False
