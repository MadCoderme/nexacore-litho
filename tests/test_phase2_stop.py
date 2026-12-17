"""Mandatory Phase 2 STOP Verification Tests (AGENTS_phase2.md Section 6).

Tests:
1. 3D FEM Elasticity & Eigenmode Benchmark (scikit-fem vs. Euler-Bernoulli < 5%)
2. 3D Thermal Expansion & Conduction Benchmark (Invar-36 bar < 1%)
3. CAD Ray-Clash Integrity & STEP/STL Export Test (Exp 9: clashes == 0)
4. Zero-Perturbation STOP Identity Test (Exp 12: < 0.05 nm vs. Phase 1 nominal)
5. Recommended vs. Stress-Test Divergence Test (Exp 12: B2 passes all 4 gates; stress tests degrade)
"""

from __future__ import annotations

from pathlib import Path

from b2_sim.exp09_cad_assembly import load_exp09_config, run_exp09_cad_assembly
from b2_sim.exp10_structural_fea import run_cantilever_beam_benchmark
from b2_sim.exp11_thermal_fea import run_thermal_bar_benchmark
from b2_sim.exp12_stop_coupled import (
    Exp12Config,
    get_preset_config,
    run_exp12,
)


def test_1_fem_cantilever_elasticity_and_eigenmode_benchmark() -> None:
    """Verify 3D scikit-fem cantilevered steel beam matches Euler-Bernoulli static deflection & f1 within 5%."""
    bench = run_cantilever_beam_benchmark()
    assert bench.passed, (
        f"Cantilever benchmark failed: static err={bench.tip_deflection_err_pct:.2f}%, "
        f"f1 err={bench.f1_err_pct:.2f}%"
    )
    assert bench.tip_deflection_err_pct < 5.0
    assert bench.f1_err_pct < 5.0


def test_2_fem_thermal_expansion_and_conduction_benchmark() -> None:
    """Verify 3D scikit-fem Invar-36 bar under dT=10 K matches analytical dL = alpha*L*dT within 1%."""
    bench = run_thermal_bar_benchmark()
    assert bench.passed, (
        f"Thermal bar benchmark failed: expansion err={bench.rel_error_pct:.4f}%, "
        f"conduction err={bench.conduction_rel_error_pct:.4f}%"
    )
    assert bench.rel_error_pct < 1.0
    assert bench.conduction_rel_error_pct < 1.0


def test_3_cad_ray_clash_integrity_and_exports() -> None:
    """Verify baseline B2 CAD assembly produces 0 UV ray-to-metal clashes and valid non-empty STEP/STL exports."""
    cfg = load_exp09_config()
    res = run_exp09_cad_assembly(cfg, export_files=True)
    assert res.total_clashes == 0, f"Expected 0 ray-to-metal clashes, got {res.total_clashes}"
    assert res.min_ray_margin_mm >= 2.0, f"Ray margin {res.min_ray_margin_mm:.2f} mm < 2.0 mm"
    assert res.abbe_offset_mm <= 10.0, f"Abbe offset {res.abbe_offset_mm:.2f} mm > 10.0 mm"
    assert res.option_c_clearance_mm >= 5.0, f"Option-C clearance {res.option_c_clearance_mm:.2f} mm < 5.0 mm"
    assert res.all_gates_pass is True
    assert res.step_path is not None and Path(res.step_path).exists() and Path(res.step_path).stat().st_size > 1000
    assert res.stl_path is not None and Path(res.stl_path).exists() and Path(res.stl_path).stat().st_size > 1000


def test_4_zero_perturbation_stop_identity() -> None:
    """Verify zero gravity, zero vibration, and dT=0 reproduces Phase 1 nominal WFE & Strehl within < 0.05 nm."""
    cfg_zero = Exp12Config(
        gravity_scale=0.0,
        vibration_scale=0.0,
        thermal_scale=0.0,
        soak_time_hr=0.0,
    )
    res = run_exp12(cfg_zero)
    wfe_diff_nm = abs(res.post_max_wfe_nm - res.nom_max_wfe_nm)
    strehl_diff = abs(res.post_min_strehl - res.nom_min_strehl)
    assert wfe_diff_nm < 0.05, f"Zero-perturbation WFE drift {wfe_diff_nm:.4f} nm >= 0.05 nm"
    assert strehl_diff < 1e-3, f"Zero-perturbation Strehl drift {strehl_diff:.6f} >= 1e-3"
    assert 12.8 < res.post_max_wfe_nm < 13.3
    assert res.post_min_strehl > 0.90


def test_5_recommended_vs_stress_test_divergence() -> None:
    """Verify B2 Recommended passes all 4 STOP gates while stress-test presets measurably degrade."""
    res_rec = run_exp12(
        get_preset_config("B2 Recommended (Invar-36 + Coldplates + Isolators + 3-Axis AF)")
    )
    assert res_rec.all_gates_pass is True, f"B2 Recommended failed gates: {res_rec.gate_statuses}"
    assert res_rec.post_max_wfe_nm < 14.8
    assert res_rec.post_min_strehl > 0.88
    assert res_rec.post_overlay_3s_nm < 30.0
    assert res_rec.post_sram_epe_nm < 10.0
    assert res_rec.post_sram_topology_label == "INTACT"
    assert res_rec.post_sram_fg_count == 1 and res_rec.post_sram_hole_count == 4

    # Stress Test A: Budget Aluminum + No Coldplates
    res_al = run_exp12(get_preset_config("Budget Aluminum + No Coldplates"))
    assert res_al.all_gates_pass is False
    assert res_al.post_max_wfe_nm > res_rec.post_max_wfe_nm + 5.0
    assert res_al.post_overlay_3s_nm > res_rec.post_overlay_3s_nm + 30.0
    assert res_al.post_sram_epe_nm > res_rec.post_sram_epe_nm

    # Stress Test B: Isolators Disabled (Noisy Floor)
    res_vib = run_exp12(get_preset_config("Isolators Disabled (Noisy Floor)"))
    assert res_vib.all_gates_pass is False
    assert res_vib.post_overlay_3s_nm > res_rec.post_overlay_3s_nm + 30.0
    assert res_vib.post_sram_epe_nm > res_rec.post_sram_epe_nm

    # Stress Test C: 1-Axis Z Autofocus Only
    res_1ax = run_exp12(get_preset_config("1-Axis Z Autofocus Only"))
    assert res_1ax.all_gates_pass is False
    assert res_1ax.post_max_wfe_nm > res_rec.post_max_wfe_nm + 3.0
    assert res_1ax.post_min_strehl < res_rec.post_min_strehl - 0.05
