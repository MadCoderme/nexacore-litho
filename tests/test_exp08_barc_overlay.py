"""Verification tests for Experiment 8 (BARC Standing-Wave TMM & Multi-Layer Overlay) and 3D Master Spec."""

from __future__ import annotations

import json

from b2_sim.common.config import get_project_root
from b2_sim.exp08_barc_overlay import load_exp08_config, run_barc_tmm_8a, run_overlay_budget_8b


def test_exp08a_barc_tmm_suppresses_reflectivity_and_standing_waves() -> None:
    """Verify 266 nm oblique TE/TM TMM shows bare Si R_sub > 40% and optimized BARC drops R_sub < 1.0% & swing < 5%."""
    cfg = load_exp08_config()
    res = run_barc_tmm_8a(cfg)
    assert res.r_sub_no_barc_pct > 40.0
    assert res.r_sub_current_pct < 1.0
    assert res.swing_ratio_no_barc_pct > 40.0
    assert res.swing_ratio_with_barc_pct < 5.0
    assert res.r_sub_worst_within_tol_pct < 1.5
    assert res.all_gates_pass is True


def test_exp08b_overlay_budget_passes_130nm_cmos_and_abbe_sensitivity() -> None:
    """Verify baseline 10k-trial MC overlay passes <30 nm 3s (130 nm CMOS), and large Abbe offset fails."""
    cfg = load_exp08_config()
    res = run_overlay_budget_8b(cfg)
    assert max(res.mc_3s_x_nm, res.mc_3s_y_nm) < 30.0
    assert abs(sum(res.variance_pct) - 100.0) < 1e-6
    assert res.all_gates_pass is True

    # Increasing Abbe offset to 50 mm with 1.0 urad yaw -> 50 nm 1s -> must fail 130 nm gate
    cfg_bad = load_exp08_config()
    cfg_bad.abbe_height_mm = 50.0
    cfg_bad.stage_yaw_pitch_urad = 1.0
    res_bad = run_overlay_budget_8b(cfg_bad)
    assert max(res_bad.mc_3s_x_nm, res_bad.mc_3s_y_nm) > 100.0
    assert res_bad.gate_statuses["overlay_130nm"] == "FAIL"


def test_unified_3d_machine_master_spec_exported_and_complete() -> None:
    """Verify artifacts/b2_machine_master_spec.json contains full 3D poses for L1-L4, M1-M2, Option-C, and DMD."""
    p = get_project_root() / "artifacts" / "b2_machine_master_spec.json"
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["overall_validation_pass"] is True
    col = data["optical_column_3d"]
    assert len(col["lenses"]) == 4
    assert len(col["mirrors"]) == 2
    assert col["max_rms_wfe_nm"] < 13.3
    assert col["min_strehl"] > 0.90
    assert col["dmd_plane"]["required_dmd_rate_khz"] <= col["dmd_plane"]["max_binary_frame_rate_khz"]
    assert data["option_c_metrology_bridge"]["bridge_material"] == "Invar-36"
    assert data["process_and_mini_environment"]["overlay_3s_nm"] < 30.0
