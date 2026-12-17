"""Verification tests for Architecture B2-Catadioptric (Corning 7980 + Mirror Relay) & Option C Metrology."""

from __future__ import annotations

import json
from pathlib import Path

from b2_sim.common.config import get_project_root, load_exp01_config, load_system_baseline
from b2_sim.exp01_freeform_optics.catadioptric_audit import run_catadioptric_audit
from b2_sim.exp01_freeform_optics.evaluator import evaluate_optic
from b2_sim.exp01_freeform_optics.topologies import build_off_axis_system, corning_7980_n, get_default_params


def test_corning_7980_sellmeier_refractive_indices() -> None:
    """Verify exact 3-term Sellmeier indices at 266.0 nm, 532.0 nm, and 632.8 nm."""
    assert abs(corning_7980_n(0.2660) - 1.49968) <= 0.0002
    assert abs(corning_7980_n(0.5320) - 1.46071) <= 0.0002
    assert abs(corning_7980_n(0.6328) - 1.45702) <= 0.0002


def test_catadioptric_lens_manufacturability_and_chromatic_margin() -> None:
    """Verify lens thickness/diameter bounds, Option-C drift, and DPSS vs LED chromatic dispersion."""
    cfg = load_exp01_config()
    base = load_system_baseline()
    p = get_default_params("Catadioptric", basis="Zernike", max_poly_order=6)
    s = build_off_axis_system(p, wavelength_nm=base.wavelength_nm)
    ev = evaluate_optic(s, p, wavelength_nm=base.wavelength_nm, field_grid_n=3, num_rings=4, config=cfg)

    ca = ev.catadioptric_audit
    assert ca is not None
    assert ev.working_distance_mm >= 10.0
    assert ca.min_lens_center_thickness_mm >= 3.0
    assert ca.min_lens_edge_thickness_mm >= 2.5
    assert ca.max_lens_diameter_mm <= 65.0
    assert ca.ghost_flare_pct < 0.5
    assert ca.peak_lens_fluence_uj_cm2 < 100.0
    assert ca.thermal_drift_nm < 10.0  # Invar-36 35 mm * 0.1 K = 4.2 nm
    # DPSS (0.01 nm) chromatic shift must be tiny compared to unfiltered 12 nm LED
    assert ca.dpss_chromatic_shift_nm < 5.0
    assert ca.led_chromatic_shift_nm > 100.0 * ca.dpss_chromatic_shift_nm


def test_saved_catadioptric_artifact_has_633nm_reference_and_core_metrics() -> None:
    """Verify exported exp01_best_prescription.json achieves 15/15 ALL-GREEN (<13.3 nm WFE, Strehl>0.90)."""
    p_json: Path = get_project_root() / "artifacts" / "exp01_best_prescription.json"
    assert p_json.exists()
    data = json.loads(p_json.read_text(encoding="utf-8"))
    assert data["topology"] == "Catadioptric"
    assert len(data.get("lenses", [])) == 4
    assert data["lenses"][-1].get("enable_back_asphere") is True
    m = data["metrics"]
    assert m["max_rms_wfe_nm"] < 13.3
    assert m["min_strehl"] > 0.90
    assert abs(m["actual_na_image"] - 0.650) <= 0.005
    assert abs(m["actual_demagnification"] - 50.0) <= 0.5
    assert m["max_telecentricity_deg"] < 0.30
    assert m["max_distortion_nm"] < 15.0
    assert m["min_clearance_mm"] > 5.0
    assert m["working_distance_mm"] >= 10.0
    assert m["bounding_box_mm"] < 600.0
    ca = data.get("catadioptric_audit", {})
    assert ca["min_lens_edge_thickness_mm"] >= 2.5
    assert ca["max_lens_diameter_mm"] <= 65.0
    assert ca["total_throughput_pct"] > 70.0
    assert ca["ghost_flare_pct"] < 0.5
    assert ca["dpss_chromatic_shift_nm"] < 5.0
    assert ca["thermal_drift_nm"] < 10.0
    assert len(ca["hene_632_8nm_zernike_waves"]) == 37
