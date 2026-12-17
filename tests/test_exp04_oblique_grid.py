"""Physics verification tests for Experiment 4: blank-field oblique ripple, GDS library, and OS3L fidelity."""

from __future__ import annotations

from b2_sim.common.config import load_exp04_config
from b2_sim.common.gds_library import AVAILABLE_LAYOUTS, load_layout_mask
from b2_sim.exp04_oblique_scanner import compute_blank_field_ripple, run_exp04


def test_blank_field_oblique_dose_ripple_below_half_percent() -> None:
    """Tilting by alpha = arctan(1/K) must yield uniform-field dose ripple < 0.5%."""
    for k in (4, 8, 16):
        ripple_pct = compute_blank_field_ripple(oblique_k=k, pixel_size_nm=4.0, native_pixel_nm=216.0)
        assert ripple_pct < 0.5, f"K={k} blank-field dose ripple {ripple_pct:.3f}% >= 0.5%"


def test_gds_library_generates_all_four_test_vehicles() -> None:
    """All 4 built-in 130-180 nm GDSII layouts must rasterize with non-empty features and valid .gds bytes."""
    for name in AVAILABLE_LAYOUTS:
        mask, gds_bytes = load_layout_mask(name, grid_size=128, pixel_size_nm=8.0)
        assert mask.shape == (128, 128)
        assert 0.05 < float(mask.mean()) < 0.90, f"Unexpected fill density for {name}: {mask.mean():.3f}"
        assert len(gds_bytes) > 100


def test_oblique_scan_beats_static_step_and_stitch() -> None:
    """OS3L continuous scan must achieve higher IoU, lower EPE, and < 5 min write time vs static stitch."""
    cfg = load_exp04_config()
    res = run_exp04(cfg, grid_size=256)
    assert res.oblique_iou > res.static_iou
    assert res.oblique_epe_rms_nm < res.static_epe_rms_nm
    assert res.throughput.oblique_write_time_min < 5.0
    assert res.throughput.virtual_grid_nm <= 54.0
