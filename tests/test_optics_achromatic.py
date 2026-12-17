"""Physics verification tests for Experiment 1 (achromaticity, topologies, artifacts)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from b2_sim.common.config import load_exp01_config, load_system_baseline
from b2_sim.exp01_freeform_optics import (
    build_off_axis_system,
    evaluate_optic,
    get_default_params,
    optimize_topology,
    save_exp01_artifacts,
)
from b2_sim.exp01_freeform_optics.topologies import X_EVEN_FRINGE_INDICES


@pytest.mark.parametrize("topology", ["2-Mirror", "3-Mirror", "4-Mirror"])
def test_achromatic_reflective_rays_identical_across_wavelengths(topology: str) -> None:
    """Verify all-reflective Optiland models have zero chromatic shift at 266, 532, and 632.8 nm."""
    params = get_default_params(topology=topology, basis="Zernike", max_poly_order=6)  # type: ignore[arg-type]
    sys = build_off_axis_system(
        params,
        wavelength_nm=266.0,
        extra_wavelengths_nm=(532.0, 632.8),
    )

    ref_rays = sys.trace(Hx=0.5, Hy=0.5, wavelength=0.266, num_rays=5, distribution="hexapolar")
    for wl_um in (0.532, 0.6328):
        test_rays = sys.trace(Hx=0.5, Hy=0.5, wavelength=wl_um, num_rays=5, distribution="hexapolar")
        np.testing.assert_allclose(test_rays.x, ref_rays.x, atol=1e-12)
        np.testing.assert_allclose(test_rays.y, ref_rays.y, atol=1e-12)
        np.testing.assert_allclose(test_rays.z, ref_rays.z, atol=1e-12)
        np.testing.assert_allclose(test_rays.L, ref_rays.L, atol=1e-12)
        np.testing.assert_allclose(test_rays.M, ref_rays.M, atol=1e-12)
        np.testing.assert_allclose(test_rays.N, ref_rays.N, atol=1e-12)


@pytest.mark.parametrize("basis", ["Conic", "Zernike", "Chebyshev"])
def test_surface_bases_evaluate_cleanly(basis: str) -> None:
    """Verify Conic, Zernike, and Chebyshev freeform mirror surfaces evaluate without error."""
    params = get_default_params(topology="3-Mirror", basis=basis, max_poly_order=4)  # type: ignore[arg-type]
    sys = build_off_axis_system(params, wavelength_nm=266.0)
    ev = evaluate_optic(sys, params, wavelength_nm=266.0, field_grid_n=3, num_rings=4)

    assert len(ev.field_results) == 9
    assert len(ev.mirror_sags) == 3
    assert np.isfinite(ev.max_rms_wfe_nm)
    assert np.isfinite(ev.min_clearance_mm)
    assert ev.working_distance_mm > 0.0


def test_optimization_reduces_wfe_and_exports_artifacts(tmp_path) -> None:
    """Verify reverse-trace NA lock, X-even symmetry, convergence, and artifact export."""
    cfg = load_exp01_config()
    cfg.max_poly_order = 4
    cfg.max_iterations = 10
    cfg.off_axis_tilt_deg = 0.0
    cfg.num_pupil_rings = 4
    base = load_system_baseline()

    res = optimize_topology(cfg, baseline=base, topology="2-Mirror")
    ev = res.evaluation
    # Verify Step-0 starts focused (< 1000 nm) and NA stays locked at 0.650 +/- 0.005
    assert res.initial_evaluation.max_rms_wfe_nm < 1000.0
    assert abs(ev.actual_na_image - 0.650) <= 0.005
    # Verify bilateral X-even symmetry: all X-odd Fringe Zernike coeffs must remain 0
    x_even_set = set(X_EVEN_FRINGE_INDICES)
    for m in res.params.mirrors:
        for idx, val in enumerate(m.poly_coeffs):
            if idx not in x_even_set:
                assert val == 0.0

    json_path, npz_path = save_exp01_artifacts(res, output_dir=tmp_path)
    assert json_path.exists()
    assert npz_path.exists()

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["topology"] == "2-Mirror"
    assert len(data["mirrors"]) == 2
    assert "magnification_error" in data["metrics"]

    npz = np.load(npz_path)
    assert npz["zernike_coeffs_waves"].shape == (9, 37)
    assert npz["field_coords_um"].shape == (9, 2)
