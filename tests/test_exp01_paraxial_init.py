"""Paraxial Step-0, BFS, Z5 non-circularity, and occlusion sanity checks for Experiment 1."""

from __future__ import annotations

import numpy as np
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import StandardGeometry

from b2_sim.exp01_freeform_optics import build_off_axis_system, evaluate_optic, get_default_params
from b2_sim.exp01_freeform_optics.evaluator import (
    _compute_mirror_sag_departure,
    _segment_to_disk_clearance,
)


def test_step0_schwarzschild_paraxial_init() -> None:
    """Verify Step 0 (tilt = 0 deg) starts focused with NA = 0.650, M = 50.0 +/- 1.0x, WFE < 1000 nm."""
    params = get_default_params(
        topology="2-Mirror",
        basis="Conic",
        max_poly_order=0,
        na_image=0.65,
        demagnification=50.0,
        field_size_um=200.0,
        off_axis_tilt_deg=0.0,
    )
    sys = build_off_axis_system(params, wavelength_nm=266.0)
    ev = evaluate_optic(sys, params, wavelength_nm=266.0, field_grid_n=3, num_rings=4)

    assert abs(ev.actual_na_image - 0.650) <= 0.005
    assert abs(ev.actual_demagnification - 50.0) <= 1.0
    assert ev.max_rms_wfe_nm < 1000.0
    assert ev.max_telecentricity_deg < 0.30


def test_bfs_subtraction_pure_sphere() -> None:
    """Verify a pure sphere of R=55 mm and R_ap=43 mm reports Freeform Dep. < 0.01 um."""
    geom = StandardGeometry(CoordinateSystem(), radius=55.0, conic=0.0)
    sag_res = _compute_mirror_sag_departure(geom, semi_aperture_mm=43.0, mirror_idx=1)
    assert sag_res.max_departure_um < 0.01


def test_ray_disk_occlusion_detection() -> None:
    """Verify ray segment piercing a mirror disk returns negative clearance."""
    a = np.array([0.0, 0.0, -10.0])
    b = np.array([0.0, 0.0, 10.0])
    center = np.array([0.0, 5.0, 0.0])
    normal = np.array([0.0, 0.0, 1.0])
    clr = _segment_to_disk_clearance(a, b, center, normal, disk_radius=20.0)
    assert clr < 0.0


def test_z5_perturbation_saddle_and_pupil() -> None:
    """Verify perturbing Z5 on M1 yields a saddle sag map and changes pupil Z5."""
    p0 = get_default_params("2-Mirror", basis="Zernike", max_poly_order=6, off_axis_tilt_deg=0.0)
    p0.mirrors[0].norm_radius_mm = 75.0
    s0 = build_off_axis_system(p0, wavelength_nm=266.0)
    ev0 = evaluate_optic(s0, p0, wavelength_nm=266.0, field_grid_n=3, num_rings=4)

    p1 = get_default_params("2-Mirror", basis="Zernike", max_poly_order=6, off_axis_tilt_deg=0.0)
    p1.mirrors[0].norm_radius_mm = 75.0
    p1.mirrors[0].poly_coeffs[4] = 0.02  # 20 um Z5 (0-deg astigmatism)
    s1 = build_off_axis_system(p1, wavelength_nm=266.0)
    ev1 = evaluate_optic(s1, p1, wavelength_nm=266.0, field_grid_n=3, num_rings=4)

    # Check saddle shape on M1 sag departure (x-axis vs y-axis have opposite signs)
    dep = ev1.mirror_sags[0].departure_um_grid
    mid = dep.shape[0] // 2
    val_x = dep[mid, -5]
    val_y = dep[-5, mid]
    assert val_x * val_y < 0.0

    # Check center-field pupil Z5 changed significantly
    z5_0 = ev0.field_results[4].zernike_coeffs_waves[4]
    z5_1 = ev1.field_results[4].zernike_coeffs_waves[4]
    assert abs(z5_1 - z5_0) > 10.0


def test_unobscured_3m_and_4m_positive_clearance_and_powered_mirrors() -> None:
    """Verify 3-Mirror Z-fold and 4-Mirror W-fold have positive clearance (>10 mm) and no flat mirrors."""
    for topo in ("3-Mirror", "4-Mirror"):
        p = get_default_params(topo, basis="Zernike", max_poly_order=4, off_axis_tilt_deg=12.0)  # type: ignore[arg-type]
        s = build_off_axis_system(p, wavelength_nm=266.0)
        ev = evaluate_optic(s, p, wavelength_nm=266.0, field_grid_n=3, num_rings=4)
        assert ev.min_clearance_mm > 10.0, f"{topo} clearance {ev.min_clearance_mm} <= 10 mm"
        assert abs(ev.actual_na_image - 0.650) <= 0.005
        for m in p.mirrors:
            assert abs(m.radius_mm) <= 800.0, f"{topo} has flat mirror R={m.radius_mm}"
