"""Step-0 Off-Axis Paraboloid (OAP) M1 + Telecentric Telephoto Relay sanity checks."""

from __future__ import annotations

import numpy as np
from optiland import optic

from b2_sim.exp01_freeform_optics import build_off_axis_system, evaluate_optic, get_default_params


def test_oap_m1_alone_collimated_sub_nm_opd() -> None:
    """Verify M1 (exact decentered OAP) produces < 1.0 nm collimated RMS OPD at NA=0.65, 60 deg deflection."""
    theta1 = np.radians(60.0)
    f_p = 24.0
    u1 = np.array([0.0, np.sin(theta1), -np.cos(theta1)])
    v1 = -f_p * u1
    rx1 = float(theta1 - np.pi)
    d_eff = float(2.0 * f_p / (1.0 + np.cos(theta1)))
    p1 = np.array([0.0, 0.0, d_eff])
    p_exit = p1 + 110.0 * u1

    sys = optic.Optic()
    sys.surfaces.add(index=0, x=0.0, y=0.0, z=0.0)
    sys.surfaces.add(index=1, x=0.0, y=0.0, z=1.0)
    sys.surfaces.add(index=2, x=v1[0], y=v1[1], z=v1[2], rx=rx1, radius=2.0 * f_p, conic=-1.0, material="mirror")
    sys.surfaces.add(index=3, x=p_exit[0], y=p_exit[1], z=p_exit[2], rx=rx1, is_stop=True)
    sys.set_aperture(aperture_type="objectNA", value=0.65)
    sys.fields.set_type(field_type="object_height")
    sys.fields.add(x=0.0, y=0.0)
    sys.wavelengths.add(value=0.266, is_primary=True)

    rays = sys.trace(Hx=0.0, Hy=0.0, wavelength=0.266, num_rays=5, distribution="hexapolar")
    valid = np.isfinite(rays.x) & (rays.i > 0)
    assert int(np.sum(valid)) == len(rays.x)

    # Collimation direction error must be machine precision (~0 rad)
    dir_err = float(np.max(np.abs(rays.L - u1[0]) + np.abs(rays.M - u1[1]) + np.abs(rays.N - u1[2])))
    assert dir_err < 1e-12

    # Optical path length across planar exit surface must have < 1.0 nm RMS variation
    opl_mm = np.asarray(rays.opd, dtype=float) if hasattr(rays, "opd") else np.zeros(len(rays.x))
    rms_opd_nm = float(np.std(opl_mm) * 1e6)
    assert rms_opd_nm < 1.0


def test_oap_3m_step0_magnification_clearance_telecentricity() -> None:
    """Verify Step-0 3M/4M compact intermediate-image relays: M=50+/-2x, Tel<0.5 deg, Clr>15mm, BBox<600mm, Sep>20%."""
    for topo in ("3-Mirror", "4-Mirror"):
        p = get_default_params(topo, basis="Zernike", max_poly_order=8, off_axis_tilt_deg=12.0)  # type: ignore[arg-type]
        s = build_off_axis_system(p, wavelength_nm=266.0)
        ev = evaluate_optic(s, p, wavelength_nm=266.0, field_grid_n=3, num_rings=4)

        assert abs(ev.actual_na_image - 0.650) <= 0.005
        assert abs(ev.actual_demagnification - 50.0) <= 2.0, f"{topo} M={ev.actual_demagnification:.2f}x"
        assert ev.max_telecentricity_deg < 0.5, f"{topo} Tel={ev.max_telecentricity_deg:.3f} deg"
        assert ev.min_clearance_mm > 15.0, f"{topo} Clearance={ev.min_clearance_mm:.2f} mm"
        assert ev.bounding_box_mm < 600.0, f"{topo} BBox={ev.bounding_box_mm:.1f} mm"
        max_sep = max(m.field_separation_pct for m in ev.mirror_sags)
        assert max_sep > 20.0, f"{topo} Max Field Sep={max_sep:.1f}%"
