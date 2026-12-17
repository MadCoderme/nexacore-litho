"""Optical performance evaluator for Experiment 1 (Reverse Trace: Wafer -> DMD)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from optiland import optic, wavefront
from optiland.paraxial_path import ParaxialDomainWarning
from scipy.optimize import least_squares as _scipy_lsq

from b2_sim.common.config import B2GatesConfig, Exp01OpticsConfig
from b2_sim.common.plotting import GateStatus, evaluate_gate_max, evaluate_gate_min
from b2_sim.exp01_freeform_optics.catadioptric_audit import CatadioptricAuditResult, run_catadioptric_audit
from b2_sim.exp01_freeform_optics.topologies import OpticalSystemParams, mirror_surface_indices

warnings.filterwarnings("ignore", category=ParaxialDomainWarning)


@dataclass
class FieldPointResult:
    field_idx: int
    wafer_target_um: tuple[float, float]
    hx: float
    hy: float
    rms_wfe_nm: float
    strehl: float
    telecentricity_deg: float
    distortion_dx_nm: float
    distortion_dy_nm: float
    distortion_mag_nm: float
    zernike_coeffs_waves: np.ndarray  # 37 Fringe terms
    spot_dx_nm: np.ndarray
    spot_dy_nm: np.ndarray
    rms_spot_nm: float


@dataclass
class MirrorSagResult:
    mirror_idx: int
    semi_aperture_mm: float
    max_departure_um: float
    rms_departure_um: float
    x_grid_mm: np.ndarray
    y_grid_mm: np.ndarray
    departure_um_grid: np.ndarray
    max_non_conic_departure_um: float = 0.0
    field_separation_pct: float = 0.0


@dataclass
class Exp01EvaluationResult:
    topology: str
    basis: str
    max_poly_order: int
    wavelength_nm: float
    field_results: list[FieldPointResult]
    mirror_sags: list[MirrorSagResult]
    max_rms_wfe_nm: float
    mean_rms_wfe_nm: float
    min_strehl: float
    max_telecentricity_deg: float
    max_distortion_nm: float
    min_clearance_mm: float
    working_distance_mm: float
    max_freeform_departure_um: float
    actual_na_image: float
    actual_demagnification: float
    magnification_error: float = 0.0
    bounding_box_mm: float = 0.0
    ray_paths_yz: list[dict] = field(default_factory=list)
    mirror_profiles_yz: list[dict] = field(default_factory=list)
    catadioptric_audit: CatadioptricAuditResult | None = None
    gate_statuses: dict[str, GateStatus] = field(default_factory=dict)
    all_gates_pass: bool = False


def _segment_to_disk_clearance(
    a: np.ndarray,
    b: np.ndarray,
    center: np.ndarray,
    normal: np.ndarray,
    disk_radius: float,
) -> float:
    """Exact 3D ray-segment to circular mirror-disk clearance (negative if segment pierces disk)."""
    ab = b - a
    denom = float(np.dot(ab, normal))
    min_dist = float("inf")

    # 1. Exact ray-plane intersection check for t in (0, 1)
    if abs(denom) > 1e-9:
        t_star = float(np.dot(center - a, normal)) / denom
        if 0.0 < t_star < 1.0:
            p_star = a + t_star * ab
            r_star = float(np.linalg.norm(p_star - center))
            if r_star <= disk_radius:
                # Ray physically pierces the mirror disk!
                return -(disk_radius - r_star)
            min_dist = min(min_dist, r_star - disk_radius)

    # 2. Endpoint distances to the disk
    for p in (a, b):
        v = p - center
        axial = float(np.dot(v, normal))
        v_tan = v - axial * normal
        r_tan = float(np.linalg.norm(v_tan))
        if r_tan <= disk_radius:
            d = abs(axial)
        else:
            d = float(np.hypot(axial, r_tan - disk_radius))
        if d < min_dist:
            min_dist = d

    return min_dist


def _compute_mirror_sag_departure(
    geom,
    semi_aperture_mm: float,
    mirror_idx: int,
    grid_n: int = 41,
    center_y_local_mm: float = 0.0,
) -> MirrorSagResult:
    """Compute freeform sag departure (um) from both Best-Fit Sphere and Base Conic over illuminated aperture."""
    lim = max(1.0, float(semi_aperture_mm))
    xs = np.linspace(-lim, lim, grid_n)
    ys = np.linspace(center_y_local_mm - lim, center_y_local_mm + lim, grid_n)
    xx, yy = np.meshgrid(xs, ys)
    rr2 = xx**2 + (yy - center_y_local_mm) ** 2
    mask = rr2 <= lim**2

    try:
        z_sag = np.asarray(geom.sag(xx[mask], yy[mask]), dtype=float)
    except Exception:
        z_sag = np.zeros(int(np.sum(mask)), dtype=float)

    finite_sag = np.isfinite(z_sag)
    if np.sum(finite_sag) < 6:
        return MirrorSagResult(
            mirror_idx=mirror_idx,
            semi_aperture_mm=lim,
            max_departure_um=0.0,
            rms_departure_um=0.0,
            x_grid_mm=xs,
            y_grid_mm=ys,
            departure_um_grid=np.full_like(xx, np.nan, dtype=float),
            max_non_conic_departure_um=0.0,
        )

    x_m = xx[mask][finite_sag]
    y_m = yy[mask][finite_sag]
    y_rel = y_m - center_y_local_mm
    r2_rel = x_m**2 + y_rel**2
    z_sag_f = z_sag[finite_sag]

    # 1. Departure from Base Conic (non-conic freeform departure)
    r_base = float(getattr(geom, "radius", np.inf))
    k_base = float(getattr(geom, "k", getattr(geom, "conic", 0.0)))
    r2_abs = x_m**2 + y_m**2
    if np.isfinite(r_base) and abs(r_base) > 1e-6 and abs(r_base) < 1e9:
        c_b = 1.0 / r_base
        arg_b = np.maximum(1e-9, 1.0 - (1.0 + k_base) * (c_b**2) * r2_abs)
        z_conic = (c_b * r2_abs) / (1.0 + np.sqrt(arg_b))
    else:
        z_conic = np.zeros_like(r2_abs)
    non_conic_um = (z_sag_f - z_conic) * 1000.0
    max_non_conic_um = float(np.max(np.abs(non_conic_um))) if non_conic_um.size else 0.0

    # 2. Departure from nonlinear least-squares Best-Fit Sphere (centered on illuminated aperture)
    A = np.column_stack([np.ones_like(r2_rel), x_m, y_rel, r2_rel])
    coeffs, _, _, _ = np.linalg.lstsq(A, z_sag_f, rcond=None)
    z0_init, tx_init, ty_init, c1 = [float(v) for v in coeffs]
    tx_init = float(np.clip(tx_init, -2.0, 2.0))
    ty_init = float(np.clip(ty_init, -2.0, 2.0))
    c_init = float(np.clip(2.0 * c1, -0.95 / lim, 0.95 / lim))

    def _bfs_res(p: np.ndarray) -> np.ndarray:
        z0, tx, ty, c_bfs = p
        arg = np.maximum(1e-6, 1.0 - (c_bfs**2) * r2_rel)
        z_bfs = z0 + tx * x_m + ty * y_rel + (c_bfs * r2_rel) / (1.0 + np.sqrt(arg))
        return z_sag_f - z_bfs

    c_bound = 0.999 / lim
    sol = _scipy_lsq(
        _bfs_res,
        np.array([z0_init, tx_init, ty_init, c_init], dtype=float),
        bounds=(
            [-np.inf, -3.0, -3.0, -c_bound],
            [np.inf, 3.0, 3.0, c_bound],
        ),
        method="trf",
        max_nfev=40,
    )
    dep_um_masked = sol.fun * 1000.0
    dep_grid = np.full_like(xx, np.nan, dtype=float)
    valid_indices = np.flatnonzero(mask)[finite_sag]
    dep_grid.ravel()[valid_indices] = dep_um_masked

    max_dep = float(np.max(np.abs(dep_um_masked))) if dep_um_masked.size else 0.0
    rms_dep = float(np.sqrt(np.mean(dep_um_masked**2))) if dep_um_masked.size else 0.0

    return MirrorSagResult(
        mirror_idx=mirror_idx,
        semi_aperture_mm=lim,
        max_departure_um=max_dep,
        rms_departure_um=rms_dep,
        x_grid_mm=xs,
        y_grid_mm=ys,
        departure_um_grid=dep_grid,
        max_non_conic_departure_um=max_non_conic_um,
    )


def evaluate_optic(
    sys: optic.Optic,
    params: OpticalSystemParams,
    wavelength_nm: float = 266.0,
    field_grid_n: int = 3,
    num_rings: int = 6,
    gates: B2GatesConfig | None = None,
    config: Exp01OpticsConfig | None = None,
) -> Exp01EvaluationResult:
    """Evaluate reverse-traced (Wafer -> DMD) optical performance, clearance, and pass/fail gates."""
    gates = gates or B2GatesConfig()
    wl_um = wavelength_nm * 1e-3
    n_surfaces = len(sys.surfaces)
    n_mirrors = len(params.mirrors)
    m_surf_indices = mirror_surface_indices(params)

    half_wafer_um = params.field_size_um / 2.0
    coords_um = np.linspace(-half_wafer_um, half_wafer_um, field_grid_n)
    max_field_mm = float(sys.fields.max_field) if sys.fields.max_field > 0 else 1.0

    # DMD (image in reverse trace) coordinate system
    dmd_cs = sys.surfaces[-1].geometry.cs
    rx_dmd = float(dmd_cs.rx)
    dmd_y_axis = np.array([0.0, np.cos(rx_dmd), np.sin(rx_dmd)], dtype=float)
    dmd_origin = np.array([float(dmd_cs.x), float(dmd_cs.y), float(dmd_cs.z)], dtype=float)

    # Trace center field (0, 0) to verify wafer-side NA and ray validity
    try:
        center_rays = sys.trace(Hx=0.0, Hy=0.0, wavelength=wl_um, num_rays=num_rings, distribution="hexapolar")
        valid_c = np.isfinite(center_rays.x) & (center_rays.i > 0)
    except Exception:
        center_rays = None
        valid_c = np.zeros(1, dtype=bool)
    if center_rays is None or np.sum(valid_c) < 3:
        return Exp01EvaluationResult(
            topology=params.topology,
            basis=params.basis,
            max_poly_order=params.max_poly_order,
            wavelength_nm=wavelength_nm,
            field_results=[],
            mirror_sags=[],
            max_rms_wfe_nm=9999.0,
            mean_rms_wfe_nm=9999.0,
            min_strehl=0.0,
            max_telecentricity_deg=90.0,
            max_distortion_nm=99999.0,
            min_clearance_mm=0.0,
            working_distance_mm=float(params.d_obj_mm),
            max_freeform_departure_um=999.0,
            actual_na_image=0.0,
            actual_demagnification=0.0,
            magnification_error=params.demagnification,
            all_gates_pass=False,
        )

    # Wafer-side NA from launched rays at Surface 0 (Wafer)
    s0 = sys.surfaces[0]
    L0 = np.asarray(s0.L, dtype=float)[valid_c]
    M0 = np.asarray(s0.M, dtype=float)[valid_c]
    N0 = np.asarray(s0.N, dtype=float)[valid_c]
    u0_chief = np.array([L0[0], M0[0], N0[0]], dtype=float)
    u0_chief /= np.linalg.norm(u0_chief)
    dots_0 = L0 * u0_chief[0] + M0 * u0_chief[1] + N0 * u0_chief[2]
    actual_na_wafer = float(np.max(np.sqrt(np.maximum(0.0, 1.0 - np.clip(dots_0, -1.0, 1.0) ** 2))))

    # Track mirror clear apertures & center-field beam radii around each mirror's chief-ray intercept
    mirror_chief_pts = np.zeros((n_mirrors, 3), dtype=float)
    mirror_center_beam_r = np.full(n_mirrors, 1.0, dtype=float)
    mirror_max_chief_sep = np.zeros(n_mirrors, dtype=float)
    for k_m, s_idx in enumerate(m_surf_indices):
        sf_c = sys.surfaces[s_idx]
        c_pt = np.array([float(sf_c.x[0]), float(sf_c.y[0]), float(sf_c.z[0])], dtype=float)
        mirror_chief_pts[k_m] = c_pt
        sx_c = np.asarray(sf_c.x, dtype=float)
        sy_c = np.asarray(sf_c.y, dtype=float)
        sz_c = np.asarray(sf_c.z, dtype=float)
        ok_c = np.isfinite(sx_c) & np.isfinite(sy_c) & np.isfinite(sz_c)
        if np.any(ok_c):
            d_c = np.sqrt((sx_c[ok_c] - c_pt[0]) ** 2 + (sy_c[ok_c] - c_pt[1]) ** 2 + (sz_c[ok_c] - c_pt[2]) ** 2)
            mirror_center_beam_r[k_m] = max(0.2, float(np.max(d_c)))

    mirror_semi_aps = np.zeros(n_mirrors, dtype=float)
    ray_paths_yz: list[dict] = []
    all_field_segments: list[tuple[int, np.ndarray, np.ndarray]] = []

    raw_fields: list[dict] = []
    idx = 0
    for wy_um in coords_um:
        for wx_um in coords_um:
            hx = (wx_um * 1e-3) / max_field_mm
            hy = (wy_um * 1e-3) / max_field_mm
            try:
                rays = sys.trace(Hx=hx, Hy=hy, wavelength=wl_um, num_rays=num_rings, distribution="hexapolar")
            except Exception:
                rays = None

            valid = np.isfinite(rays.x) & (rays.i > 0) if rays is not None else np.zeros(1, dtype=bool)
            if rays is None or np.sum(valid) < 5:
                rms_wfe_nm = 5000.0
                strehl = 0.0
                coeffs = np.zeros(37, dtype=float)
                tel_deg = 45.0
                x_dmd_um, y_dmd_um = 0.0, 0.0
                dx_dmd_nm = np.zeros(1)
                dy_dmd_nm = np.zeros(1)
            else:
                # Wafer-side telecentricity from launched chief ray at Surface 0 (normal = +z)
                n0_chief = min(1.0, abs(float(sys.surfaces[0].N[0])))
                tel_deg = float(np.degrees(np.arccos(n0_chief)))

                # Chief ray intercept on DMD plane (um)
                p_dmd = np.array([rays.x[0], rays.y[0], rays.z[0]], dtype=float)
                rel = p_dmd - dmd_origin
                x_dmd_um = float(rel[0]) * 1000.0
                y_dmd_um = float(np.dot(rel, dmd_y_axis)) * 1000.0

                # Spot diagram at DMD plane (nm), scaled back to wafer-equivalent below
                px = rays.x[valid] - p_dmd[0]
                py = rays.y[valid] - p_dmd[1]
                pz = rays.z[valid] - p_dmd[2]
                dx_dmd_nm = px * 1e6
                dy_dmd_nm = (py * dmd_y_axis[1] + pz * dmd_y_axis[2]) * 1e6

                try:
                    opd = wavefront.ZernikeOPD(
                        sys,
                        field=(hx, hy),
                        wavelength=wl_um,
                        num_rings=num_rings,
                        zernike_type="fringe",
                        num_terms=37,
                        strategy="centroid",
                    )
                    coeffs = np.asarray(opd.coeffs, dtype=float).copy()
                    if coeffs.size >= 3:
                        coeffs[:3] = 0.0
                    # Area-weighted unit-disk RMS of the 37-term Fringe Zernike wavefront (matches Exp 3 bit-for-bit)
                    from optiland.zernike import ZernikeFringe

                    _ax = np.linspace(-1.0, 1.0, 129)
                    _rx, _ry = np.meshgrid(_ax, _ax)
                    _in = (_rx * _rx + _ry * _ry) <= 1.0
                    _w_fit = np.asarray(
                        ZernikeFringe(coeffs=coeffs).poly(np.hypot(_rx[_in], _ry[_in]), np.arctan2(_ry[_in], _rx[_in])),
                        dtype=float,
                    )
                    _A_disk = np.column_stack([np.ones_like(_w_fit), _rx[_in], _ry[_in]])
                    _ptt_d, *_ = np.linalg.lstsq(_A_disk, _w_fit, rcond=None)
                    rms_waves = float(np.sqrt(np.mean((_w_fit - _A_disk @ _ptt_d) ** 2)))
                    rms_wfe_nm = rms_waves * wavelength_nm
                    strehl = float(np.exp(-(2.0 * np.pi * rms_waves) ** 2))
                except Exception:
                    rms_wfe_nm = 5000.0
                    strehl = 0.0
                    coeffs = np.zeros(37, dtype=float)

                # Track mirror clear apertures and field chief-ray separation
                for k_m, s_idx in enumerate(m_surf_indices):
                    surf = sys.surfaces[s_idx]
                    c_pt = mirror_chief_pts[k_m]
                    sx = np.asarray(surf.x, dtype=float)
                    sy = np.asarray(surf.y, dtype=float)
                    sz = np.asarray(surf.z, dtype=float)
                    v_ok = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(sz)
                    if np.any(v_ok):
                        chief_sep = float(
                            np.sqrt((sx[0] - c_pt[0]) ** 2 + (sy[0] - c_pt[1]) ** 2 + (sz[0] - c_pt[2]) ** 2)
                        )
                        if np.isfinite(chief_sep):
                            mirror_max_chief_sep[k_m] = max(mirror_max_chief_sep[k_m], chief_sep)
                        dists = np.sqrt(
                            (sx[v_ok] - c_pt[0]) ** 2
                            + (sy[v_ok] - c_pt[1]) ** 2
                            + (sz[v_ok] - c_pt[2]) ** 2
                        )
                        mirror_semi_aps[k_m] = max(
                            mirror_semi_aps[k_m], float(np.max(dists)) + 2.0
                        )

                if (abs(wx_um) < 1e-6 and abs(wy_um) < 1e-6) or (
                    abs(abs(wx_um) - half_wafer_um) < 1e-3 and abs(abs(wy_um) - half_wafer_um) < 1e-3
                ):
                    n_rays_traced = len(sys.surfaces[0].y)
                    sample_ids = [0]
                    if n_rays_traced > 6:
                        sample_ids.extend([1, max(2, n_rays_traced // 2), n_rays_traced - 1])
                    for r_id in sample_ids:
                        ys_path, zs_path = [], []
                        pts_3d = []
                        for s_i in range(n_surfaces):
                            s = sys.surfaces[s_i]
                            pt = np.array([float(s.x[r_id]), float(s.y[r_id]), float(s.z[r_id])])
                            pts_3d.append(pt)
                            ys_path.append(pt[1])
                            zs_path.append(pt[2])
                        if all(np.isfinite(ys_path)) and all(np.isfinite(zs_path)):
                            ray_paths_yz.append({
                                "field": f"({wx_um:.0f},{wy_um:.0f})um",
                                "y_mm": ys_path,
                                "z_mm": zs_path,
                            })
                            for s_i in range(n_surfaces - 1):
                                all_field_segments.append((s_i, pts_3d[s_i], pts_3d[s_i + 1]))

            raw_fields.append({
                "idx": idx,
                "wx_um": float(wx_um),
                "wy_um": float(wy_um),
                "hx": float(hx),
                "hy": float(hy),
                "x_dmd_um": x_dmd_um,
                "y_dmd_um": y_dmd_um,
                "rms_wfe_nm": rms_wfe_nm,
                "strehl": strehl,
                "tel_deg": tel_deg,
                "coeffs": coeffs,
                "dx_dmd_nm": dx_dmd_nm,
                "dy_dmd_nm": dy_dmd_nm,
            })
            idx += 1

    # Decouple best-fit linear magnification M_fit from nonlinear optical distortion
    # Fit X and Y separately to handle odd-mirror reflection parity cleanly
    w_coords = np.array([[f["wx_um"], f["wy_um"]] for f in raw_fields])
    dmd_coords = np.array([[f["x_dmd_um"], f["y_dmd_um"]] for f in raw_fields])
    center_dmd = dmd_coords[len(raw_fields) // 2]
    dmd_rel = dmd_coords - center_dmd
    denom_x = float(np.sum(w_coords[:, 0] ** 2))
    denom_y = float(np.sum(w_coords[:, 1] ** 2))
    if denom_x > 1e-6 and denom_y > 1e-6:
        sx = float(np.sum(w_coords[:, 0] * dmd_rel[:, 0])) / denom_x
        sy = float(np.sum(w_coords[:, 1] * dmd_rel[:, 1])) / denom_y
        actual_m = 0.5 * (abs(sx) + abs(sy))
        sign_x = 1.0 if sx >= 0 else -1.0
        sign_y = 1.0 if sy >= 0 else -1.0
    else:
        actual_m = 0.0
        sign_x, sign_y = 1.0, 1.0

    mag_error = abs(actual_m - params.demagnification)
    m_scale = max(1e-4, actual_m)

    field_results: list[FieldPointResult] = []
    for f in raw_fields:
        # Pure nonlinear distortion at wafer scale after removing best-fit linear magnification M_fit
        wafer_mapped_x_um = (f["x_dmd_um"] - center_dmd[0]) / (sign_x * m_scale)
        wafer_mapped_y_um = (f["y_dmd_um"] - center_dmd[1]) / (sign_y * m_scale)
        dist_dx_nm = (wafer_mapped_x_um - f["wx_um"]) * 1000.0
        dist_dy_nm = (wafer_mapped_y_um - f["wy_um"]) * 1000.0
        dist_mag_nm = float(np.hypot(dist_dx_nm, dist_dy_nm))

        dx_wafer_nm = f["dx_dmd_nm"] / m_scale
        dy_wafer_nm = f["dy_dmd_nm"] / m_scale
        rms_spot = float(np.sqrt(np.mean(dx_wafer_nm**2 + dy_wafer_nm**2)))
        field_results.append(
            FieldPointResult(
                field_idx=f["idx"],
                wafer_target_um=(f["wx_um"], f["wy_um"]),
                hx=f["hx"],
                hy=f["hy"],
                rms_wfe_nm=f["rms_wfe_nm"],
                strehl=f["strehl"],
                telecentricity_deg=f["tel_deg"],
                distortion_dx_nm=dist_dx_nm,
                distortion_dy_nm=dist_dy_nm,
                distortion_mag_nm=dist_mag_nm,
                zernike_coeffs_waves=f["coeffs"],
                spot_dx_nm=dx_wafer_nm,
                spot_dy_nm=dy_wafer_nm,
                rms_spot_nm=rms_spot,
            )
        )

    # Beam-to-mirror edge clearance (mm)
    min_clearance_mm = float("inf")
    mirror_profiles_yz: list[dict] = []
    mirror_sags: list[MirrorSagResult] = []
    for k_m, s_idx in enumerate(m_surf_indices):
        m_num = k_m + 1
        surf = sys.surfaces[s_idx]
        cs = surf.geometry.cs
        rx_m = float(cs.rx)
        c_pt = mirror_chief_pts[k_m]
        normal = np.array([0.0, -np.sin(rx_m), np.cos(rx_m)], dtype=float)
        semi_ap = max(10.0, float(mirror_semi_aps[k_m]))

        for s_from, p_a, p_b in all_field_segments:
            if s_from == s_idx or (s_from + 1) == s_idx:
                continue
            # Ignore dummy +z entry segment (0 -> 1) when use_oap_m1
            if params.use_oap_m1 and s_from == 0:
                continue
            d = _segment_to_disk_clearance(p_a, p_b, c_pt, normal, semi_ap)
            if d < min_clearance_mm:
                min_clearance_mm = d

        # Compute local Y center of illuminated aperture relative to parent vertex cs
        rel_c = c_pt - np.array([float(cs.x), float(cs.y), float(cs.z)], dtype=float)
        y_axis_loc = np.array([0.0, np.cos(rx_m), np.sin(rx_m)], dtype=float)
        cy_loc = float(np.dot(rel_c, y_axis_loc))

        local_y = np.linspace(cy_loc - semi_ap, cy_loc + semi_ap, 41)
        try:
            local_z = np.asarray(surf.geometry.sag(np.zeros_like(local_y), local_y), dtype=float)
        except Exception:
            local_z = np.zeros_like(local_y)
        glob_y = float(cs.y) + local_y * np.cos(rx_m) - local_z * np.sin(rx_m)
        glob_z = float(cs.z) + local_y * np.sin(rx_m) + local_z * np.cos(rx_m)
        mirror_profiles_yz.append({
            "name": f"M{m_num}",
            "y_mm": glob_y.tolist(),
            "z_mm": glob_z.tolist(),
            "semi_ap_mm": semi_ap,
            "center_y_mm": float(c_pt[1]),
            "center_z_mm": float(c_pt[2]),
        })

        sag_res = _compute_mirror_sag_departure(
            surf.geometry, semi_ap, m_num, center_y_local_mm=cy_loc
        )
        sag_res.field_separation_pct = float(
            (mirror_max_chief_sep[k_m] / max(0.2, mirror_center_beam_r[k_m])) * 100.0
        )
        mirror_sags.append(sag_res)

    # Compute total optical bounding box (max of Y-span and Z-span across wafer, mirrors, and DMD)
    all_pts = [np.array([0.0, 0.0, 0.0]), dmd_origin] + [mirror_chief_pts[k_m] for k_m in range(n_mirrors)]
    pts_arr = np.vstack(all_pts)
    y_span = float(np.max(pts_arr[:, 1]) - np.min(pts_arr[:, 1]))
    z_span = float(np.max(pts_arr[:, 2]) - np.min(pts_arr[:, 2]))
    bounding_box_mm = max(y_span, z_span)

    if not np.isfinite(min_clearance_mm):
        min_clearance_mm = 0.0

    working_distance_mm = float(params.d_obj_mm)
    max_rms_wfe_nm = max(f.rms_wfe_nm for f in field_results)
    mean_rms_wfe_nm = float(np.mean([f.rms_wfe_nm for f in field_results]))
    min_strehl = min(f.strehl for f in field_results)
    max_tel_deg = max(f.telecentricity_deg for f in field_results)
    max_dist_nm = max(f.distortion_mag_nm for f in field_results)
    if params.use_oap_m1 or params.lenses:
        max_dep_um = max((m.max_non_conic_departure_um for m in mirror_sags), default=0.0)
    else:
        max_dep_um = max((m.max_departure_um for m in mirror_sags), default=0.0)

    cat_audit = run_catadioptric_audit(sys, params, config=config, wavelength_nm=wavelength_nm) if params.lenses else None

    gate_statuses = {
        "rms_wfe": evaluate_gate_max(max_rms_wfe_nm, gates.rms_wfe_max_nm),
        "strehl": evaluate_gate_min(min_strehl, gates.strehl_min),
        "na_image": evaluate_gate_max(abs(actual_na_wafer - params.na_image), gates.na_tol),
        "magnification": evaluate_gate_max(mag_error, gates.magnification_tol),
        "telecentricity": evaluate_gate_max(max_tel_deg, gates.telecentricity_max_deg),
        "distortion": evaluate_gate_max(max_dist_nm, gates.distortion_max_nm),
        "clearance": evaluate_gate_min(min_clearance_mm, gates.min_clearance_mm),
        "working_distance": evaluate_gate_min(working_distance_mm, gates.working_distance_min_mm),
        "freeform_departure": evaluate_gate_max(max_dep_um, gates.max_freeform_departure_um),
    }
    all_pass = all(v == "PASS" for v in gate_statuses.values())

    return Exp01EvaluationResult(
        topology=params.topology,
        basis=params.basis,
        max_poly_order=params.max_poly_order,
        wavelength_nm=wavelength_nm,
        field_results=field_results,
        mirror_sags=mirror_sags,
        max_rms_wfe_nm=max_rms_wfe_nm,
        mean_rms_wfe_nm=mean_rms_wfe_nm,
        min_strehl=min_strehl,
        max_telecentricity_deg=max_tel_deg,
        max_distortion_nm=max_dist_nm,
        min_clearance_mm=min_clearance_mm,
        working_distance_mm=working_distance_mm,
        max_freeform_departure_um=max_dep_um,
        actual_na_image=actual_na_wafer,
        actual_demagnification=actual_m,
        magnification_error=mag_error,
        bounding_box_mm=bounding_box_mm,
        ray_paths_yz=ray_paths_yz,
        mirror_profiles_yz=mirror_profiles_yz,
        catadioptric_audit=cat_audit,
        gate_statuses=gate_statuses,
        all_gates_pass=all_pass,
    )
