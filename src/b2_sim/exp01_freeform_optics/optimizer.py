"""Homotopy-guided dimensionless TRF optimizer with X-even freeform symmetry and Scheimpflug tilt."""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from optiland import wavefront
from scipy.optimize import least_squares

_ACTIVE_RES_FN: Callable[[np.ndarray], np.ndarray] | None = None


def _eval_res_worker(u_vec: np.ndarray) -> np.ndarray:
    """Module-level worker for forked parallel finite-difference Jacobian."""
    assert _ACTIVE_RES_FN is not None
    return _ACTIVE_RES_FN(u_vec)

from b2_sim.common.config import Exp01OpticsConfig, SystemB2BaselineConfig, get_project_root
from b2_sim.exp01_freeform_optics.catadioptric_audit import compute_lens_edge_thickness_mm
from b2_sim.exp01_freeform_optics.evaluator import (
    Exp01EvaluationResult,
    _segment_to_disk_clearance,
    evaluate_optic,
)
from b2_sim.exp01_freeform_optics.topologies import (
    BasisType,
    OpticalSystemParams,
    TopologyType,
    build_off_axis_system,
    get_default_params,
    get_x_even_indices,
    lens_surface_indices,
    mirror_surface_indices,
)


@dataclass
class OptimizationResult:
    params: OpticalSystemParams
    evaluation: Exp01EvaluationResult
    initial_evaluation: Exp01EvaluationResult
    history_rms_nm: list[float]
    n_evaluations: int


def _update_dynamic_norm_radii(params: OpticalSystemParams, wavelength_nm: float = 266.0) -> None:
    """Set each mirror's norm_radius_mm = 1.3 * max_ray_footprint_radius so rho <= 0.77 everywhere."""
    sys = build_off_axis_system(params, wavelength_nm=wavelength_nm)
    wl_um = wavelength_nm * 1e-3
    max_f = float(sys.fields.max_field) if sys.fields.max_field > 0 else 1.0
    half_w_mm = (params.field_size_um * 1e-3) / 2.0
    n_m = len(params.mirrors)
    m_indices = mirror_surface_indices(params)
    max_r = np.full(n_m, 4.0, dtype=float)

    for wx, wy in [(0.0, 0.0), (half_w_mm, half_w_mm), (-half_w_mm, -half_w_mm)]:
        try:
            sys.trace(Hx=wx / max_f, Hy=wy / max_f, wavelength=wl_um, num_rays=4, distribution="hexapolar")
        except Exception:
            continue
        for k_m, s_idx in enumerate(m_indices):
            surf = sys.surfaces[s_idx]
            cs = surf.geometry.cs
            sx = np.asarray(surf.x, dtype=float)
            sy = np.asarray(surf.y, dtype=float)
            sz = np.asarray(surf.z, dtype=float)
            ok = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(sz)
            if np.any(ok):
                dists = np.sqrt(
                    (sx[ok] - float(cs.x)) ** 2
                    + (sy[ok] - float(cs.y)) ** 2
                    + (sz[ok] - float(cs.z)) ** 2
                )
                max_r[k_m] = max(max_r[k_m], float(np.max(dists)))

    for m_idx, m in enumerate(params.mirrors):
        m.norm_radius_mm = max(8.0, 1.35 * float(max_r[m_idx]))


def _pack_params(
    params: OpticalSystemParams,
    lock_fold_angles: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int], dict[int, list[int]]]:
    """Pack base geometry + Scheimpflug tilt + X-even freeform terms with O(1) scales."""
    x, lb, ub, scales = [], [], [], []
    base_indices: list[int] = [0, 1]
    order_free_indices: dict[int, list[int]] = {4: [], 6: [], 8: []}

    # 0: d_obj_mm (Wafer -> L1 or M1)
    x.append(params.d_obj_mm)
    lb.append(10.2 if params.lenses else 12.0)
    ub.append(35.0 if params.lenses else 120.0)
    scales.append(10.0 if params.lenses else 20.0)

    # 1: Scheimpflug DMD plane tilt (deg)
    x.append(params.dmd_tilt_deg)
    lb.append(-25.0)
    ub.append(25.0)
    scales.append(5.0)

    k = 2
    n_l = len(params.lenses)
    for l_idx, lens in enumerate(params.lenses):
        c1 = 0.0 if abs(lens.r1_mm) < 1e-6 else 1.0 / lens.r1_mm
        c2 = 0.0 if abs(lens.r2_mm) < 1e-6 else 1.0 / lens.r2_mm
        x.extend([c1, c2, lens.thickness_mm, lens.air_after_mm])
        lb.extend([-0.085, -0.085, 3.0, 1.0 if l_idx < n_l - 1 else 25.0])
        ub.extend([0.085, 0.085, 15.0, 18.0 if l_idx < n_l - 1 else 160.0])
        scales.extend([0.02, 0.02, 4.0, 5.0 if l_idx < n_l - 1 else 25.0])
        base_indices.extend([k, k + 1, k + 2, k + 3])
        k += 4
        if lens.enable_back_asphere:
            x.extend([lens.conic2, lens.a4_back, lens.a6_back, lens.a8_back])
            lb.extend([-6.0, -5e-5, -5e-8, -5e-11])
            ub.extend([6.0, 5e-5, 5e-8, 5e-11])
            scales.extend([1.0, 1e-7, 1e-10, 1e-13])
            # Activate L4 back asphere jointly with mirror freeforms (not in Stage 1 alone)
            for ord_k in (4, 6, 8):
                order_free_indices[ord_k].extend([k, k + 1, k + 2, k + 3])
            k += 4

    n_m = len(params.mirrors)
    is_unobscured_relay = params.topology in ("3-Mirror", "4-Mirror", "5-Mirror", "Catadioptric")
    for idx, m in enumerate(params.mirrors):
        c = 0.0 if abs(m.radius_mm) < 1e-6 else 1.0 / m.radius_mm
        x.append(c)
        # Keep every mirror powered (|R| <= 2000 mm) in 3M/4M relays so no mirror flattens out
        if is_unobscured_relay:
            if c >= 0:
                lb.append(0.0005)
                ub.append(0.04)
            else:
                lb.append(-0.04)
                ub.append(-0.0005)
        else:
            lb.append(-0.06)
            ub.append(0.06)
        scales.append(0.01)

        x.append(m.conic)
        lb.append(-8.0 if params.lenses else -4.0)
        ub.append(8.0 if params.lenses else 4.0)
        scales.append(1.0)

        x.append(m.distance_after_mm)
        if idx == n_m - 1:
            if is_unobscured_relay:
                lb.append(40.0)
                ub.append(575.0 if params.lenses else 550.0)  # Compact benchtop packaging (< 600 mm track!)
            else:
                lb.append(40.0)
                ub.append(2500.0)
        elif is_unobscured_relay:
            lb.append(80.0)
            ub.append(350.0)
        else:
            lb.append(25.0)
            ub.append(800.0)
        scales.append(50.0)

        base_indices.extend([k, k + 1, k + 2])
        k += 3

        if not lock_fold_angles:
            sgn = 1.0 if m.fold_angle_deg >= 0 else -1.0
            x.append(m.fold_angle_deg)
            if sgn > 0:
                lb.append(4.0)
                ub.append(75.0)
            else:
                lb.append(-75.0)
                ub.append(-4.0)
            scales.append(5.0)
            base_indices.append(k)
            k += 1

        if params.basis != "Conic" and params.max_poly_order > 0 and m.poly_coeffs.size > 0:
            x_even_all = get_x_even_indices(params.basis, params.max_poly_order)
            x_even_4 = set(get_x_even_indices(params.basis, min(4, params.max_poly_order)))
            x_even_6 = set(get_x_even_indices(params.basis, min(6, params.max_poly_order)))
            for c_idx in x_even_all:
                x.append(float(np.clip(m.poly_coeffs[c_idx], -2.0, 2.0)))
                lb.append(-2.0)
                ub.append(2.0)
                scales.append(0.01)
                if c_idx in x_even_4:
                    order_free_indices[4].append(k)
                if c_idx in x_even_6:
                    order_free_indices[6].append(k)
                order_free_indices[8].append(k)
                k += 1

    return (
        np.asarray(x, dtype=float),
        np.asarray(lb, dtype=float),
        np.asarray(ub, dtype=float),
        np.asarray(scales, dtype=float),
        base_indices,
        order_free_indices,
    )


def _unpack_params(
    x: np.ndarray,
    template: OpticalSystemParams,
    lock_fold_angles: bool = True,
) -> OpticalSystemParams:
    """Unpack optimization vector x into OpticalSystemParams."""
    p = copy.deepcopy(template)
    k = 0
    p.d_obj_mm = float(x[k])
    k += 1
    p.dmd_tilt_deg = float(x[k])
    k += 1

    for lens in p.lenses:
        c1 = float(x[k])
        c2 = float(x[k + 1])
        lens.r1_mm = 1e6 if abs(c1) < 1e-7 else 1.0 / c1
        lens.r2_mm = 1e6 if abs(c2) < 1e-7 else 1.0 / c2
        lens.thickness_mm = float(x[k + 2])
        lens.air_after_mm = float(x[k + 3])
        k += 4
        if lens.enable_back_asphere:
            lens.conic2 = float(x[k])
            lens.a4_back = float(x[k + 1])
            lens.a6_back = float(x[k + 2])
            lens.a8_back = float(x[k + 3])
            k += 4

    for m in p.mirrors:
        c = float(x[k])
        k += 1
        m.radius_mm = 1e6 if abs(c) < 1e-7 else 1.0 / c
        m.conic = float(x[k])
        k += 1
        m.distance_after_mm = float(x[k])
        k += 1

        if not lock_fold_angles:
            m.fold_angle_deg = float(x[k])
            k += 1

        if p.basis != "Conic" and p.max_poly_order > 0 and m.poly_coeffs.size > 0:
            m.poly_coeffs[:] = 0.0
            x_even_all = get_x_even_indices(p.basis, p.max_poly_order)
            for c_idx in x_even_all:
                m.poly_coeffs[c_idx] = float(x[k])
                k += 1

    return p


def _fast_min_clearance(sys, params: OpticalSystemParams) -> float:
    """Fast exact ray-segment vs mirror-disk clearance on traced center-field rays."""
    n_surf = len(sys.surfaces)
    m_indices = mirror_surface_indices(params)
    n_mirrors = len(m_indices)
    n_rays = len(sys.surfaces[0].x)
    if n_rays == 0:
        return 0.0
    sample_ids = [0] + ([1, n_rays // 2, n_rays - 1] if n_rays > 4 else [])

    semi_aps = np.full(n_mirrors, 25.0, dtype=float)
    centers = []
    normals = []
    for k_m, s_idx in enumerate(m_indices):
        sf = sys.surfaces[s_idx]
        cs = sf.geometry.cs
        rx_m = float(cs.rx)
        c = np.array([float(sf.x[0]), float(sf.y[0]), float(sf.z[0])], dtype=float)
        n = np.array([0.0, -np.sin(rx_m), np.cos(rx_m)], dtype=float)
        centers.append(c)
        normals.append(n)
        sx, sy, sz = np.asarray(sf.x, dtype=float), np.asarray(sf.y, dtype=float), np.asarray(sf.z, dtype=float)
        ok = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(sz)
        if np.any(ok):
            d = np.sqrt((sx[ok] - c[0]) ** 2 + (sy[ok] - c[1]) ** 2 + (sz[ok] - c[2]) ** 2)
            semi_aps[k_m] = max(10.0, float(np.max(d)) + 1.0)

    min_clr = float("inf")
    for r_id in sample_ids:
        pts = [np.array([float(sys.surfaces[s_i].x[r_id]), float(sys.surfaces[s_i].y[r_id]), float(sys.surfaces[s_i].z[r_id])]) for s_i in range(n_surf)]
        if any(not np.all(np.isfinite(p)) for p in pts):
            continue
        for s_from in range(n_surf - 1):
            if params.use_oap_m1 and s_from == 0:
                continue
            for k_m, s_idx in enumerate(m_indices):
                if s_from == s_idx or (s_from + 1) == s_idx:
                    continue
                d = _segment_to_disk_clearance(pts[s_from], pts[s_from + 1], centers[k_m], normals[k_m], semi_aps[k_m])
                if d < min_clr:
                    min_clr = d
    return 0.0 if not np.isfinite(min_clr) else min_clr


def optimize_topology(
    config: Exp01OpticsConfig,
    baseline: SystemB2BaselineConfig | None = None,
    topology: TopologyType | None = None,
    basis: BasisType | None = None,
    max_poly_order: int | None = None,
    progress_cb: Callable[[int, int, float], None] | None = None,
) -> OptimizationResult:
    """Run homotopy-guided dimensionless TRF optimization from analytical Step-0 to target tilt."""
    baseline = baseline or SystemB2BaselineConfig()
    topo = topology or config.topology
    bas = basis or config.freeform_basis
    order = config.max_poly_order if max_poly_order is None else max_poly_order

    wl_nm = baseline.wavelength_nm
    wl_um = wl_nm * 1e-3
    gates = baseline.gates
    w = config.weights

    # For 3M/4M/5M/Catadioptric, start directly from the unobscured layout; for 2M, walk homotopy from tilt=0
    start_tilt = float(config.off_axis_tilt_deg) if topo in ("3-Mirror", "4-Mirror", "5-Mirror", "Catadioptric") else 0.0
    params0 = get_default_params(
        topology=topo,
        basis=bas,
        max_poly_order=order,
        na_image=config.na_image,
        demagnification=config.demagnification,
        field_size_um=config.field_size_um,
        off_axis_tilt_deg=start_tilt,
    )
    _update_dynamic_norm_radii(params0, wavelength_nm=wl_nm)
    sys0 = build_off_axis_system(params0, wavelength_nm=wl_nm)
    init_eval = evaluate_optic(
        sys0,
        params0,
        wavelength_nm=wl_nm,
        field_grid_n=config.field_grid_n,
        num_rings=config.num_pupil_rings,
        gates=gates,
        config=config,
    )

    half_w_mm = (config.field_size_um * 1e-3) / 2.0
    # 6 unique X-symmetric points cover ALL 9 fields of the 3x3 wafer FOV (bilateral X-symmetry!)
    fast_fields_mm = [
        (0.0, 0.0),
        (0.0, -half_w_mm),
        (0.0, half_w_mm),
        (half_w_mm, 0.0),
        (half_w_mm, -half_w_mm),
        (half_w_mm, half_w_mm),
    ]
    # Use 5 hexapolar rings (91 rays/field) for Catadioptric to prevent Runge oscillation of Z16/Z25/Z36 between rings!
    opt_rings = 5 if topo == "Catadioptric" else 3
    n_opd_rays = 1 + 3 * opt_rings * (opt_rings + 1)
    inv_sqrt_rays = 1.0 / float(np.sqrt(n_opd_rays))
    # Per field: n_opd_rays signed OPD + 2 signed tel (L0, M0); per corner: 2 signed distortion (dx, dy); + 6 global
    n_res_len = len(fast_fields_mm) * (n_opd_rays + 2) + (len(fast_fields_mm) - 1) * 2 + 6
    iter_budget = max(10, int(config.max_iterations))
    total_evals = {"n": 0}
    history_rms: list[float] = [init_eval.max_rms_wfe_nm]

    def _run_trf_block(
        template_p: OpticalSystemParams,
        active_mode: str,
        trf_iters: int,
        lock_fold: bool = True,
        free_order_cap: int = 8,
        distortion_mult: float = 1.0,
    ) -> OpticalSystemParams:
        x_init, lb, ub, scales, base_idx, free_map = _pack_params(template_p, lock_fold_angles=lock_fold)
        if active_mode == "base":
            active_idx = base_idx
        elif active_mode == "free":
            active_idx = free_map.get(free_order_cap, [])
        else:
            active_idx = base_idx + free_map.get(free_order_cap, [])

        if not active_idx:
            return template_p

        sub_sc = scales[active_idx]
        u0 = x_init[active_idx] / sub_sc
        u_lb = lb[active_idx] / sub_sc
        u_ub = ub[active_idx] / sub_sc
        # In scipy.optimize.least_squares, max_nfev counts outer trial steps (NOT FD Jacobian evals),
        # so passing trf_iters directly runs trf_iters genuine trust-region iterations!
        max_nfev = max(3, int(trf_iters))

        best_local = {"score": float("inf"), "rms": float("inf"), "u": u0.copy()}

        def _res(u_vec: np.ndarray) -> np.ndarray:
            total_evals["n"] += 1
            full_x = x_init.copy()
            full_x[active_idx] = u_vec * sub_sc
            cand_p = _unpack_params(full_x, template_p, lock_fold_angles=lock_fold)
            cand_sys = build_off_axis_system(cand_p, wavelength_nm=wl_nm)
            max_f = float(cand_sys.fields.max_field) if cand_sys.fields.max_field > 0 else 1.0

            dmd_cs = cand_sys.surfaces[-1].geometry.cs
            rx_dmd = float(dmd_cs.rx)
            dmd_y_axis = np.array([0.0, np.cos(rx_dmd), np.sin(rx_dmd)], dtype=float)
            dmd_origin = np.array([float(dmd_cs.x), float(dmd_cs.y), float(dmd_cs.z)], dtype=float)

            res: list[float] = []
            rms_list: list[float] = []
            dmd_coords_um: list[tuple[float, float]] = []
            min_clr = 100.0

            for f_i, (wx_mm, wy_mm) in enumerate(fast_fields_mm):
                hx, hy = wx_mm / max_f, wy_mm / max_f
                try:
                    opd = wavefront.OPD(
                        cand_sys,
                        field=(hx, hy),
                        wavelength=wl_um,
                        num_rays=opt_rings,
                        strategy="centroid",
                    )
                    opd_data = opd.get_data((hx, hy), wl_um)
                    opd_arr = np.asarray(opd_data.opd, dtype=float)
                except Exception:
                    return np.full(n_res_len, 500.0, dtype=float)

                if opd_arr.size != n_opd_rays or not np.all(np.isfinite(opd_arr)):
                    return np.full(n_res_len, 500.0, dtype=float)

                # Remove Piston (Z1), X-Tilt (Z2), Y-Tilt (Z3) so wavefront tilt does not fight magnification!
                px_p = np.asarray(opd_data.pupil_x, dtype=float)
                py_p = np.asarray(opd_data.pupil_y, dtype=float)
                A_ptt = np.column_stack([np.ones_like(px_p), px_p, py_p])
                ptt_c, *_ = np.linalg.lstsq(A_ptt, opd_arr, rcond=None)
                opd_nm = (opd_arr - A_ptt @ ptt_c) * wl_nm
                rms_nm = float(np.sqrt(np.mean(opd_nm**2)))
                if not np.isfinite(rms_nm):
                    return np.full(n_res_len, 500.0, dtype=float)

                s_dmd = cand_sys.surfaces[-1]
                valid = np.isfinite(s_dmd.x) & np.isfinite(s_dmd.y) & np.isfinite(s_dmd.z)
                if np.sum(valid) < 5:
                    return np.full(n_res_len, 500.0, dtype=float)

                if f_i == 0:
                    min_clr = _fast_min_clearance(cand_sys, cand_p)

                # Signed chief-ray wafer telecentricity (L0, M0 -> deg)
                l0_deg = float(np.degrees(np.arcsin(np.clip(float(cand_sys.surfaces[0].L[0]), -1.0, 1.0))))
                m0_deg = float(np.degrees(np.arcsin(np.clip(float(cand_sys.surfaces[0].M[0]), -1.0, 1.0))))

                p_dmd = np.array([float(s_dmd.x[0]), float(s_dmd.y[0]), float(s_dmd.z[0])], dtype=float)
                rel = p_dmd - dmd_origin
                dmd_coords_um.append((float(rel[0]) * 1000.0, float(np.dot(rel, dmd_y_axis)) * 1000.0))

                rms_list.append(rms_nm)
                # Full signed per-ray OPD vector gives Gauss-Newton a full-rank linear Jacobian!
                # Weight corner fields 2.5x relative to axial (0,0) to drive Abbe Sine Condition correction.
                field_w = 1.0 if f_i == 0 else 2.5
                opd_scale = (w.wfe * field_w * inv_sqrt_rays) / gates.rms_wfe_max_nm
                res.extend((opd_nm * opd_scale).tolist())
                tel_scale = (w.telecentricity * 4.0) / gates.telecentricity_max_deg
                res.append(l0_deg * tel_scale)
                res.append(m0_deg * tel_scale)

            c_dmd = np.array(dmd_coords_um[0])
            w_t = np.array([(wx * 1000.0, wy * 1000.0) for wx, wy in fast_fields_mm[1:]])
            dmd_r = np.array(dmd_coords_um[1:]) - c_dmd
            dx_den = float(np.sum(w_t[:, 0] ** 2))
            dy_den = float(np.sum(w_t[:, 1] ** 2))
            sx_m = float(np.sum(w_t[:, 0] * dmd_r[:, 0])) / dx_den if dx_den > 1e-6 else 1.0
            sy_m = float(np.sum(w_t[:, 1] * dmd_r[:, 1])) / dy_den if dy_den > 1e-6 else 1.0
            actual_m = 0.5 * (abs(sx_m) + abs(sy_m))
            sign_x = 1.0 if sx_m >= 0 else -1.0
            sign_y = 1.0 if sy_m >= 0 else -1.0
            m_scale = max(1e-4, actual_m)

            # Signed nonlinear distortion residuals (dx_nm, dy_nm) per corner field
            dist_scale = (w.distortion * distortion_mult) / gates.distortion_max_nm
            for k_f in range(len(w_t)):
                wx_m = dmd_r[k_f, 0] / (sign_x * m_scale)
                wy_m = dmd_r[k_f, 1] / (sign_y * m_scale)
                res.append((wx_m - w_t[k_f, 0]) * 1000.0 * dist_scale)
                res.append((wy_m - w_t[k_f, 1]) * 1000.0 * dist_scale)

            # Strong magnification lock so M = 50.0x cannot drift while OPD is large
            res.append(w.magnification * 15.0 * ((actual_m - config.demagnification) / gates.magnification_tol))
            res.append(w.working_distance * 5.0 * max(0.0, gates.working_distance_min_mm + (0.5 if cand_p.lenses else 2.0) - cand_p.d_obj_mm))
            # True clearance hinge penalty (prevents beam piercing M1!)
            res.append(w.clearance * 5.0 * max(0.0, gates.min_clearance_mm + 1.0 - min_clr))
            # Lens manufacturability hinges (edge thickness >= 2.5 mm, clear diameter <= 62 mm)
            if cand_p.lenses:
                min_edge = 100.0
                max_diam = 0.0
                for (s_f, s_b), lens in zip(lens_surface_indices(cand_p), cand_p.lenses):
                    rf = float(np.nanmax(np.hypot(cand_sys.surfaces[s_f].x, cand_sys.surfaces[s_f].y)))
                    rb = float(np.nanmax(np.hypot(cand_sys.surfaces[s_b].x, cand_sys.surfaces[s_b].y)))
                    semi_ap = max(rf, rb) + 1.5
                    max_diam = max(max_diam, 2.0 * semi_ap)
                    c2 = lens.conic2 if lens.enable_back_asphere else 0.0
                    a4 = lens.a4_back if lens.enable_back_asphere else 0.0
                    a6 = lens.a6_back if lens.enable_back_asphere else 0.0
                    a8 = lens.a8_back if lens.enable_back_asphere else 0.0
                    min_edge = min(
                        min_edge,
                        compute_lens_edge_thickness_mm(
                            lens.r1_mm, lens.r2_mm, lens.thickness_mm, semi_ap,
                            conic2=c2, a4_back=a4, a6_back=a6, a8_back=a8,
                        ),
                    )
                res.append(80.0 * (max(0.0, 2.65 - min_edge) ** 2))
                res.append(8.0 * (max(0.0, max_diam - 62.0) ** 2))
            else:
                res.append(0.0)
                res.append(0.0)
            # Smooth freeform regularization (avoid non-differentiable sqrt(0) cusp at poly_coeffs=0!)
            cur_rms = max(rms_list)
            coeff_norm = sum(float(np.sum(m.poly_coeffs**2)) for m in cand_p.mirrors)
            if cand_p.lenses:
                reg_w = 0.05
            else:
                reg_w = 2.0 if cur_rms <= 50.0 else 0.10
            res.append(w.freeform_departure * reg_w * np.sqrt(coeff_norm + 1e-6))

            vec = np.asarray(res, dtype=float)
            score = float(np.dot(vec, vec))
            if score < best_local["score"]:
                best_local["score"] = score
                best_local["rms"] = cur_rms
                best_local["u"] = u_vec.copy()
                history_rms.append(cur_rms)
            return vec

        global _ACTIVE_RES_FN
        n_workers = min(10, os.cpu_count() or 1)
        use_parallel_jac = (
            n_workers >= 2
            and len(active_idx) >= 8
            and "fork" in mp.get_all_start_methods()
            and not mp.current_process().daemon
        )
        last_cache: dict[str, np.ndarray | None] = {"u": None, "f": None}

        def _res_cached(u_vec: np.ndarray) -> np.ndarray:
            f_val = _res(u_vec)
            last_cache["u"] = u_vec.copy()
            last_cache["f"] = f_val
            return f_val

        if use_parallel_jac:
            _ACTIVE_RES_FN = _res
            ctx = mp.get_context("fork")
            pool = ctx.Pool(processes=min(n_workers, len(active_idx)))

            def _parallel_jac(u_vec: np.ndarray) -> np.ndarray:
                if last_cache["u"] is not None and np.array_equal(u_vec, last_cache["u"]):
                    f0 = last_cache["f"]
                else:
                    f0 = _res_cached(u_vec)
                assert f0 is not None
                h_step = 1e-5
                n_p = len(u_vec)
                u_list: list[np.ndarray] = []
                h_list: list[float] = []
                for j in range(n_p):
                    hj = h_step * max(1.0, abs(float(u_vec[j])))
                    if u_vec[j] + hj > u_ub[j]:
                        hj = -hj
                    uj = u_vec.copy()
                    uj[j] += hj
                    u_list.append(uj)
                    h_list.append(hj)
                f_pert = pool.map(_eval_res_worker, u_list)
                total_evals["n"] += n_p
                J = np.empty((len(f0), n_p), dtype=float)
                for j in range(n_p):
                    J[:, j] = (f_pert[j] - f0) / h_list[j]
                return J

            try:
                sol = least_squares(
                    _res_cached,
                    u0,
                    jac=_parallel_jac,
                    bounds=(u_lb, u_ub),
                    method="trf",
                    max_nfev=max_nfev,
                    ftol=1e-6,
                    xtol=1e-6,
                    x_scale="jac",
                )
            finally:
                pool.close()
                pool.join()
                _ACTIVE_RES_FN = None
        else:
            sol = least_squares(
                _res,
                u0,
                bounds=(u_lb, u_ub),
                method="trf",
                max_nfev=max_nfev,
                ftol=1e-5,
                xtol=1e-5,
                diff_step=1e-5,
                x_scale="jac",
            )
        out_full = x_init.copy()
        best_u = best_local["u"] if best_local["score"] < float("inf") else sol.x
        out_full[active_idx] = best_u * sub_sc
        return _unpack_params(out_full, template_p, lock_fold_angles=lock_fold)

    # For 2-Mirror, walk homotopy from tilt=0; for 3M/4M, already unobscured at target Z/W-fold!
    target_tilt = float(config.off_axis_tilt_deg)
    has_free = bas != "Conic" and order > 0
    prog_orders = [o for o in (4, 6, 8) if (o == 4 or order >= o)] if has_free else []

    if topo in ("3-Mirror", "4-Mirror", "5-Mirror", "Catadioptric"):
        homotopy_fracs: tuple[float, ...] = ()
    else:
        homotopy_fracs = (0.25, 0.50, 0.75, 1.00) if target_tilt > 1.0 else (1.00,)

    total_stages = max(1, len(homotopy_fracs) + (1 if not homotopy_fracs else 0) + len(prog_orders))
    curr_p = copy.deepcopy(params0)
    stage_done = 0

    if not homotopy_fracs:
        # Stage 1: Base geometry lock (warm-seeded Catadioptric only needs a brief spherical lock before joint freeform + L4 asphere)
        s1_iters = max(6, min(10, iter_budget // 8)) if topo == "Catadioptric" else max(8, iter_budget // 5)
        curr_p = _run_trf_block(curr_p, active_mode="base", trf_iters=s1_iters, lock_fold=True)
        _update_dynamic_norm_radii(curr_p, wavelength_nm=wl_nm)
        stage_done += 1
        if progress_cb is not None:
            progress_cb(stage_done, total_stages, history_rms[-1])
    else:
        h_iters = max(4, iter_budget // max(4, len(homotopy_fracs) * 2))
        for frac in homotopy_fracs:
            cand = copy.deepcopy(curr_p)
            for m_idx, m in enumerate(cand.mirrors):
                sgn = 1.0 if (m_idx % 2 == 0) else -1.0
                m.fold_angle_deg = sgn * 2.0 * target_tilt * frac
            _update_dynamic_norm_radii(cand, wavelength_nm=wl_nm)
            curr_p = _run_trf_block(cand, active_mode="base", trf_iters=h_iters, lock_fold=True)
            _update_dynamic_norm_radii(curr_p, wavelength_nm=wl_nm)
            stage_done += 1
            if progress_cb is not None:
                progress_cb(stage_done, total_stages, history_rms[-1])

    # Progressive X-even freeform polish (Order 4 -> 6 -> 8): allocate majority of budget to final Order-8 polish
    # IMPORTANT: Do NOT call _update_dynamic_norm_radii after freeform coeffs become nonzero,
    # because changing norm_radius rescales all existing Zernike polynomials!
    rem_budget = max(18, iter_budget - (s1_iters if not homotopy_fracs else iter_budget // 4))
    stage_fracs = (0.20, 0.25, 0.55) if len(prog_orders) == 3 else tuple(1.0 / max(1, len(prog_orders)) for _ in prog_orders)
    for o_i, ord_cap in enumerate(prog_orders):
        polish_iters = max(6, int(round(rem_budget * stage_fracs[o_i])))
        d_mult = 1.2 if (o_i == len(prog_orders) - 1) else 1.0
        curr_p = _run_trf_block(
            curr_p,
            active_mode="joint",
            trf_iters=polish_iters,
            lock_fold=True,
            free_order_cap=ord_cap,
            distortion_mult=d_mult,
        )
        stage_done += 1
        if progress_cb is not None:
            progress_cb(stage_done, total_stages, history_rms[-1])

    final_sys = build_off_axis_system(curr_p, wavelength_nm=wl_nm)
    final_eval = evaluate_optic(
        final_sys,
        curr_p,
        wavelength_nm=wl_nm,
        field_grid_n=config.field_grid_n,
        num_rings=config.num_pupil_rings,
        gates=gates,
        config=config,
    )

    return OptimizationResult(
        params=curr_p,
        evaluation=final_eval,
        initial_evaluation=init_eval,
        history_rms_nm=history_rms,
        n_evaluations=total_evals["n"],
    )


def compare_topologies(
    config: Exp01OpticsConfig,
    baseline: SystemB2BaselineConfig | None = None,
    progress_cb: Callable[[int, int, float], None] | None = None,
) -> dict[TopologyType, OptimizationResult]:
    """Benchmark 2-Mirror vs 3-Mirror vs 4-Mirror vs Catadioptric side by side."""
    results: dict[TopologyType, OptimizationResult] = {}
    topos: tuple[TopologyType, ...] = ("2-Mirror", "3-Mirror", "4-Mirror", "Catadioptric")
    for idx, topo in enumerate(topos):
        def _cb(step: int, total: int, rms: float, t_idx: int = idx) -> None:
            if progress_cb is not None:
                overall_step = t_idx * total + step
                overall_total = len(topos) * total
                progress_cb(overall_step, overall_total, rms)

        results[topo] = optimize_topology(config, baseline=baseline, topology=topo, progress_cb=_cb)
    return results


def save_exp01_artifacts(
    opt_res: OptimizationResult,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Export exp01_best_prescription.json and exp01_zernike_pupil.npz for downstream experiments."""
    out_dir = output_dir or (get_project_root() / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)

    p = opt_res.params
    ev = opt_res.evaluation

    prescription = {
        "topology": p.topology,
        "basis": p.basis,
        "max_poly_order": p.max_poly_order,
        "trace_direction": "Wafer -> DMD (Reverse)",
        "wavelength_nm": ev.wavelength_nm,
        "na_image": p.na_image,
        "demagnification": p.demagnification,
        "field_size_um": p.field_size_um,
        "d_obj_mm": p.d_obj_mm,
        "dmd_tilt_deg": p.dmd_tilt_deg,
        "stop_mirror_index": p.stop_mirror_index,
        "lenses": [
            {
                "r1_mm": l.r1_mm,
                "r2_mm": l.r2_mm,
                "thickness_mm": l.thickness_mm,
                "air_after_mm": l.air_after_mm,
                "material_name": l.material_name,
                "enable_back_asphere": l.enable_back_asphere,
                "conic2": l.conic2,
                "a4_back": l.a4_back,
                "a6_back": l.a6_back,
                "a8_back": l.a8_back,
            }
            for l in p.lenses
        ],
        "mirrors": [
            {
                "radius_mm": m.radius_mm,
                "conic": m.conic,
                "distance_after_mm": m.distance_after_mm,
                "fold_angle_deg": m.fold_angle_deg,
                "norm_radius_mm": m.norm_radius_mm,
                "poly_coeffs": m.poly_coeffs.tolist(),
            }
            for m in p.mirrors
        ],
        "metrics": {
            "max_rms_wfe_nm": ev.max_rms_wfe_nm,
            "mean_rms_wfe_nm": ev.mean_rms_wfe_nm,
            "min_strehl": ev.min_strehl,
            "actual_na_image": ev.actual_na_image,
            "actual_demagnification": ev.actual_demagnification,
            "magnification_error": ev.magnification_error,
            "max_telecentricity_deg": ev.max_telecentricity_deg,
            "max_distortion_nm": ev.max_distortion_nm,
            "min_clearance_mm": ev.min_clearance_mm,
            "working_distance_mm": ev.working_distance_mm,
            "bounding_box_mm": ev.bounding_box_mm,
            "field_separation_pct": [round(m.field_separation_pct, 2) for m in ev.mirror_sags],
            "max_freeform_departure_um": ev.max_freeform_departure_um,
            "gate_statuses": ev.gate_statuses,
            "all_gates_pass": ev.all_gates_pass,
        },
    }

    if ev.catadioptric_audit is not None:
        ca = ev.catadioptric_audit
        prescription["catadioptric_audit"] = {
            "max_lens_diameter_mm": ca.max_lens_diameter_mm,
            "min_lens_edge_thickness_mm": ca.min_lens_edge_thickness_mm,
            "min_lens_center_thickness_mm": ca.min_lens_center_thickness_mm,
            "total_throughput_pct": ca.total_throughput_pct,
            "pure_4m_throughput_pct": ca.pure_4m_throughput_pct,
            "pure_5m_throughput_pct": ca.pure_5m_throughput_pct,
            "ghost_flare_pct": ca.ghost_flare_pct,
            "hene_632_8nm_focal_shift_mm": ca.hene_focal_shift_mm,
            "hene_632_8nm_rms_wfe_nm": ca.hene_rms_wfe_at_best_focus_nm,
            "hene_632_8nm_zernike_waves": ca.hene_zernike_waves.tolist(),
            "peak_lens_irradiance_mw_cm2": ca.peak_lens_irradiance_mw_cm2,
            "peak_lens_fluence_uj_cm2": ca.peak_lens_fluence_uj_cm2,
            "bridge_material": ca.bridge_material,
            "bridge_cte_ppm_per_k": ca.bridge_cte_ppm_per_k,
            "baseline_offset_mm": ca.baseline_offset_mm,
            "thermal_drift_nm": ca.thermal_drift_nm,
            "dpss_chromatic_shift_nm": ca.dpss_chromatic_shift_nm,
            "led_chromatic_shift_nm": ca.led_chromatic_shift_nm,
            "gate_statuses": ca.gate_statuses,
        }

    json_path = out_dir / "exp01_best_prescription.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(prescription, f, indent=2)

    field_coords_um = np.array([fr.wafer_target_um for fr in ev.field_results], dtype=float)
    zernike_coeffs_waves = np.array([fr.zernike_coeffs_waves for fr in ev.field_results], dtype=float)
    rms_wfe_nm = np.array([fr.rms_wfe_nm for fr in ev.field_results], dtype=float)

    npz_path = out_dir / "exp01_zernike_pupil.npz"
    np.savez(
        npz_path,
        field_coords_um=field_coords_um,
        zernike_coeffs_waves=zernike_coeffs_waves,
        rms_wfe_nm=rms_wfe_nm,
        wavelength_nm=np.array([ev.wavelength_nm], dtype=float),
        na_image=np.array([p.na_image], dtype=float),
        demagnification=np.array([p.demagnification], dtype=float),
    )
    return json_path, npz_path
