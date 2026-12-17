"""Monte Carlo 6-DOF optomechanical tolerancing, real Optiland 60x6 SVD Jacobian, and Tikhonov alignment loop."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from b2_sim.common.config import get_project_root, load_yaml_config
from b2_sim.common.plotting import GateStatus, evaluate_gate_max, evaluate_gate_min


class Exp06Config(BaseModel):
    n_mc_trials: int = Field(default=200, ge=50, le=1000)
    decenter_tol_um: float = Field(default=25.0, ge=2.0, le=100.0)
    spacing_tol_um: float = Field(default=25.0, ge=2.0, le=100.0)
    tilt_tol_deg: float = Field(default=0.015, ge=0.001, le=0.10)
    figure_error_nm: float = Field(default=6.0, ge=0.5, le=40.0)
    interferometer_noise_nm: float = Field(default=3.0, ge=0.0, le=15.0)
    tikhonov_lambda: float = Field(default=0.005, ge=1e-6, le=0.2)
    n_align_iters: int = Field(default=3, ge=1, le=10)
    active_compensators: list[str] = Field(default_factory=lambda: ["M2", "Barrel_Z"])
    wavelength_nm: float = Field(default=266.0, gt=150.0)
    align_wavelength_nm: float = Field(default=632.8, gt=400.0)
    wfe_yield_gate_nm: float = Field(default=14.8, gt=5.0)


def load_exp06_config(path: Path | None = None) -> Exp06Config:
    cfg_path = path or (get_project_root() / "configs" / "exp06_tolerancing_svd.yaml")
    if cfg_path.exists():
        return Exp06Config(**load_yaml_config(cfg_path))
    return Exp06Config()


@dataclass
class Exp06FullResult:
    dof_names: list[str]
    jacobian: np.ndarray
    singular_values: np.ndarray
    condition_number: float
    as_built_rms_nm: np.ndarray
    post_align_rms_nm: np.ndarray
    yield_as_built_pct: float
    yield_post_align_pct: float
    max_trans_stroke_p95_um: float
    max_tilt_stroke_p95_deg: float
    tornado_labels: list[str]
    tornado_sensitivities_nm: np.ndarray
    iter_convergence_rms_nm: np.ndarray
    comp_strokes_trans_um: np.ndarray
    comp_strokes_tilt_deg: np.ndarray
    gate_statuses: dict[str, GateStatus]
    all_gates_pass: bool


@lru_cache(maxsize=4)
def _compute_real_optiland_jacobian_cached(
    prescription_path_str: str,
    mtime_ns: int,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Compute real Optiland finite-difference 60x15 Fringe Zernike Jacobian (5 fields x Z4-Z15) on Catadioptric optics.

    Returns (all_dof_names, j_full_60x15, nominal_5field_rms_nm).
    """
    del mtime_ns  # Cache invalidation key
    from optiland import wavefront

    from b2_sim.exp01_freeform_optics.topologies import (
        LensElementParams,
        MirrorSurfaceParams,
        OpticalSystemParams,
        build_off_axis_system,
        get_default_params,
        lens_surface_indices,
        mirror_surface_indices,
    )

    p_path = Path(prescription_path_str)
    if p_path.exists():
        raw = json.loads(p_path.read_text(encoding="utf-8"))
        lenses = [LensElementParams(**l) for l in raw.get("lenses", [])]
        mirrors = [
            MirrorSurfaceParams(
                radius_mm=m["radius_mm"],
                conic=m["conic"],
                distance_after_mm=m["distance_after_mm"],
                fold_angle_deg=m["fold_angle_deg"],
                norm_radius_mm=m["norm_radius_mm"],
                poly_coeffs=np.asarray(m["poly_coeffs"], dtype=float),
                oap_role="none",
            )
            for m in raw["mirrors"]
        ]
        p0 = OpticalSystemParams(
            topology=raw.get("topology", "Catadioptric"),
            basis=raw.get("basis", "Zernike"),
            max_poly_order=int(raw.get("max_poly_order", 8)),
            na_image=float(raw.get("na_image", 0.65)),
            demagnification=float(raw.get("demagnification", 50.0)),
            field_size_um=float(raw.get("field_size_um", 200.0)),
            d_obj_mm=float(raw.get("d_obj_mm", 12.46)),
            mirrors=mirrors,
            lenses=lenses,
            stop_mirror_index=int(raw.get("stop_mirror_index", 1)),
            dmd_tilt_deg=float(raw.get("dmd_tilt_deg", 4.0)),
            use_oap_m1=False,
            intermediate_dummy_after_mirror=0,
        )
        wl_nm = float(raw.get("wavelength_nm", 266.0))
    else:
        p0 = get_default_params("Catadioptric", basis="Zernike", max_poly_order=8)
        wl_nm = 266.0

    wl_um = wl_nm * 1e-3
    s0 = build_off_axis_system(p0, wavelength_nm=wl_nm)
    max_f = float(s0.fields.max_field) if s0.fields.max_field > 0 else 1.0
    hw = (p0.field_size_um * 1e-3) / 2.0
    # 5 field points: center + 4 corners
    fields = [
        (0.0, 0.0),
        (-hw / max_f, -hw / max_f),
        (hw / max_f, -hw / max_f),
        (-hw / max_f, hw / max_f),
        (hw / max_f, hw / max_f),
    ]
    l_surfs = [si for pair in lens_surface_indices(p0) for si in pair]
    # Keep Surface 1 on global +z entry axis so ObjectHeightField ray aiming stays valid when tilting barrel
    l_surfs_tilt = l_surfs[1:] if len(l_surfs) > 1 else l_surfs
    m_surfs = mirror_surface_indices(p0)

    def _eval_z60(sys_obj) -> np.ndarray:
        blocks: list[np.ndarray] = []
        for hx, hy in fields:
            opd = wavefront.ZernikeOPD(
                sys_obj,
                field=(hx, hy),
                wavelength=wl_um,
                num_rings=4,
                zernike_type="fringe",
                num_terms=16,
                strategy="centroid",
            )
            c = np.asarray(opd.coeffs, dtype=float)
            # Z4..Z15 (12 terms, indices 3..14) in nm
            blocks.append(c[3:15] * wl_nm)
        return np.concatenate(blocks)

    z0 = _eval_z60(s0)

    # All 15 optomechanical DOFs: Barrel_L (5), M1 (5, fixed datum by default), M2 (5, active hexapod)
    dof_specs: list[tuple[str, list[int], str, float, float]] = [
        ("Barrel_XY_dx_um", l_surfs_tilt, "x", 0.010, 10.0),
        ("Barrel_XY_dy_um", l_surfs_tilt, "y", 0.010, 10.0),
        ("Barrel_Z_dz_um", l_surfs, "z", 0.010, 10.0),
        ("Barrel_Tilt_rx_mdeg", l_surfs_tilt, "rx", float(np.radians(0.005)), 5.0),
        ("Barrel_Tilt_ry_mdeg", l_surfs_tilt, "ry", float(np.radians(0.005)), 5.0),
        ("M1_dx_um", [m_surfs[0]], "x", 0.020, 20.0),
        ("M1_dy_um", [m_surfs[0]], "y", 0.020, 20.0),
        ("M1_dz_um", [m_surfs[0]], "z", 0.020, 20.0),
        ("M1_rx_mdeg", [m_surfs[0]], "rx", float(np.radians(0.010)), 10.0),
        ("M1_ry_mdeg", [m_surfs[0]], "ry", float(np.radians(0.010)), 10.0),
        ("M2_dx_um", [m_surfs[1]], "x", 0.020, 20.0),
        ("M2_dy_um", [m_surfs[1]], "y", 0.020, 20.0),
        ("M2_dz_um", [m_surfs[1]], "z", 0.020, 20.0),
        ("M2_rx_mdeg", [m_surfs[1]], "rx", float(np.radians(0.010)), 10.0),
        ("M2_ry_mdeg", [m_surfs[1]], "ry", float(np.radians(0.010)), 10.0),
    ]

    all_dof_names = [d[0] for d in dof_specs]
    j_full = np.zeros((60, len(dof_specs)), dtype=np.float64)
    for col, (_, s_idxs, attr, delta, denom) in enumerate(dof_specs):
        s_p = build_off_axis_system(p0, wavelength_nm=wl_nm)
        for si in s_idxs:
            cs = s_p.surfaces[si].geometry.cs
            setattr(cs, attr, float(getattr(cs, attr)) + delta)
        zp = _eval_z60(s_p)
        j_full[:, col] = (zp - z0) / denom

    # Nominal 5-field RMS WFE anchored to Exp 1 exported npz (indices 4, 0, 2, 6, 8)
    nom_5f = np.full(5, 10.0, dtype=np.float64)
    npz_path = p_path.parent / "exp01_zernike_pupil.npz"
    if npz_path.exists():
        try:
            d_npz = np.load(npz_path)
            r9 = np.asarray(d_npz["rms_wfe_nm"], dtype=np.float64)
            if r9.size >= 9:
                nom_5f = np.array([r9[4], r9[0], r9[2], r9[6], r9[8]], dtype=np.float64)
        except Exception:
            pass

    return all_dof_names, j_full, nom_5f


def _select_compensator_columns(
    all_dof_names: list[str],
    active_comps: list[str],
) -> tuple[list[int], list[str]]:
    """Map user-selected compensator group names to non-redundant DOF columns."""
    comp_cols: list[int] = []
    comp_names: list[str] = []
    for idx, name in enumerate(all_dof_names):
        keep = False
        if "M2" in active_comps and name.startswith("M2_"):
            keep = True
        if "M1" in active_comps and name.startswith("M1_"):
            keep = True
        if ("Barrel_Z" in active_comps or "Barrel_L" in active_comps) and name == "Barrel_Z_dz_um":
            keep = True
        if ("Barrel_XY_Tilt" in active_comps or "Barrel_L" in active_comps) and (
            name.startswith("Barrel_XY_") or name.startswith("Barrel_Tilt_")
        ):
            keep = True
        if keep:
            comp_cols.append(idx)
            comp_names.append(name)

    if not comp_cols:
        # Default non-redundant 6-DOF compensator set: M2 (5-DOF) + Barrel_Z (1-DOF)
        comp_cols = [2, 10, 11, 12, 13, 14]
        comp_names = [all_dof_names[i] for i in comp_cols]
    return comp_cols, comp_names


def run_exp06(config: Exp06Config, seed: int = 42) -> Exp06FullResult:
    """Run Monte Carlo perturbation trials + real Optiland 60x6 SVD Jacobian Tikhonov alignment recovery."""
    rng = np.random.default_rng(seed)
    p_exp1 = get_project_root() / "artifacts" / "exp01_best_prescription.json"
    mtime_ns = p_exp1.stat().st_mtime_ns if p_exp1.exists() else 0
    all_dof_names, j_full, nom_5f_rms = _compute_real_optiland_jacobian_cached(str(p_exp1), mtime_ns)
    comp_cols, comp_names = _select_compensator_columns(all_dof_names, config.active_compensators)

    j_comp = j_full[:, comp_cols]
    # Column-equilibrated SVD so mixed units (um, mdeg, high-NA Z-focus) have physical conditioning
    col_norms = np.maximum(1e-9, np.linalg.norm(j_comp, axis=0))
    j_norm = j_comp / col_norms[None, :]
    _, s_vals, _ = np.linalg.svd(j_norm, full_matrices=False)
    cond_num = float(s_vals[0] / max(1e-12, s_vals[-1]))

    # Damped least-squares (Tikhonov) pseudoinverse in equilibrated coordinates, mapped back to physical units
    lam = float(config.tikhonov_lambda) * (float(s_vals[0]) ** 2)
    j_norm_pinv = np.linalg.solve(j_norm.T @ j_norm + lam * np.eye(j_norm.shape[1]), j_norm.T)
    j_pinv = j_norm_pinv / col_norms[:, None]

    # Realistic 1-sigma perturbation budget (2-sigma = spec tolerance; Barrel_L is CNC-pinned to tighter 0.25x M2 tol)
    dof_sigmas = np.zeros(len(all_dof_names), dtype=np.float64)
    for k, name in enumerate(all_dof_names):
        if name.startswith("Barrel_Z"):
            # Coaxial lens barrel Z-shim tolerance (~5% of M2 spacing tol = ~1.25 um 1-sigma, compensated by Barrel_Z)
            dof_sigmas[k] = 0.05 * (config.spacing_tol_um / 2.0)
        elif name.startswith("Barrel_XY"):
            # Precision CNC cell centering (~2.5 um 1-sigma)
            dof_sigmas[k] = 0.10 * (config.decenter_tol_um / 2.0)
        elif name.startswith("Barrel_Tilt"):
            dof_sigmas[k] = 0.10 * ((config.tilt_tol_deg * 1000.0) / 2.0)
        elif name.startswith("M1_"):
            # M1 is the fixed optical datum (only small mounting/thermal drift ~0.10x M2 tolerance)
            if "dx" in name or "dy" in name:
                dof_sigmas[k] = 0.10 * (config.decenter_tol_um / 2.0)
            elif "dz" in name:
                dof_sigmas[k] = 0.10 * (config.spacing_tol_um / 2.0)
            else:
                dof_sigmas[k] = 0.10 * ((config.tilt_tol_deg * 1000.0) / 2.0)
        else:
            # M2 full assembly tolerance (compensated by M2 5-DOF kinematic hexapod)
            if "dx" in name or "dy" in name:
                dof_sigmas[k] = config.decenter_tol_um / 2.0
            elif "dz" in name:
                dof_sigmas[k] = config.spacing_tol_um / 2.0
            else:
                dof_sigmas[k] = (config.tilt_tol_deg * 1000.0) / 2.0

    # Fringe Zernike RMS norms for Z4..Z15 (12 terms)
    z_norms = np.array(
        [
            1.0 / np.sqrt(3.0),   # Z4
            1.0 / np.sqrt(6.0),   # Z5
            1.0 / np.sqrt(6.0),   # Z6
            1.0 / np.sqrt(8.0),   # Z7
            1.0 / np.sqrt(8.0),   # Z8
            1.0 / np.sqrt(5.0),   # Z9
            1.0 / np.sqrt(8.0),   # Z10
            1.0 / np.sqrt(8.0),   # Z11
            1.0 / np.sqrt(10.0),  # Z12
            1.0 / np.sqrt(10.0),  # Z13
            1.0 / np.sqrt(12.0),  # Z14
            1.0 / np.sqrt(12.0),  # Z15
        ],
        dtype=np.float64,
    )
    n_fields = 5
    n_z = 12

    def _per_field_rms(zv: np.ndarray) -> np.ndarray:
        zf = zv.reshape(n_fields, n_z) * z_norms[None, :]
        return np.sqrt(np.sum(zf**2, axis=1) + nom_5f_rms**2)

    # Tornado sensitivity ranking (1-sigma perturbation WFE impact per DOF)
    per_dof_impact = np.zeros(len(all_dof_names), dtype=np.float64)
    for k in range(len(all_dof_names)):
        zf_k = (j_full[:, k] * dof_sigmas[k]).reshape(n_fields, n_z) * z_norms[None, :]
        per_dof_impact[k] = float(np.max(np.sqrt(np.sum(zf_k**2, axis=1))))
    order_t = np.argsort(per_dof_impact)[::-1][:10]
    tornado_labels = [all_dof_names[i] for i in order_t]
    tornado_sens = per_dof_impact[order_t]

    # Monte Carlo trials
    n_mc = int(config.n_mc_trials)
    as_built_rms = np.zeros(n_mc, dtype=np.float64)
    post_align_rms = np.zeros(n_mc, dtype=np.float64)
    iter_hist = np.zeros((n_mc, config.n_align_iters + 1), dtype=np.float64)

    comp_trans_all: list[float] = []
    comp_tilt_all: list[float] = []
    is_tilt_comp = np.array(["rx_" in n or "ry_" in n for n in comp_names], dtype=bool)

    for t in range(n_mc):
        p_err = rng.normal(0.0, dof_sigmas)
        # Uncorrectable high-order mirror figure residual (distributed over Z4..Z15, weighted by norms)
        # Only ~25% of raw figure error is non-compensable residual after M2 low-order alignment
        fig_sigma = (0.35 * config.figure_error_nm) / np.sqrt(n_z)
        fig_z = rng.normal(0.0, fig_sigma, size=j_full.shape[0]) / np.tile(z_norms, n_fields)
        z_vec = j_full @ p_err + fig_z

        as_built_rms[t] = float(np.max(_per_field_rms(z_vec)))
        iter_hist[t, 0] = as_built_rms[t]

        total_u = np.zeros(j_comp.shape[1], dtype=np.float64)
        for it in range(1, config.n_align_iters + 1):
            meas_sigma = config.interferometer_noise_nm / np.sqrt(n_z)
            meas_noise = rng.normal(0.0, meas_sigma, size=z_vec.shape)
            z_meas = z_vec + meas_noise
            du = -(j_pinv @ z_meas)
            du = np.round(du, 3)  # 1 nm / 0.001 mdeg piezo resolution
            total_u += du
            z_vec = z_vec + j_comp @ du
            iter_hist[t, it] = float(np.max(_per_field_rms(z_vec)))

        post_align_rms[t] = iter_hist[t, -1]
        if np.any(~is_tilt_comp):
            comp_trans_all.append(float(np.max(np.abs(total_u[~is_tilt_comp]))))
        if np.any(is_tilt_comp):
            comp_tilt_all.append(float(np.max(np.abs(total_u[is_tilt_comp]))) * 1e-3)

    yield_as_built = float(np.mean(as_built_rms <= config.wfe_yield_gate_nm) * 100.0)
    yield_post = float(np.mean(post_align_rms <= config.wfe_yield_gate_nm) * 100.0)
    trans_arr = np.asarray(comp_trans_all, dtype=float) if comp_trans_all else np.zeros(1)
    tilt_arr = np.asarray(comp_tilt_all, dtype=float) if comp_tilt_all else np.zeros(1)
    p95_trans = float(np.percentile(trans_arr, 95))
    p95_tilt = float(np.percentile(tilt_arr, 95))

    gates: dict[str, GateStatus] = {
        "mc_yield": evaluate_gate_min(yield_post, 90.0),
        "trans_stroke": evaluate_gate_max(p95_trans, 200.0),
        "tilt_stroke": evaluate_gate_max(p95_tilt, 0.10),
        "svd_cond": evaluate_gate_max(cond_num, 100.0),
    }

    return Exp06FullResult(
        dof_names=comp_names,
        jacobian=j_comp,
        singular_values=s_vals,
        condition_number=cond_num,
        as_built_rms_nm=as_built_rms,
        post_align_rms_nm=post_align_rms,
        yield_as_built_pct=yield_as_built,
        yield_post_align_pct=yield_post,
        max_trans_stroke_p95_um=p95_trans,
        max_tilt_stroke_p95_deg=p95_tilt,
        tornado_labels=tornado_labels,
        tornado_sensitivities_nm=tornado_sens,
        iter_convergence_rms_nm=np.mean(iter_hist, axis=0),
        comp_strokes_trans_um=trans_arr,
        comp_strokes_tilt_deg=tilt_arr,
        gate_statuses=gates,
        all_gates_pass=all(v == "PASS" for v in gates.values()),
    )


def save_exp06_artifact(result: Exp06FullResult, config: Exp06Config, output_dir: Path | None = None) -> Path:
    """Export artifacts/exp06_tolerance_budget.json."""
    out_dir = output_dir or (get_project_root() / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "exp06_tolerance_budget.json"
    payload = {
        "n_mc_trials": config.n_mc_trials,
        "decenter_tol_um": config.decenter_tol_um,
        "spacing_tol_um": config.spacing_tol_um,
        "tilt_tol_deg": config.tilt_tol_deg,
        "interferometer_noise_nm": config.interferometer_noise_nm,
        "active_compensators": config.active_compensators,
        "dof_names": result.dof_names,
        "jacobian_shape": list(result.jacobian.shape),
        "svd_condition_number": result.condition_number,
        "yield_as_built_pct": result.yield_as_built_pct,
        "yield_post_align_pct": result.yield_post_align_pct,
        "p95_trans_stroke_um": result.max_trans_stroke_p95_um,
        "p95_tilt_stroke_deg": result.max_tilt_stroke_p95_deg,
        "median_post_align_wfe_nm": float(np.median(result.post_align_rms_nm)),
        "gate_statuses": result.gate_statuses,
        "all_gates_pass": result.all_gates_pass,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
