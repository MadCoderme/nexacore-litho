"""Part 8B: Full Multi-Layer Layer-1-to-Layer-2 Overlay Error Budget (10,000-trial MC + RSS)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from b2_sim.common.config import get_project_root
from b2_sim.common.plotting import GateStatus, evaluate_gate_max
from b2_sim.exp01_freeform_optics.catadioptric_audit import BRIDGE_CTE_PPM_PER_K
from b2_sim.exp08_barc_overlay.barc_tmm import Exp08Config


@dataclass
class OverlayBudgetResult:
    contributor_names: list[str]
    contributor_1s_nm: np.ndarray
    variance_pct: np.ndarray
    rss_1s_nm: float
    rss_3s_nm: float
    mc_3s_x_nm: float
    mc_3s_y_nm: float
    mc_p997_radial_nm: float
    dominant_contributor: str
    node_compatibility: str
    die_x_mm: np.ndarray
    die_y_mm: np.ndarray
    vec_dx_nm: np.ndarray
    vec_dy_nm: np.ndarray
    gate_statuses: dict[str, GateStatus]
    all_gates_pass: bool


def _load_chained_overlay_priors() -> tuple[float | None, float | None]:
    """Read raw distortion (nm) from Exp 1 artifact if present."""
    p1 = get_project_root() / "artifacts" / "exp01_best_prescription.json"
    dist_nm = None
    drift_nm = None
    if p1.exists():
        try:
            d = json.loads(p1.read_text(encoding="utf-8"))
            dist_nm = float(d.get("metrics", {}).get("max_distortion_nm", 7.48))
            drift_nm = float(d.get("catadioptric_audit", {}).get("thermal_drift_nm", 4.20))
        except Exception:
            pass
    return dist_nm, drift_nm


def run_overlay_budget_8b(config: Exp08Config, seed: int = 42) -> OverlayBudgetResult:
    """Run 10,000-trial Monte Carlo + RSS multi-layer overlay error budget & 50 mm wafer vector map."""
    rng = np.random.default_rng(seed)

    # 1. Option-C 532 nm alignment camera centroid noise
    s_align = float(config.align_centroid_1s_nm)

    # 2. Option-C Invar-36 / Zerodur metrology bridge thermal drift (peak -> uniform-to-1s ~ peak / sqrt(3))
    cte_ppm = float(BRIDGE_CTE_PPM_PER_K.get(config.bridge_material, 1.2))
    drift_peak_nm = cte_ppm * float(config.bridge_baseline_mm) * float(config.delta_t_k) * 1.0  # ppm * mm * K = nm
    s_bridge = drift_peak_nm / np.sqrt(3.0)

    # 3. Stage Abbe Error: h_Abbe (mm) * theta_stage (urad) -> nm
    s_abbe = float(config.abbe_height_mm) * float(config.stage_yaw_pitch_urad)

    # 4. Optical nonlinear grid distortion residual (post software calibration)
    s_dist = float(config.distortion_cal_residual_1s_nm)

    # 5. Linear encoder & fine piezo tracking jitter
    s_track = float(config.stage_tracking_1s_nm)

    # 6. Silicon wafer thermal expansion (2.6 ppm/K * R_die * dT / sqrt(3)) + chucking runout
    si_exp_peak_nm = 2.6 * float(config.wafer_radius_mm) * float(config.delta_t_k)
    s_wafer_chuck = float(np.hypot(si_exp_peak_nm / np.sqrt(3.0), float(config.chuck_runout_1s_nm)))

    # 7. Option-C stage fiducial baseline calibration repeatability
    s_fiducial = float(config.fiducial_cal_1s_nm)

    names = [
        "Option-C 532 nm Align Camera",
        f"Option-C {config.bridge_material} Thermal Drift",
        f"Stage Abbe Error (h={config.abbe_height_mm:.0f} mm)",
        "Optical Distortion Residual",
        "Encoder & Piezo Tracking",
        "Wafer CTE & Chuck Runout",
        "Option-C Fiducial Calibration",
    ]
    sigmas = np.array([s_align, s_bridge, s_abbe, s_dist, s_track, s_wafer_chuck, s_fiducial], dtype=np.float64)
    variances = sigmas**2
    tot_var = max(1e-12, float(np.sum(variances)))
    var_pct = 100.0 * variances / tot_var
    rss_1s = float(np.sqrt(tot_var))
    rss_3s = 3.0 * rss_1s

    # 10,000-trial 2D Monte Carlo (Layer 1 -> Layer 2 overlay in X and Y)
    n_mc = int(config.n_mc_trials)
    err_x = np.zeros(n_mc, dtype=np.float64)
    err_y = np.zeros(n_mc, dtype=np.float64)
    for k, sig in enumerate(sigmas):
        if k == 1:
            # Bridge thermal drift is uniform in [-peak, +peak] along Y baseline + small X coupling
            err_y += rng.uniform(-drift_peak_nm, drift_peak_nm, size=n_mc)
            err_x += rng.normal(0.0, 0.35 * sig, size=n_mc)
        else:
            err_x += rng.normal(0.0, sig, size=n_mc)
            err_y += rng.normal(0.0, sig, size=n_mc)

    mc_3s_x = float(3.0 * np.std(err_x))
    mc_3s_y = float(3.0 * np.std(err_y))
    mc_3s_worst = max(mc_3s_x, mc_3s_y)
    mc_p997_rad = float(np.percentile(np.hypot(err_x, err_y), 99.7))

    dom_idx = int(np.argmax(variances))
    dominant = names[dom_idx]

    if mc_3s_worst <= float(config.overlay_gate_130nm_3s_nm):
        node_compat = "130 nm CMOS Ready (<30 nm 3σ)"
    elif mc_3s_worst <= float(config.overlay_gate_180nm_3s_nm):
        node_compat = "180 nm CMOS Ready (<45 nm 3σ)"
    else:
        node_compat = "Exceeds 180 nm Spec (>45 nm 3σ)"

    # Simulated 50 mm wafer die-grid overlay quiver map (7x7 grid masked to R <= 25 mm)
    ax_mm = np.linspace(-22.0, 22.0, 7)
    gx, gy = np.meshgrid(ax_mm, ax_mm)
    in_wafer = np.hypot(gx, gy) <= 24.5
    die_x = gx[in_wafer]
    die_y = gy[in_wafer]
    n_dies = die_x.size
    # Systematic radial wafer thermal expansion + slight stage yaw + random per-die alignment/tracking noise
    sys_dx = (2.6 * float(config.delta_t_k)) * die_x - (float(config.stage_yaw_pitch_urad) * 0.5) * die_y
    sys_dy = (2.6 * float(config.delta_t_k)) * die_y + (float(config.stage_yaw_pitch_urad) * 0.5) * die_x + 0.5 * drift_peak_nm
    rand_sig = float(np.sqrt(s_align**2 + s_dist**2 + s_track**2 + s_abbe**2))
    vec_dx = sys_dx + rng.normal(0.0, rand_sig, size=n_dies)
    vec_dy = sys_dy + rng.normal(0.0, rand_sig, size=n_dies)

    gates: dict[str, GateStatus] = {
        "overlay_130nm": evaluate_gate_max(mc_3s_worst, float(config.overlay_gate_130nm_3s_nm)),
        "overlay_180nm": evaluate_gate_max(mc_3s_worst, float(config.overlay_gate_180nm_3s_nm)),
    }

    return OverlayBudgetResult(
        contributor_names=names,
        contributor_1s_nm=sigmas,
        variance_pct=var_pct,
        rss_1s_nm=rss_1s,
        rss_3s_nm=rss_3s,
        mc_3s_x_nm=mc_3s_x,
        mc_3s_y_nm=mc_3s_y,
        mc_p997_radial_nm=mc_p997_rad,
        dominant_contributor=dominant,
        node_compatibility=node_compat,
        die_x_mm=die_x,
        die_y_mm=die_y,
        vec_dx_nm=vec_dx,
        vec_dy_nm=vec_dy,
        gate_statuses=gates,
        all_gates_pass=gates["overlay_130nm"] == "PASS",
    )


def save_exp08_overlay_artifact(result: OverlayBudgetResult, config: Exp08Config, output_dir: Path | None = None) -> Path:
    out_dir = output_dir or (get_project_root() / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "exp08_overlay_budget.json"
    payload = {
        "n_mc_trials": config.n_mc_trials,
        "bridge_material": config.bridge_material,
        "abbe_height_mm": config.abbe_height_mm,
        "stage_yaw_pitch_urad": config.stage_yaw_pitch_urad,
        "rss_3s_nm": result.rss_3s_nm,
        "mc_3s_x_nm": result.mc_3s_x_nm,
        "mc_3s_y_nm": result.mc_3s_y_nm,
        "mc_p997_radial_nm": result.mc_p997_radial_nm,
        "dominant_contributor": result.dominant_contributor,
        "node_compatibility": result.node_compatibility,
        "contributors": [
            {"name": n, "sigma_1s_nm": float(s), "variance_pct": float(v)}
            for n, s, v in zip(result.contributor_names, result.contributor_1s_nm, result.variance_pct)
        ],
        "gate_statuses": result.gate_statuses,
        "all_gates_pass": result.all_gates_pass,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
