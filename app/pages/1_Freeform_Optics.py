"""Experiment 1: Mirror-Count & Off-Axis Freeform Optical Feasibility."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from b2_sim.common.config import (
    Exp01OpticsConfig,
    Exp01WeightsConfig,
    get_project_root,
    load_exp01_config,
    load_system_baseline,
    save_yaml_config,
)
from b2_sim.common.machine_profiles import safe_set_page_config
from b2_sim.common.plotting import gate_badge_html
from b2_sim.exp01_freeform_optics import (
    OptimizationResult,
    build_off_axis_system,
    compare_topologies,
    evaluate_optic,
    get_default_params,
    optimize_topology,
    save_exp01_artifacts,
)

safe_set_page_config(
    page_title="Exp 1: Freeform Optics",
    page_icon="🪞",
    layout="wide",
)

st.title("Experiment 1: Catadioptric vs. All-Reflective Off-Axis Optical Feasibility")
st.caption(
    "Architecture B2-Catadioptric (coaxial spherical Corning 7980 UV fused-silica front group + gentle-fold unobscured mirror relay "
    "+ Option C Invar-36 off-axis metrology bridge) benchmarked against 2M/3M/4M all-reflective relays at λ = 266.0 nm."
)

baseline = load_system_baseline()
default_cfg = load_exp01_config()


def _fringe_zernike_opd_grid(coeffs_waves: np.ndarray, grid_n: int = 65) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct 2D pupil OPD map (waves) from the first 9+ Fringe Zernike terms for visualization."""
    xs = np.linspace(-1.0, 1.0, grid_n)
    ys = np.linspace(-1.0, 1.0, grid_n)
    xx, yy = np.meshgrid(xs, ys)
    rho2 = xx**2 + yy**2
    rho = np.sqrt(rho2)
    theta = np.arctan2(yy, xx)
    mask = rho <= 1.0

    # Fringe Zernike basis (first 16 terms: Z1..Z16 -> indices 0..15)
    c = np.zeros(37, dtype=float)
    n_in = min(len(coeffs_waves), 37)
    c[:n_in] = coeffs_waves[:n_in]

    opd = np.full_like(xx, np.nan, dtype=float)
    r = rho[mask]
    r2 = rho2[mask]
    th = theta[mask]

    # Exclude piston (0) & tilt (1,2) so higher-order wavefront error is clearly visible
    val = (
        c[3] * (2 * r2 - 1)
        + c[4] * r2 * np.cos(2 * th)
        + c[5] * r2 * np.sin(2 * th)
        + c[6] * (3 * r2 - 2) * r * np.cos(th)
        + c[7] * (3 * r2 - 2) * r * np.sin(th)
        + c[8] * (6 * r2**2 - 6 * r2 + 1)
        + c[9] * (r**3) * np.cos(3 * th)
        + c[10] * (r**3) * np.sin(3 * th)
        + c[11] * (4 * r2 - 3) * r2 * np.cos(2 * th)
        + c[12] * (4 * r2 - 3) * r2 * np.sin(2 * th)
        + c[13] * (10 * r2**2 - 12 * r2 + 3) * r * np.cos(th)
        + c[14] * (10 * r2**2 - 12 * r2 + 3) * r * np.sin(th)
        + c[15] * (20 * r2**3 - 30 * r2**2 + 12 * r2 - 1)
    )
    opd[mask] = val
    return xs, ys, opd


# ---------------- Sidebar Controls ----------------
with st.sidebar:
    st.header("Exp 1 Optical Parameters")

    if st.button("Reset to B2 Baseline", width="stretch"):
        for k in list(st.session_state.keys()):
            if k.startswith("exp01_"):
                del st.session_state[k]
        st.rerun()

    mode = st.selectbox(
        "Topology Mode",
        options=["Catadioptric", "2-Mirror", "3-Mirror", "4-Mirror", "Side-by-Side Comparison"],
        index=0,
        key="exp01_mode",
    )
    basis = st.selectbox(
        "Freeform Surface Basis",
        options=["Zernike", "Chebyshev", "Conic"],
        index=["Zernike", "Chebyshev", "Conic"].index(default_cfg.freeform_basis),
        key="exp01_basis",
    )
    max_order = st.slider("Max Polynomial Order", 0, 15, int(default_cfg.max_poly_order), key="exp01_order")
    na_image = st.slider("Target Image NA", 0.45, 0.75, float(default_cfg.na_image), 0.01, key="exp01_na")
    demag = st.slider("Demagnification M (×)", 30.0, 80.0, float(default_cfg.demagnification), 1.0, key="exp01_m")
    field_size_um = st.slider("Wafer Field Size (µm)", 100.0, 350.0, float(default_cfg.field_size_um), 10.0, key="exp01_fov")
    tilt_deg = st.slider("Off-Axis Fold Angle (°)", 6.0, 25.0, float(default_cfg.off_axis_tilt_deg), 0.5, key="exp01_tilt")
    max_iters = st.slider("Trust-Region Iteration Budget", 20, 200, int(default_cfg.max_iterations), 10, key="exp01_iters")

    with st.expander("Catadioptric & Option-C Metrology Controls", expanded=True):
        ar_pct = st.slider("AR Coating Reflectivity / Surface (%)", 0.10, 4.00, float(default_cfg.ar_coating_reflectivity_pct), 0.05, key="exp01_ar")
        laser_bw_nm = st.slider("Laser Bandwidth Δλ (nm)", 0.001, 15.0, float(default_cfg.laser_bandwidth_nm), 0.005, format="%.3f", key="exp01_bw")
        laser_rep_khz = st.slider("DPSS Rep Rate (kHz)", 10.0, 200.0, float(default_cfg.laser_rep_rate_khz), 5.0, key="exp01_rep")
        bridge_mat = st.selectbox(
            "Off-Axis Metrology Bridge Material",
            options=["Invar-36", "Zerodur", "Titanium", "Aluminum"],
            index=["Invar-36", "Zerodur", "Titanium", "Aluminum"].index(default_cfg.bridge_material),
            key="exp01_bridge",
        )
        baseline_mm = st.slider("Option-C Baseline Offset B (mm)", 25.0, 60.0, float(default_cfg.baseline_offset_mm), 1.0, key="exp01_base")
        thermal_k = st.slider("Enclosure Thermal Stability ΔT (K)", 0.02, 1.00, float(default_cfg.thermal_stability_k), 0.02, key="exp01_dt")

    with st.expander("Merit Function Weights"):
        w_wfe = st.slider("WFE Weight", 0.1, 5.0, float(default_cfg.weights.wfe), 0.1, key="exp01_wwfe")
        w_tel = st.slider("Telecentricity Weight", 0.1, 5.0, float(default_cfg.weights.telecentricity), 0.1, key="exp01_wtel")
        w_dist = st.slider("Distortion Weight", 0.1, 5.0, float(default_cfg.weights.distortion), 0.1, key="exp01_wdist")
        w_clr = st.slider("Clearance Weight", 0.5, 10.0, float(default_cfg.weights.clearance), 0.5, key="exp01_wclr")
        w_wd = st.slider("Working Distance Weight", 0.5, 10.0, float(default_cfg.weights.working_distance), 0.5, key="exp01_wwd")
        w_dep = st.slider("Freeform Departure Weight", 0.0, 2.0, float(default_cfg.weights.freeform_departure), 0.05, key="exp01_wdep")

    run_opt = st.button("Run Optimization", type="primary", width="stretch")

    topo_for_cfg = "Catadioptric" if mode == "Side-by-Side Comparison" else mode
    current_cfg = Exp01OpticsConfig(
        topology=topo_for_cfg,  # type: ignore[arg-type]
        freeform_basis=basis,  # type: ignore[arg-type]
        max_poly_order=max_order,
        na_image=na_image,
        demagnification=demag,
        field_size_um=field_size_um,
        field_grid_n=3,
        max_iterations=max_iters,
        num_pupil_rings=6,
        off_axis_tilt_deg=tilt_deg,
        ar_coating_reflectivity_pct=ar_pct,
        laser_bandwidth_nm=laser_bw_nm,
        laser_rep_rate_khz=laser_rep_khz,
        bridge_material=bridge_mat,  # type: ignore[arg-type]
        baseline_offset_mm=baseline_mm,
        thermal_stability_k=thermal_k,
        weights=Exp01WeightsConfig(
            wfe=w_wfe,
            telecentricity=w_tel,
            distortion=w_dist,
            clearance=w_clr,
            working_distance=w_wd,
            freeform_departure=w_dep,
            magnification=default_cfg.weights.magnification,
        ),
    )

    if st.button("Export Config YAML", width="stretch"):
        cfg_out = get_project_root() / "configs" / "exp01_optics.yaml"
        save_yaml_config(current_cfg.model_dump(), cfg_out)
        st.success(f"Saved {cfg_out.name}")


# ---------------- Execution ----------------
if run_opt or "exp01_result" not in st.session_state:
    progress_bar = st.progress(0.0, text="Initializing optical ray-trace optimization...")

    def _on_progress(step: int, total: int, best_rms: float) -> None:
        frac = min(1.0, max(0.0, step / max(1, total)))
        progress_bar.progress(frac, text=f"Optimizing ({step}/{total}) — Best RMS WFE: {best_rms:.2f} nm")

    if mode == "Side-by-Side Comparison":
        comp = compare_topologies(current_cfg, baseline=baseline, progress_cb=_on_progress)
        st.session_state["exp01_comparison"] = comp
        st.session_state["exp01_result"] = comp["Catadioptric"]
    else:
        res = optimize_topology(current_cfg, baseline=baseline, topology=mode, progress_cb=_on_progress)  # type: ignore[arg-type]
        st.session_state["exp01_result"] = res
        st.session_state.pop("exp01_comparison", None)

    progress_bar.empty()

opt_res: OptimizationResult = st.session_state["exp01_result"]
ev = opt_res.evaluation

# ---------------- Save Artifact Button ----------------
top_col1, top_col2 = st.columns([3, 1])
with top_col1:
    st.subheader(
        f"Active Design: {ev.topology} | {ev.basis} (Order {ev.max_poly_order}) | "
        f"NA={ev.actual_na_image:.3f}, M={ev.actual_demagnification:.1f}×"
    )
with top_col2:
    if st.button("Save Artifact for Downstream Experiments", use_container_width=True):
        j_path, npz_path = save_exp01_artifacts(opt_res)
        st.success(f"Saved {j_path.name} & {npz_path.name}")

# ---------------- Pass / Fail Gate Banner ----------------
gs = ev.gate_statuses
g_row1 = st.columns(5)
g_row1[0].markdown(
    gate_badge_html("Max RMS WFE", f"{ev.max_rms_wfe_nm:.2f} nm", f"< {baseline.gates.rms_wfe_max_nm:.1f} nm", gs["rms_wfe"]),
    unsafe_allow_html=True,
)
g_row1[1].markdown(
    gate_badge_html("Min Strehl", f"{ev.min_strehl:.3f}", f"> {baseline.gates.strehl_min:.2f}", gs["strehl"]),
    unsafe_allow_html=True,
)
g_row1[2].markdown(
    gate_badge_html("Wafer NA", f"{ev.actual_na_image:.4f}", f"{na_image:.3f} ± {baseline.gates.na_tol:.3f}", gs.get("na_image", "FAIL")),
    unsafe_allow_html=True,
)
g_row1[3].markdown(
    gate_badge_html("Magnification", f"{ev.actual_demagnification:.2f}×", f"{demag:.1f} ± {baseline.gates.magnification_tol:.1f}×", gs.get("magnification", "FAIL")),
    unsafe_allow_html=True,
)
g_row1[4].markdown(
    gate_badge_html("Telecentricity", f"{ev.max_telecentricity_deg:.3f}°", f"< {baseline.gates.telecentricity_max_deg:.2f}°", gs["telecentricity"]),
    unsafe_allow_html=True,
)

g_row2 = st.columns(6)
g_row2[0].markdown(
    gate_badge_html("Nonlinear Distortion", f"{ev.max_distortion_nm:.2f} nm", f"< {baseline.gates.distortion_max_nm:.1f} nm", gs["distortion"]),
    unsafe_allow_html=True,
)
g_row2[1].markdown(
    gate_badge_html("Min Clearance", f"{ev.min_clearance_mm:.2f} mm", f"> {baseline.gates.min_clearance_mm:.1f} mm", gs["clearance"]),
    unsafe_allow_html=True,
)
g_row2[2].markdown(
    gate_badge_html("Working Dist", f"{ev.working_distance_mm:.2f} mm", f"> {baseline.gates.working_distance_min_mm:.1f} mm", gs["working_distance"]),
    unsafe_allow_html=True,
)
g_row2[3].markdown(
    gate_badge_html("Freeform Dep.", f"{ev.max_freeform_departure_um:.1f} µm", f"< {baseline.gates.max_freeform_departure_um:.0f} µm", gs["freeform_departure"]),
    unsafe_allow_html=True,
)
bbox_status = "PASS" if ev.bounding_box_mm <= 600.0 else ("MARGINAL" if ev.bounding_box_mm <= 750.0 else "FAIL")
g_row2[4].markdown(
    gate_badge_html("Bounding Box", f"{ev.bounding_box_mm:.0f} mm", "< 600 mm", bbox_status),
    unsafe_allow_html=True,
)
max_fsep = max((m.field_separation_pct for m in ev.mirror_sags), default=0.0)
fsep_status = "PASS" if max_fsep >= 20.0 else ("MARGINAL" if max_fsep >= 10.0 else "FAIL")
g_row2[5].markdown(
    gate_badge_html("Max Field Sep.", f"{max_fsep:.1f}%", "> 20%", fsep_status),
    unsafe_allow_html=True,
)

# ---------------- Catadioptric Engineering & Option-C Metrology Audit Panel ----------------
if ev.catadioptric_audit is not None:
    ca = ev.catadioptric_audit
    st.divider()
    st.subheader("Catadioptric Engineering Trade-Offs (#2–#5) & Option-C Metrology Audit")
    a_row1 = st.columns(4)
    a_row1[0].markdown(
        gate_badge_html("Optical Throughput", f"{ca.total_throughput_pct:.1f}%", f"vs 4M {ca.pure_4m_throughput_pct:.1f}%", "PASS"),
        unsafe_allow_html=True,
    )
    a_row1[1].markdown(
        gate_badge_html("Ghost Flare (2-Bounce)", f"{ca.ghost_flare_pct:.4f}%", "< 0.50%", ca.gate_statuses["ghost_flare"]),
        unsafe_allow_html=True,
    )
    a_row1[2].markdown(
        gate_badge_html("266 nm Chromatic Shift", f"{ca.dpss_chromatic_shift_nm:.2f} nm", "< 5.0 nm (LED: " + f"{ca.led_chromatic_shift_nm:.0f} nm)", ca.gate_statuses["dpss_chromatic"]),
        unsafe_allow_html=True,
    )
    a_row1[3].markdown(
        gate_badge_html("Peak UV Lens Fluence", f"{ca.peak_lens_fluence_uj_cm2:.4f} µJ/cm²", "< 100 µJ/cm²", ca.gate_statuses["uv_fluence"]),
        unsafe_allow_html=True,
    )

    a_row2 = st.columns(4)
    a_row2[0].markdown(
        gate_badge_html("632.8 nm Lab Null Shift", f"{ca.hene_focal_shift_mm:+.3f} mm", "Exp 6 HeNe Ref", "PASS" if abs(ca.hene_focal_shift_mm) < 10.0 else "MARGINAL"),
        unsafe_allow_html=True,
    )
    a_row2[1].markdown(
        gate_badge_html(f"Option-C Drift ({ca.bridge_material})", f"{ca.thermal_drift_nm:.2f} nm", "< 10.0 nm", ca.gate_statuses["option_c_drift"]),
        unsafe_allow_html=True,
    )
    a_row2[2].markdown(
        gate_badge_html("Max Lens Diameter", f"{ca.max_lens_diameter_mm:.1f} mm", "<= 65.0 mm", ca.gate_statuses["lens_diameter"]),
        unsafe_allow_html=True,
    )
    a_row2[3].markdown(
        gate_badge_html("Min Lens Edge Thick.", f"{ca.min_lens_edge_thickness_mm:.2f} mm", ">= 2.50 mm", ca.gate_statuses["lens_edge_thickness"]),
        unsafe_allow_html=True,
    )

# ---------------- Side-by-Side Comparison View (if selected) ----------------
if "exp01_comparison" in st.session_state:
    st.divider()
    st.subheader("Topology Benchmark: 2-Mirror vs. 3-Mirror vs. 4-Mirror vs. Catadioptric")
    comp = st.session_state["exp01_comparison"]
    rows = []
    for t_name, t_res in comp.items():
        tev = t_res.evaluation
        rows.append({
            "Topology": t_name,
            "Max RMS WFE (nm)": round(tev.max_rms_wfe_nm, 2),
            "Min Strehl": round(tev.min_strehl, 3),
            "Telecentricity (°)": round(tev.max_telecentricity_deg, 3),
            "Distortion (nm)": round(tev.max_distortion_nm, 2),
            "Clearance (mm)": round(tev.min_clearance_mm, 2),
            "WD (mm)": round(tev.working_distance_mm, 2),
            "BBox (mm)": round(tev.bounding_box_mm, 1),
            "Max Field Sep (%)": round(max((m.field_separation_pct for m in tev.mirror_sags), default=0.0), 1),
            "Freeform Dep (µm)": round(tev.max_freeform_departure_um, 2),
            "All Gates Pass": "PASS" if tev.all_gates_pass else "FAIL",
        })
    st.dataframe(rows, width="stretch", hide_index=True)

st.divider()

# ---------------- Visualization 1: 2D Ray-Trace Layout ----------------
col_ray, col_conv = st.columns([2, 1])
with col_ray:
    st.subheader("1. Unobscured Ray-Trace Layout (Y–Z Plane)")
    fig_ray = go.Figure()
    if ev.catadioptric_audit is not None:
        for la in ev.catadioptric_audit.lens_audits:
            fig_ray.add_trace(
                go.Scatter(
                    x=la.poly_z_mm,
                    y=la.poly_y_mm,
                    fill="toself",
                    fillcolor="rgba(34, 211, 238, 0.30)",
                    line=dict(color="#06b6d4", width=2.0),
                    name=f"L{la.lens_idx} Corning 7980 (D={la.clear_diameter_mm:.1f} mm)",
                )
            )
        # Option-C Off-Axis Metrology Bridge clearance line at Y = +B
        b_off = ev.catadioptric_audit.baseline_offset_mm
        fig_ray.add_trace(
            go.Scatter(
                x=[-5.0, 90.0],
                y=[b_off, b_off],
                mode="lines",
                line=dict(color="#22c55e", width=2.0, dash="dash"),
                name=f"Option-C Off-Axis Sensor (Y=+{b_off:.0f} mm)",
            )
        )
    for rp in ev.ray_paths_yz:
        fig_ray.add_trace(
            go.Scatter(
                x=rp["z_mm"],
                y=rp["y_mm"],
                mode="lines",
                line=dict(width=1.3, color="#38bdf8"),
                opacity=0.65,
                name=rp["field"],
                showlegend=False,
            )
        )
    for mp in ev.mirror_profiles_yz:
        fig_ray.add_trace(
            go.Scatter(
                x=mp["z_mm"],
                y=mp["y_mm"],
                mode="lines",
                line=dict(width=4, color="#f59e0b"),
                name=f"{mp['name']} (R_ap={mp['semi_ap_mm']:.1f} mm)",
            )
        )
    fig_ray.add_annotation(
        x=ev.mirror_profiles_yz[-1]["center_z_mm"] if ev.mirror_profiles_yz else 0,
        y=ev.mirror_profiles_yz[-1]["center_y_mm"] if ev.mirror_profiles_yz else 0,
        text=f"Clearance: {ev.min_clearance_mm:.1f} mm | WD: {ev.working_distance_mm:.1f} mm",
        showarrow=True,
        arrowhead=2,
        bgcolor="#0f172a",
        font=dict(color="#f8fafc"),
    )
    fig_ray.update_layout(
        xaxis_title="Global Z (mm)",
        yaxis_title="Global Y (mm)",
        yaxis_scaleanchor="x",
        height=420,
        margin=dict(l=20, r=20, t=30, b=20),
        template="plotly_dark",
    )
    st.plotly_chart(fig_ray, use_container_width=True)

with col_conv:
    st.subheader("Optimization Convergence")
    fig_conv = go.Figure()
    fig_conv.add_trace(
        go.Scatter(
            x=list(range(len(opt_res.history_rms_nm))),
            y=opt_res.history_rms_nm,
            mode="lines+markers",
            line=dict(color="#22c55e", width=2),
            name="Accepted Step Max RMS WFE",
        )
    )
    fig_conv.add_hline(y=baseline.gates.rms_wfe_max_nm, line_dash="dash", line_color="#ef4444", annotation_text="λ/20 Gate (13.3 nm)")
    fig_conv.update_layout(
        xaxis_title="Trust-Region Accepted Step #",
        yaxis_title="Max RMS WFE (nm, log scale)",
        yaxis_type="log",
        height=420,
        margin=dict(l=20, r=20, t=30, b=20),
        template="plotly_dark",
    )
    st.plotly_chart(fig_conv, use_container_width=True)

# ---------------- Visualization 2: 2D Pupil OPD & 37-Term Zernike ----------------
st.subheader("2. Pupil Wavefront (OPD) & 37-Term Fringe Zernike Spectrum")
field_labels = [f"F{f.field_idx}: ({f.wafer_target_um[0]:.0f}, {f.wafer_target_um[1]:.0f}) µm" for f in ev.field_results]
sel_idx = st.selectbox("Select Field Point", options=list(range(len(field_labels))), format_func=lambda i: field_labels[i])
sel_field = ev.field_results[sel_idx]

c_opd, c_zern = st.columns(2)
with c_opd:
    pxs, pys, opd_grid = _fringe_zernike_opd_grid(sel_field.zernike_coeffs_waves)
    fig_opd = go.Figure(
        data=go.Heatmap(
            x=pxs,
            y=pys,
            z=opd_grid * ev.wavelength_nm,
            colorscale="RdBu",
            colorbar=dict(title="OPD (nm)"),
        )
    )
    fig_opd.update_layout(
        title=f"Pupil OPD (Tilt-Removed) — RMS {sel_field.rms_wfe_nm:.2f} nm",
        xaxis_title="Normalized Pupil Px",
        yaxis_title="Normalized Pupil Py",
        yaxis_scaleanchor="x",
        height=380,
        template="plotly_dark",
    )
    st.plotly_chart(fig_opd, use_container_width=True)

with c_zern:
    z_terms = np.arange(1, len(sel_field.zernike_coeffs_waves) + 1)
    fig_z = go.Figure(
        data=go.Bar(
            x=z_terms[3:],
            y=sel_field.zernike_coeffs_waves[3:] * ev.wavelength_nm,
            marker_color="#38bdf8",
        )
    )
    fig_z.update_layout(
        title="Fringe Zernike Coefficients Z4–Z37 (nm)",
        xaxis_title="Fringe Zernike Term #",
        yaxis_title="Amplitude (nm)",
        height=380,
        template="plotly_dark",
    )
    st.plotly_chart(fig_z, use_container_width=True)

# ---------------- Visualization 3: Full-Field Performance Map ----------------
st.subheader("3. Full-Field Performance (3×3 Wafer FOV)")
ff1, ff2, ff3 = st.columns(3)

xs_fov = sorted({f.wafer_target_um[0] for f in ev.field_results})
ys_fov = sorted({f.wafer_target_um[1] for f in ev.field_results})
n_g = len(xs_fov)
wfe_mat = np.array([f.rms_wfe_nm for f in ev.field_results]).reshape(n_g, n_g)
tel_mat = np.array([f.telecentricity_deg for f in ev.field_results]).reshape(n_g, n_g)

with ff1:
    fig_wfe = go.Figure(
        data=go.Contour(
            x=xs_fov,
            y=ys_fov,
            z=wfe_mat,
            colorscale="Viridis",
            colorbar=dict(title="nm"),
        )
    )
    fig_wfe.update_layout(title="RMS WFE Across FOV (nm)", xaxis_title="X (µm)", yaxis_title="Y (µm)", height=340, template="plotly_dark")
    st.plotly_chart(fig_wfe, use_container_width=True)

with ff2:
    fig_tel = go.Figure(
        data=go.Contour(
            x=xs_fov,
            y=ys_fov,
            z=tel_mat,
            colorscale="Plasma",
            colorbar=dict(title="deg"),
        )
    )
    fig_tel.update_layout(title="Chief-Ray Telecentricity (°)", xaxis_title="X (µm)", yaxis_title="Y (µm)", height=340, template="plotly_dark")
    st.plotly_chart(fig_tel, use_container_width=True)

with ff3:
    fig_dist = go.Figure()
    fx = [f.wafer_target_um[0] for f in ev.field_results]
    fy = [f.wafer_target_um[1] for f in ev.field_results]
    # Scale distortion vectors by 2x for visibility on um grid (nm -> um * scale)
    scale_q = 1.5
    for f in ev.field_results:
        fig_dist.add_trace(
            go.Scatter(
                x=[f.wafer_target_um[0], f.wafer_target_um[0] + f.distortion_dx_nm * scale_q],
                y=[f.wafer_target_um[1], f.wafer_target_um[1] + f.distortion_dy_nm * scale_q],
                mode="lines+markers",
                marker=dict(size=[4, 7], color="#f43f5e"),
                line=dict(color="#f43f5e", width=2),
                showlegend=False,
                hovertext=f"Dist: {f.distortion_mag_nm:.2f} nm",
            )
        )
    fig_dist.update_layout(
        title=f"Distortion Quiver (Max {ev.max_distortion_nm:.2f} nm)",
        xaxis_title="X (µm)",
        yaxis_title="Y (µm)",
        height=340,
        template="plotly_dark",
    )
    st.plotly_chart(fig_dist, use_container_width=True)

# Spot Diagram 3x3 grid
fig_spot = make_subplots(rows=n_g, cols=n_g, subplot_titles=[f"({f.wafer_target_um[0]:.0f},{f.wafer_target_um[1]:.0f})µm" for f in ev.field_results])
for idx_f, f in enumerate(ev.field_results):
    r_i = n_g - (idx_f // n_g)
    c_i = (idx_f % n_g) + 1
    fig_spot.add_trace(
        go.Scatter(
            x=f.spot_dx_nm,
            y=f.spot_dy_nm,
            mode="markers",
            marker=dict(size=4, color="#38bdf8"),
            showlegend=False,
        ),
        row=r_i,
        col=c_i,
    )
fig_spot.update_layout(title="3×3 Field Spot Diagrams (nm)", height=520, template="plotly_dark")
st.plotly_chart(fig_spot, use_container_width=True)

# ---------------- Visualization 4: Freeform Sag Departure ----------------
st.subheader("4. Mirror Sag Departure (Best-Fit Sphere & Non-Conic Freeform, µm)")
sag_cols = st.columns(len(ev.mirror_sags))
for i, ms in enumerate(ev.mirror_sags):
    with sag_cols[i]:
        fig_sag = go.Figure(
            data=go.Heatmap(
                x=ms.x_grid_mm,
                y=ms.y_grid_mm,
                z=ms.departure_um_grid,
                colorscale="Turbo",
                colorbar=dict(title="µm"),
            )
        )
        fig_sag.update_layout(
            title=f"M{ms.mirror_idx}: BFS {ms.max_departure_um:.1f}µm | Non-Conic {ms.max_non_conic_departure_um:.1f}µm | Sep {ms.field_separation_pct:.0f}%",
            xaxis_title="X (mm)",
            yaxis_title="Y (mm)",
            yaxis_scaleanchor="x",
            height=320,
            template="plotly_dark",
        )
        st.plotly_chart(fig_sag, use_container_width=True)
