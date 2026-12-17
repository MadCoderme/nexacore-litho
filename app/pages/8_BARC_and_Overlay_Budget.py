"""Experiment 8: 3D Thin-Film BARC Standing-Wave TMM (8A) & Multi-Layer Overlay Budget (8B)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from b2_sim.common.machine_profiles import render_lab_machine_context_callout, safe_set_page_config
from b2_sim.common.plotting import SEM_COLORSCALE, gate_badge_html
from b2_sim.exp01_freeform_optics.catadioptric_audit import BRIDGE_CTE_PPM_PER_K
from b2_sim.exp08_barc_overlay import (
    SUBSTRATE_OPTICAL_CONSTANTS,
    Exp08Config,
    load_exp08_config,
    run_barc_tmm_8a,
    run_overlay_budget_8b,
    save_exp08_barc_artifact,
    save_exp08_overlay_artifact,
)

safe_set_page_config(page_title="Exp 8 — BARC TMM & Overlay Budget", layout="wide")
st.title("Experiment 8: 3D Thin-Film BARC Standing Waves (8A) & Multi-Layer Overlay Budget (8B)")
st.caption(
    "Part 8A: Exact 266 nm oblique TE/TM Transfer Matrix Method (TMM) BARC optimizer & vertical resist sidewall simulator. "
    "Part 8B: 10,000-trial Monte Carlo + RSS Layer-1-to-Layer-2 multi-layer overlay error budget (<30 nm 3σ for 130 nm CMOS)."
)
render_lab_machine_context_callout()

default_cfg = load_exp08_config()
tab_mode = st.radio(
    "Select sub-experiment",
    ["8A: Thin-Film BARC & Standing-Wave TMM", "8B: Multi-Layer Overlay Error Budget"],
    horizontal=True,
)

if tab_mode.startswith("8A"):
    with st.sidebar:
        st.header("8A Thin-Film Stack Parameters")
        sub_list = list(SUBSTRATE_OPTICAL_CONSTANTS.keys())
        substrate = st.selectbox("Wafer substrate", sub_list, index=sub_list.index(default_cfg.substrate_name))
        resist_d = st.slider("KrF CAR resist thickness (nm)", 80.0, 260.0, float(default_cfg.resist_thickness_nm), 5.0)
        barc_d = st.slider("Organic BARC thickness d_BARC (nm)", 0.0, 160.0, float(default_cfg.barc_thickness_nm), 1.0)
        barc_n = st.slider("BARC refractive index n", 1.45, 2.00, float(default_cfg.barc_n), 0.02)
        barc_k = st.slider("BARC extinction coeff k", 0.10, 0.75, float(default_cfg.barc_k), 0.02)
        barc_tol = st.slider("Spin-coat BARC tolerance ±Δd (nm)", 1.0, 10.0, float(default_cfg.barc_tol_nm), 0.5)
        peb_diff = st.slider("PEB vertical diffusion σ_z (nm)", 0.0, 25.0, float(default_cfg.peb_vertical_diff_nm), 1.0)
        cfg = Exp08Config(
            substrate_name=substrate,
            resist_thickness_nm=resist_d,
            barc_thickness_nm=barc_d,
            barc_n=barc_n,
            barc_k=barc_k,
            barc_tol_nm=barc_tol,
            peb_vertical_diff_nm=peb_diff,
        )
        st.download_button(
            "Export config YAML",
            data=yaml.safe_dump(cfg.model_dump(), sort_keys=False),
            file_name="exp08_barc_overlay.yaml",
            mime="text/yaml",
            width="stretch",
        )

    @st.cache_data(show_spinner="Solving 266 nm oblique TE/TM Transfer Matrix Method...", ttl=600)
    def _cached_8a(cfg_dict: dict):
        return run_barc_tmm_8a(Exp08Config(**cfg_dict))

    r8a = _cached_8a(cfg.model_dump())
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        gate_badge_html("Substrate Reflectivity R_sub", f"{r8a.r_sub_current_pct:.2f}% (No BARC: {r8a.r_sub_no_barc_pct:.1f}%)", "< 1.00%", r8a.gate_statuses["r_sub"]),
        unsafe_allow_html=True,
    )
    k2.markdown(
        gate_badge_html("Standing-Wave Swing Ratio", f"{r8a.swing_ratio_with_barc_pct:.2f}% (No BARC: {r8a.swing_ratio_no_barc_pct:.0f}%)", "< 5.00%", r8a.gate_statuses["swing_ratio"]),
        unsafe_allow_html=True,
    )
    k3.markdown(
        gate_badge_html(f"Worst R_sub (±{cfg.barc_tol_nm:.0f} nm tol)", f"{r8a.r_sub_worst_within_tol_pct:.2f}%", "< 1.50%", r8a.gate_statuses["r_tol"]),
        unsafe_allow_html=True,
    )
    k4.markdown(
        gate_badge_html("Optimal BARC Minima", f"1st: {r8a.opt_barc_1st_min_nm:.0f} nm | 2nd: {r8a.opt_barc_2nd_min_nm:.0f} nm", f"Min R = {r8a.r_sub_at_opt_pct:.2f}%", "PASS" if r8a.r_sub_at_opt_pct < 1.0 else "MARGINAL"),
        unsafe_allow_html=True,
    )

    if st.button("Save 8A BARC stack artifact", type="primary"):
        p = save_exp08_barc_artifact(r8a, cfg)
        st.success(f"Saved `{p.name}`")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Substrate back-reflectivity vs. BARC thickness (NA=0.65 TE+TM)")
        fig_r = go.Figure()
        fig_r.add_trace(go.Scatter(x=r8a.barc_sweep_nm, y=r8a.reflectivity_sweep_pct, name="R_sub(d_BARC)", line=dict(color="#38bdf8", width=2.5)))
        fig_r.add_hline(y=1.0, line_dash="dot", line_color="#22c55e", annotation_text="1.0% Gate")
        fig_r.add_vline(x=cfg.barc_thickness_nm, line_dash="dash", line_color="#f59e0b", annotation_text=f"d={cfg.barc_thickness_nm:.0f} nm")
        fig_r.update_layout(xaxis_title="BARC thickness d_BARC (nm)", yaxis_title="Back-reflectivity R_sub (%)", height=340, margin=dict(l=45, r=15, t=20, b=35))
        st.plotly_chart(fig_r, width="stretch")

    with c2:
        st.subheader("2. Vertical standing-wave intensity I(z) inside 150 nm resist")
        fig_sw = go.Figure()
        fig_sw.add_trace(go.Scatter(x=r8a.z_nm, y=r8a.iz_no_barc, name="No BARC (d = 0 nm)", line=dict(color="#ef4444", width=2.0, dash="dash")))
        fig_sw.add_trace(go.Scatter(x=r8a.z_nm, y=r8a.iz_with_barc, name=f"With BARC (d = {cfg.barc_thickness_nm:.0f} nm)", line=dict(color="#22c55e", width=2.5)))
        fig_sw.update_layout(xaxis_title="Depth z into resist (0 = top, bottom = substrate) [nm]", yaxis_title="Normalized intensity I(z)", height=340, margin=dict(l=45, r=15, t=20, b=35), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig_sw, width="stretch")

    x1, x2 = st.columns(2)
    with x1:
        st.subheader("3a. 2D resist cross-section (X, Z) — NO BARC (scalloped sidewalls)")
        fig_xz0 = go.Figure(data=go.Heatmap(x=r8a.x_profile_nm, y=r8a.z_nm, z=r8a.resist_xz_no_barc, colorscale=SEM_COLORSCALE, showscale=False))
        fig_xz0.update_layout(xaxis_title="Wafer X (nm)", yaxis_title="Depth z (nm)", yaxis_autorange="reversed", height=300, margin=dict(l=45, r=15, t=20, b=35))
        st.plotly_chart(fig_xz0, width="stretch")
    with x2:
        st.subheader(f"3b. 2D resist cross-section (X, Z) — BARC {cfg.barc_thickness_nm:.0f} nm (smooth vertical sidewalls)")
        fig_xz1 = go.Figure(data=go.Heatmap(x=r8a.x_profile_nm, y=r8a.z_nm, z=r8a.resist_xz_with_barc, colorscale=SEM_COLORSCALE, showscale=False))
        fig_xz1.update_layout(xaxis_title="Wafer X (nm)", yaxis_title="Depth z (nm)", yaxis_autorange="reversed", height=300, margin=dict(l=45, r=15, t=20, b=35))
        st.plotly_chart(fig_xz1, width="stretch")

else:
    with st.sidebar:
        st.header("8B Multi-Layer Overlay Budget")
        align_1s = st.slider("Option-C 532 nm camera centroid 1σ (nm)", 1.0, 12.0, float(default_cfg.align_centroid_1s_nm), 0.5)
        b_mats = list(BRIDGE_CTE_PPM_PER_K.keys())
        b_mat = st.selectbox("Option-C metrology bridge material", b_mats, index=b_mats.index(default_cfg.bridge_material))
        dt_k = st.slider("Enclosure thermal stability ±ΔT (K)", 0.02, 1.0, float(default_cfg.delta_t_k), 0.02)
        h_abbe = st.slider("Encoder vertical Abbe offset h_Abbe (mm)", 0.0, 50.0, float(default_cfg.abbe_height_mm), 1.0)
        yaw_urad = st.slider("Stage yaw/pitch jitter θ_stage (µrad)", 0.05, 2.0, float(default_cfg.stage_yaw_pitch_urad), 0.05)
        dist_1s = st.slider("Calibrated distortion residual 1σ (nm)", 0.5, 10.0, float(default_cfg.distortion_cal_residual_1s_nm), 0.5)
        track_1s = st.slider("Encoder & piezo tracking 1σ (nm)", 1.0, 15.0, float(default_cfg.stage_tracking_1s_nm), 0.5)
        fid_1s = st.slider("Option-C fiducial baseline cal 1σ (nm)", 1.0, 10.0, float(default_cfg.fiducial_cal_1s_nm), 0.5)
        cfg = Exp08Config(
            align_centroid_1s_nm=align_1s,
            bridge_material=b_mat,
            delta_t_k=dt_k,
            abbe_height_mm=h_abbe,
            stage_yaw_pitch_urad=yaw_urad,
            distortion_cal_residual_1s_nm=dist_1s,
            stage_tracking_1s_nm=track_1s,
            fiducial_cal_1s_nm=fid_1s,
        )

    @st.cache_data(show_spinner="Running 10,000-trial Monte Carlo overlay budget...", ttl=600)
    def _cached_8b(cfg_dict: dict):
        return run_overlay_budget_8b(Exp08Config(**cfg_dict))

    r8b = _cached_8b(cfg.model_dump())
    worst_3s = max(r8b.mc_3s_x_nm, r8b.mc_3s_y_nm)
    k1, k2, k3 = st.columns(3)
    k1.markdown(
        gate_badge_html("Total 3σ Overlay (10k MC)", f"{worst_3s:.2f} nm (RSS: {r8b.rss_3s_nm:.2f} nm)", "< 30.0 nm (130 nm CMOS)", r8b.gate_statuses["overlay_130nm"]),
        unsafe_allow_html=True,
    )
    k2.markdown(
        gate_badge_html("Dominant Contributor", r8b.dominant_contributor, f"{float(np.max(r8b.variance_pct)):.1f}% of variance", "PASS"),
        unsafe_allow_html=True,
    )
    k3.markdown(
        gate_badge_html("Process Node Compatibility", r8b.node_compatibility, f"P99.7 Radial: {r8b.mc_p997_radial_nm:.1f} nm", r8b.gate_statuses["overlay_130nm"]),
        unsafe_allow_html=True,
    )

    if st.button("Save 8B overlay budget artifact", type="primary"):
        p = save_exp08_overlay_artifact(r8b, cfg)
        st.success(f"Saved `{p.name}`")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Variance contribution by subsystem (%)")
        order = np.argsort(r8b.variance_pct)
        fig_v = go.Figure(
            data=go.Bar(
                x=r8b.variance_pct[order],
                y=[r8b.contributor_names[i] for i in order],
                orientation="h",
                text=[f"{r8b.variance_pct[i]:.1f}% ({r8b.contributor_1s_nm[i]:.1f} nm 1σ)" for i in order],
                textposition="auto",
                marker_color="#38bdf8",
            )
        )
        fig_v.update_layout(xaxis_title="Share of total overlay variance (%)", height=380, margin=dict(l=180, r=20, t=20, b=35))
        st.plotly_chart(fig_v, width="stretch")

    with c2:
        st.subheader("2. Simulated 50 mm wafer die-grid overlay vector map")
        fig_q = go.Figure()
        ang = np.linspace(0.0, 2.0 * np.pi, 180)
        fig_q.add_trace(go.Scatter(x=25.0 * np.cos(ang), y=25.0 * np.sin(ang), mode="lines", line=dict(color="#64748b", dash="dot"), name="50 mm Wafer"))
        scale_mm_per_nm = 0.25  # 10 nm -> 2.5 mm arrow for clear visual inspection
        lx, ly = [], []
        for x0, y0, dx, dy in zip(r8b.die_x_mm, r8b.die_y_mm, r8b.vec_dx_nm, r8b.vec_dy_nm):
            lx.extend([float(x0), float(x0 + dx * scale_mm_per_nm), None])
            ly.extend([float(y0), float(y0 + dy * scale_mm_per_nm), None])
        fig_q.add_trace(go.Scatter(x=r8b.die_x_mm, y=r8b.die_y_mm, mode="markers", marker=dict(size=5, color="#94a3b8"), name="Nominal Die"))
        fig_q.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color="#22c55e", width=2.2), name="Overlay Error (4×10⁵×)"))
        fig_q.update_layout(xaxis_title="Wafer X (mm)", yaxis_title="Wafer Y (mm)", yaxis_scaleanchor="x", height=380, margin=dict(l=45, r=15, t=20, b=35), legend=dict(orientation="h", y=1.10))
        st.plotly_chart(fig_q, width="stretch")
