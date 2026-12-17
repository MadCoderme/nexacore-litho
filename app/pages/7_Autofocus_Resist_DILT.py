"""Experiment 7: Closed-Loop 3-Axis Autofocus Dynamics (7A) & KrF Resist / PyTorch Digital ILT (7B)."""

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

from b2_sim.common.gds_library import AVAILABLE_LAYOUTS
from b2_sim.common.machine_profiles import safe_set_page_config
from b2_sim.common.plotting import SEM_COLORSCALE, gate_badge_html, synthesize_sem_image
from b2_sim.exp07_mechatronics_dilt import (
    Exp07Config,
    load_exp07_config,
    run_dilt_7b,
    run_mechatronics_7a,
    save_exp07_dilt_artifact,
    save_exp07_mechatronics_artifact,
)

safe_set_page_config(page_title="Exp 7 — Autofocus, Resist & DILT", layout="wide")
st.title("Experiment 7: 3-Axis Autofocus Dynamics (7A) & KrF CAR / PyTorch DILT (7B)")
st.caption(
    "Part 7A: Closed-loop 3-axis (Z, Rx, Ry) piezo leveling during continuous scan. "
    "Part 7B: Differentiable KrF CAR reaction-diffusion + AMC filtration + PyTorch Digital ILT."
)

default_cfg = load_exp07_config()
tab_choice = st.segmented_control("Active module", options=["7A: 3-Axis Autofocus Dynamics", "7B: KrF CAR Resist & PyTorch DILT"], default="7A: 3-Axis Autofocus Dynamics") or "7A: 3-Axis Autofocus Dynamics"

if tab_choice.startswith("7A"):
    with st.sidebar:
        st.header("7A Mechatronics parameters")
        level_mode = st.segmented_control("Leveling mode", options=["3-Axis (Z, Rx, Ry)", "1-Axis (Z Only)"], default=default_cfg.leveling_mode) or default_cfg.leveling_mode
        scan_v = st.slider("Scan speed (mm/s)", 1.0, 15.0, float(default_cfg.scan_speed_mm_s), 0.5)
        bow_um = st.slider("Wafer bow (µm)", 0.0, 30.0, float(default_cfg.wafer_bow_um), 1.0)
        floor_cls = st.selectbox("Floor vibration class", ["Quiet Lab VC-C", "Standard Lab VC-A", "Noisy Floor"], index=0)
        iso_hz = st.slider("Isolation table cutoff (Hz)", 1.0, 10.0, float(default_cfg.iso_cutoff_hz), 0.5)
        piezo_hz = st.slider("Piezo chuck resonance (Hz)", 100.0, 800.0, float(default_cfg.piezo_res_hz), 25.0)
        lat_ms = st.slider("Focus sensor latency (ms)", 0.10, 2.0, float(default_cfg.sensor_latency_ms), 0.05)
        kp = st.slider("PID Kp", 0.2, 6.0, float(default_cfg.kp), 0.2)
        ki = st.slider("PID Ki", 0.0, 800.0, float(default_cfg.ki), 20.0)
        cfg = Exp07Config(leveling_mode=level_mode, scan_speed_mm_s=scan_v, wafer_bow_um=bow_um, floor_class=floor_cls, iso_cutoff_hz=iso_hz, piezo_res_hz=piezo_hz, sensor_latency_ms=lat_ms, kp=kp, ki=ki)

    @st.cache_data(ttl=600)
    def _cached_7a(cfg_dict: dict):
        return run_mechatronics_7a(Exp07Config(**cfg_dict))

    r7a = _cached_7a(cfg.model_dump())
    k1, k2, k3 = st.columns(3)
    k1.markdown(gate_badge_html("Active Focus Residual RMS", f"{r7a.active_rms_nm:.1f} nm", "< 40.0 nm", r7a.gate_statuses["focus_rms"]), unsafe_allow_html=True)
    k2.markdown(gate_badge_html("1-Axis Z-Only vs 3-Axis", f"{r7a.rms_z_only_nm:.1f} nm vs {r7a.rms_3axis_nm:.1f} nm", "Tilt Compensation", "PASS" if r7a.rms_3axis_nm < r7a.rms_z_only_nm else "MARGINAL"), unsafe_allow_html=True)
    k3.markdown(gate_badge_html("Peak Residual Error", f"{r7a.peak_error_nm:.1f} nm", "< ±315 nm DoF", "PASS" if r7a.peak_error_nm < 150 else "MARGINAL"), unsafe_allow_html=True)

    if st.button("Save 7A mechatronics budget artifact", type="primary"):
        p = save_exp07_mechatronics_artifact(r7a, cfg)
        st.success(f"Saved `{p.name}`")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Time-domain focus & tilt tracking error")
        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(x=r7a.time_s * 1000, y=r7a.residual_z_only_nm, name="1-Axis Z Only", line=dict(color="#ef4444", width=1.6)))
        fig_t.add_trace(go.Scatter(x=r7a.time_s * 1000, y=r7a.residual_3axis_nm, name="3-Axis (Z, Rx, Ry)", line=dict(color="#22c55e", width=2.2)))
        fig_t.add_hline(y=315.0, line_dash="dot", line_color="#94a3b8", annotation_text="+315 nm DoF")
        fig_t.add_hline(y=-315.0, line_dash="dot", line_color="#94a3b8", annotation_text="-315 nm DoF")
        fig_t.update_layout(xaxis_title="Scan time (ms)", yaxis_title="Field-edge focus error (nm)", height=360, legend=dict(orientation="h", y=1.10))
        st.plotly_chart(fig_t, width="stretch")
    with c2:
        st.subheader("2. Residual focus error PSD")
        fig_psd = go.Figure(data=go.Scatter(x=r7a.freq_hz, y=r7a.error_psd_nm2_hz, line=dict(color="#38bdf8", width=2.0)))
        fig_psd.update_layout(xaxis_title="Frequency (Hz)", yaxis_title="PSD (nm²/Hz)", xaxis_type="log", yaxis_type="log", height=360)
        st.plotly_chart(fig_psd, width="stretch")
else:
    with st.sidebar:
        st.header("7B Resist & PyTorch DILT")
        layout = st.selectbox("Target GDSII cell", list(AVAILABLE_LAYOUTS), index=0)
        dilt_src = st.selectbox(
            "Dual-DMD pupil illumination",
            ["Auto", "Quasar", "Cross-Quad", "Annular", "X-Dipole", "Conventional"],
            index=0,
        )
        violate_drc = st.toggle("Stress Test: Violate 45° DRC (106 nm gap)", value=False)
        diff_nm = st.slider("PEB acid diffusion σ_diff (nm)", 10.0, 35.0, float(default_cfg.resist_diff_nm), 1.0)
        nh3_ppb = st.slider("Ambient NH₃ concentration (ppb)", 0.5, 30.0, float(default_cfg.amc_nh3_ppb), 0.5)
        ped_min = st.slider("Post-exposure delay t_PED (min)", 0.0, 60.0, float(default_cfg.ped_minutes), 1.0)
        dilt_it = st.slider("DILT Adam iterations", 15, 140, int(default_cfg.dilt_iterations), 5)
        pvb_w = st.slider("Defocus PVB weight w_PVB", 0.0, 1.5, float(default_cfg.pvb_weight), 0.05)
        gap_w = st.slider("Dark-gap margin weight w_gap", 0.0, 2.0, float(default_cfg.gap_weight), 0.10)
        sem_toggle = st.toggle("Simulated Top-Down SEM view", value=True)
        cfg = Exp07Config(
            layout_name=layout,
            dilt_source_mode=dilt_src,
            violate_45deg_drc=violate_drc,
            resist_diff_nm=diff_nm,
            amc_nh3_ppb=nh3_ppb,
            ped_minutes=ped_min,
            dilt_iterations=dilt_it,
            pvb_weight=pvb_w,
            gap_weight=gap_w,
        )

    @st.cache_data(show_spinner="Running PyTorch Digital ILT optimization...", ttl=600)
    def _cached_7b(cfg_dict: dict):
        return run_dilt_7b(Exp07Config(**cfg_dict))

    r7b = _cached_7b(cfg.model_dump())
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(gate_badge_html("Post-DILT Mean EPE", f"{r7b.post_dilt_epe_nm:.2f} nm (Raw: {r7b.raw_epe_nm:.1f})", "< 10.0 nm", r7b.gate_statuses["dilt_epe"]), unsafe_allow_html=True)
    k2.markdown(
        gate_badge_html(
            "Topology / Short-Open",
            f"{r7b.topology_status_label} ({r7b.dilt_fg_count}/{r7b.target_fg_count} fg, {r7b.dilt_hole_count}/{r7b.target_hole_count} h)",
            f"OAI: {r7b.source_mode_used}",
            r7b.gate_statuses["topology"],
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(gate_badge_html("Defocus PVB (±150 nm)", f"{r7b.pvb_nm:.2f} nm", "< 20.0 nm", r7b.gate_statuses["dilt_pvb"]), unsafe_allow_html=True)
    k4.markdown(gate_badge_html("15-min PED CD Drift", f"{r7b.amc_cd_drift_15min_nm:.2f} nm", "< 5.0 nm (<=2 ppb NH₃)", r7b.gate_statuses["amc_cd_drift"]), unsafe_allow_html=True)

    if st.button("Save 7B DILT results artifact", type="primary"):
        p = save_exp07_dilt_artifact(r7b, cfg)
        st.success(f"Saved `{p.name}`")

    p1, p2, p3, p4 = st.columns(4)
    for col, arr, title in [
        (p1, r7b.target_mask, "1. Target GDSII"),
        (p2, synthesize_sem_image(1.0 - r7b.raw_resist, 0.5) if sem_toggle else r7b.raw_resist, f"2. Raw Resist (EPE={r7b.raw_epe_nm:.1f} nm)"),
        (p3, r7b.dilt_mask, "3. DILT Optimized Mask"),
        (p4, synthesize_sem_image(1.0 - r7b.dilt_resist_nom, 0.5) if sem_toggle else r7b.dilt_resist_nom, f"4. Post-DILT (EPE={r7b.post_dilt_epe_nm:.1f} nm)"),
    ]:
        cscale = SEM_COLORSCALE if (sem_toggle and "Resist" in title or "Post-DILT" in title and sem_toggle) else "Magma"
        fig = go.Figure(data=go.Heatmap(z=arr, colorscale=cscale, showscale=False))
        fig.update_layout(title=dict(text=title, font=dict(size=12)), yaxis_scaleanchor="x", height=290, margin=dict(l=15, r=10, t=30, b=15))
        col.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("DILT loss convergence")
        fig_l = go.Figure(data=go.Scatter(x=list(range(1, len(r7b.loss_history) + 1)), y=r7b.loss_history, line=dict(color="#22c55e", width=2.5)))
        fig_l.update_layout(xaxis_title="Adam iteration", yaxis_title="Composite resist + PVB loss", height=300)
        st.plotly_chart(fig_l, width="stretch")
    with c2:
        st.subheader("CD drift vs. post-exposure delay (AMC vs. unfiltered)")
        fig_ped = go.Figure()
        fig_ped.add_trace(go.Scatter(x=r7b.ped_minutes_curve, y=r7b.cd_drift_amc_filtered_nm, name=f"ULPA+AMC ({cfg.amc_nh3_ppb:.1f} ppb NH₃)", line=dict(color="#22c55e", width=2.5)))
        fig_ped.add_trace(go.Scatter(x=r7b.ped_minutes_curve, y=r7b.cd_drift_unfiltered_nm, name="Unfiltered Air (20 ppb NH₃)", line=dict(color="#ef4444", width=2.2, dash="dash")))
        fig_ped.add_hline(y=5.0, line_dash="dot", line_color="#94a3b8", annotation_text="5 nm Gate")
        fig_ped.update_layout(xaxis_title="Post-exposure delay t_PED (min)", yaxis_title="CD drift (nm)", height=300, legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig_ped, width="stretch")
