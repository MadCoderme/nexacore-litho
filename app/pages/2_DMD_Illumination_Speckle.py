"""Experiment 2: DMD Blazed-Grating Diffraction & Laser Speckle Simulation."""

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

from b2_sim.common.config import Exp02IlluminationConfig, load_exp02_config, load_system_baseline
from b2_sim.common.machine_profiles import render_lab_machine_context_callout, safe_set_page_config
from b2_sim.common.plotting import gate_badge_html
from b2_sim.exp02_dmd_illumination import (
    auto_optimize_blaze_angle,
    run_exp02,
    save_exp02_artifact,
)

safe_set_page_config(page_title="Exp 2 — DMD Illumination & Speckle", layout="wide")
st.title("Experiment 2: DMD Blazed-Grating Diffraction & Laser Speckle")
st.caption(
    "2D padded FFT blazed-grating model (10.8 µm pitch, ±12° diagonal hinge) comparing narrowband 266 nm DPSS "
    "vs. 265 nm AlGaN LED into NA_obj = 0.013, rotating fused-silica speckle scrambler, and DMD safety budget."
)
render_lab_machine_context_callout()

baseline = load_system_baseline()
default_cfg = load_exp02_config()

if "exp02_incident_angle" not in st.session_state:
    st.session_state["exp02_incident_angle"] = float(default_cfg.incident_angle_deg)

with st.sidebar:
    st.header("Illumination & DMD parameters")
    if st.button("Reset to B2 baseline", width="stretch"):
        st.session_state["exp02_incident_angle"] = float(default_cfg.incident_angle_deg)
        st.rerun()

    source_mode = st.segmented_control(
        "Source mode",
        options=["266 nm DPSS Laser", "265 nm AlGaN LED", "Custom Bandwidth"],
        default=default_cfg.source_mode,
    ) or default_cfg.source_mode

    if source_mode == "266 nm DPSS Laser":
        wl_nm = 266.0
        fwhm_default = 0.01
    elif source_mode == "265 nm AlGaN LED":
        wl_nm = 265.0
        fwhm_default = 12.0
    else:
        wl_nm = st.number_input("Center wavelength (nm)", 200.0, 405.0, float(default_cfg.wavelength_nm), 1.0)
        fwhm_default = float(default_cfg.spectral_fwhm_nm)

    spectral_fwhm_nm = st.slider(
        "Spectral FWHM Δλ (nm)",
        min_value=0.005,
        max_value=20.0,
        value=float(fwhm_default),
        step=0.005 if source_mode == "266 nm DPSS Laser" else 0.25,
        format="%.3f",
    )
    dmd_pitch_um = st.select_slider("DMD pixel pitch (µm)", options=[7.56, 10.8, 13.68], value=float(default_cfg.dmd_pitch_um))
    dmd_tilt_deg = st.slider("Micromirror tilt angle (°)", 10.0, 17.0, float(default_cfg.dmd_tilt_deg), 0.5)
    dmd_fill_factor = st.slider("Fill factor", 0.80, 0.96, float(default_cfg.dmd_fill_factor), 0.01)

    if st.button("Auto-optimize blaze angle", type="secondary", width="stretch"):
        st.session_state["exp02_incident_angle"] = round(
            auto_optimize_blaze_angle(wl_nm, float(dmd_pitch_um), float(dmd_tilt_deg)), 3
        )
        st.rerun()

    incident_angle_deg = st.slider(
        "Incident angle θ_in (°)",
        min_value=18.0,
        max_value=34.0,
        value=float(np.clip(st.session_state["exp02_incident_angle"], 18.0, 34.0)),
        step=0.05,
        format="%.2f",
    )
    st.session_state["exp02_incident_angle"] = incident_angle_deg

    na_obj = st.slider("Entrance NA_obj", 0.008, 0.025, float(default_cfg.na_obj), 0.001, format="%.3f")
    n_pulses = st.slider("Diffuser independent pulses N", 1, 1000, int(default_cfg.n_pulses), 10)
    source_power_mw = st.slider("Attenuated source power (mW)", 0.5, 25.0, float(default_cfg.source_power_mw), 0.5)
    diffuser_roughness_um = st.slider("Diffuser RMS roughness (µm)", 0.1, 2.0, float(default_cfg.diffuser_roughness_um), 0.1)

    cfg = Exp02IlluminationConfig(
        source_mode=source_mode,
        wavelength_nm=float(wl_nm),
        spectral_fwhm_nm=float(spectral_fwhm_nm),
        dmd_pitch_um=float(dmd_pitch_um),
        dmd_tilt_deg=float(dmd_tilt_deg),
        dmd_fill_factor=float(dmd_fill_factor),
        incident_angle_deg=float(incident_angle_deg),
        na_obj=float(na_obj),
        demagnification=float(baseline.demagnification),
        n_pulses=int(n_pulses),
        diffuser_roughness_um=float(diffuser_roughness_um),
        source_power_mw=float(source_power_mw),
    )

    st.download_button(
        "Export config YAML",
        data=yaml.safe_dump(cfg.model_dump(), sort_keys=False),
        file_name="exp02_illumination.yaml",
        mime="text/yaml",
        width="stretch",
    )


@st.cache_data(show_spinner="Running 2D FFT blazed-grating & speckle simulation...", ttl=600)
def _cached_run_exp02(cfg_dict: dict, base_dict: dict):
    from b2_sim.common.config import SystemB2BaselineConfig

    return run_exp02(Exp02IlluminationConfig(**cfg_dict), SystemB2BaselineConfig(**base_dict))


res = _cached_run_exp02(cfg.model_dump(), baseline.model_dump())
diff = res.diffraction
sw = res.sweep
sp = res.speckle
bg = res.budget

# KPI Gate Banner
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(
        gate_badge_html("Blaze Efficiency", f"{diff.blaze_efficiency * 100:.2f}%", "> 60.0%", res.gate_statuses["blaze_efficiency"]),
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        gate_badge_html("Blaze Centroid", f"{diff.centroid_offset_deg:.4f}°", "< 0.05°", res.gate_statuses["centroid_offset"]),
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        gate_badge_html(f"Speckle C (N={sp.n_pulses})", f"{sp.speckle_contrast * 100:.2f}%", "< 1.50%", res.gate_statuses["speckle_contrast"]),
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        gate_badge_html("DMD Irradiance", f"{bg.dmd_irradiance_mw_cm2:.3f} mW/cm²", f"< {baseline.dmd_max_irradiance_mw_cm2:.1f}", res.gate_statuses["dmd_irradiance"]),
        unsafe_allow_html=True,
    )
with c5:
    st.markdown(
        gate_badge_html("Wafer Irradiance", f"{bg.wafer_irradiance_mw_cm2:.1f} mW/cm²", ">= 50.0", res.gate_statuses["wafer_irradiance"]),
        unsafe_allow_html=True,
    )

col_save, col_info = st.columns([1, 3], vertical_alignment="center")
with col_save:
    if st.button("Save artifact for downstream experiments", type="primary", width="stretch"):
        out_path = save_exp02_artifact(res, cfg)
        st.success(f"Saved `{out_path.name}`")
with col_info:
    st.caption(
        f"Parseval energy conservation error: `{diff.parseval_rel_err:.2e}` | "
        f"Optimal DPSS blaze angle: `{sw.optimal_angle_deg:.2f}°` (`{sw.optimal_dpss_eff * 100:.1f}%` capture)"
    )

# Row 1: 2D Far-Field Diffraction Order Map + Blaze Angle Sweep
r1c1, r1c2 = st.columns(2)
with r1c1:
    st.subheader("1. 2D far-field diffraction order map (log scale)")
    log_ff = np.log10(np.maximum(diff.far_field_intensity, 1e-8))
    cone_deg = float(np.degrees(np.arcsin(np.clip(cfg.na_obj, 0.0, 1.0))))
    ang_c = np.linspace(0.0, 2.0 * np.pi, 180)
    fig_ff = go.Figure()
    fig_ff.add_trace(
        go.Heatmap(
            x=diff.theta_x_deg,
            y=diff.theta_y_deg,
            z=log_ff,
            colorscale="Inferno",
            colorbar=dict(title="log₁₀(I)"),
        )
    )
    fig_ff.add_trace(
        go.Scatter(
            x=cone_deg * np.cos(ang_c),
            y=cone_deg * np.sin(ang_c),
            mode="lines",
            name=f"NA_obj = {cfg.na_obj:.3f} (±{cone_deg:.2f}°)",
            line=dict(color="#38bdf8", width=2.5),
        )
    )
    fig_ff.update_layout(
        xaxis_title="θ_x (deg)",
        yaxis_title="θ_y (deg)",
        yaxis_scaleanchor="x",
        height=420,
        margin=dict(l=40, r=20, t=20, b=40),
        legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig_ff, width="stretch")

with r1c2:
    st.subheader("2. Blaze efficiency vs. incident angle (DPSS vs. LED)")
    fig_sw = go.Figure()
    fig_sw.add_trace(go.Scatter(x=sw.angles_deg, y=sw.dpss_eff * 100.0, name="266 nm DPSS (Δλ=0.01 nm)", line=dict(color="#22c55e", width=2.5)))
    fig_sw.add_trace(go.Scatter(x=sw.angles_deg, y=sw.led_eff * 100.0, name="265 nm AlGaN LED (Δλ=12 nm)", line=dict(color="#ef4444", width=2.5, dash="dash")))
    if source_mode == "Custom Bandwidth":
        fig_sw.add_trace(go.Scatter(x=sw.angles_deg, y=sw.custom_eff * 100.0, name=f"Custom (Δλ={cfg.spectral_fwhm_nm:.2f} nm)", line=dict(color="#f59e0b", width=2.0)))
    fig_sw.add_hline(y=60.0, line_dash="dot", line_color="#94a3b8", annotation_text="60% Gate")
    fig_sw.add_vline(x=cfg.incident_angle_deg, line_dash="dot", line_color="#38bdf8", annotation_text=f"θ_in={cfg.incident_angle_deg:.2f}°")
    fig_sw.update_layout(
        xaxis_title="Incident angle θ_in (deg)",
        yaxis_title="Captured efficiency in NA_obj (%)",
        height=420,
        margin=dict(l=40, r=20, t=20, b=40),
        legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig_sw, width="stretch")

# Row 2: 2D Speckle Pattern + C(N) Convergence + Power Budget Waterfall
r2c1, r2c2, r2c3 = st.columns(3)
with r2c1:
    st.subheader("3a. Simulated wafer speckle map")
    fig_sp = go.Figure(
        data=go.Heatmap(
            z=sp.speckle_image,
            colorscale="Gray",
            zmin=0.75,
            zmax=1.25,
            colorbar=dict(title="I / μ"),
        )
    )
    fig_sp.update_layout(
        xaxis_title="Wafer X (px)",
        yaxis_title="Wafer Y (px)",
        yaxis_scaleanchor="x",
        height=360,
        margin=dict(l=30, r=10, t=20, b=30),
    )
    st.plotly_chart(fig_sp, width="stretch")

with r2c2:
    st.subheader("3b. Speckle contrast C(N) vs. 1/√N")
    fig_cn = go.Figure()
    fig_cn.add_trace(go.Scatter(x=sp.n_pulses_curve, y=sp.contrast_curve * 100.0, mode="lines+markers", name="Simulated C(N)", line=dict(color="#38bdf8", width=2.5)))
    fig_cn.add_trace(go.Scatter(x=sp.n_pulses_curve, y=sp.theory_curve * 100.0, mode="lines", name="C₁ / √N theory", line=dict(color="#f59e0b", dash="dash")))
    fig_cn.add_hline(y=1.5, line_dash="dot", line_color="#22c55e")
    fig_cn.add_annotation(
        x=0.98,
        xref="paper",
        y=float(np.log10(1.5)),
        yref="y",
        text="1.5% Gate",
        showarrow=False,
        xanchor="right",
        yanchor="bottom",
        font=dict(color="#22c55e", size=12),
    )
    fig_cn.update_layout(
        xaxis_title="Independent laser pulses N",
        yaxis_title="Speckle contrast C (%)",
        xaxis_type="log",
        yaxis_type="log",
        height=360,
        margin=dict(l=40, r=10, t=20, b=30),
        legend=dict(orientation="h", y=1.10),
    )
    st.plotly_chart(fig_cn, width="stretch")

with r2c3:
    st.subheader("4. Optical power waterfall (mW)")
    fig_wf = go.Figure(
        data=go.Bar(
            x=bg.stages,
            y=bg.power_mw,
            text=[f"{p:.2f} mW" for p in bg.power_mw],
            textposition="auto",
            marker_color=["#38bdf8", "#818cf8", "#22c55e", "#f59e0b"],
        )
    )
    fig_wf.update_layout(
        yaxis_title="Optical power (mW)",
        height=360,
        margin=dict(l=40, r=10, t=20, b=30),
    )
    st.plotly_chart(fig_wf, width="stretch")
