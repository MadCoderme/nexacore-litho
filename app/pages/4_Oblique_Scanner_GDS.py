"""Experiment 4: Oblique Continuous-Scanning (OS3L) & Error-Injection Simulator."""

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

from b2_sim.common.config import Exp04ObliqueScanConfig, load_exp04_config, load_system_baseline
from b2_sim.common.gds_library import AVAILABLE_LAYOUTS
from b2_sim.common.machine_profiles import render_lab_machine_context_callout, safe_set_page_config
from b2_sim.common.plotting import SEM_COLORSCALE, gate_badge_html, synthesize_sem_image
from b2_sim.exp04_oblique_scanner import run_exp04, save_exp04_artifacts
from b2_sim.exp04_oblique_scanner.scanner import DMD_PRESETS

safe_set_page_config(page_title="Exp 4 — OS³L Oblique Scanner & GDS", layout="wide")
st.title("Experiment 4: Oblique Continuous-Scanning (OS³L) & Error-Injection Simulator")
st.caption(
    "Tilting the DMD by α = arctan(1/K) and strobing on sub-50 nm encoder ticks defeats 216 nm/pixel DMD quantization, "
    "eliminates swath stitch seams, heals dead micromirrors, and cuts 10×10 mm die write time from ~48 min to < 5 min."
)
render_lab_machine_context_callout()

baseline = load_system_baseline()
default_cfg = load_exp04_config()

with st.sidebar:
    st.header("GDSII layout & OS³L parameters")
    if st.button("Reset to B2 baseline", width="stretch"):
        st.rerun()

    layout_name = st.selectbox(
        "GDSII test vehicle",
        options=list(AVAILABLE_LAYOUTS),
        index=list(AVAILABLE_LAYOUTS).index(default_cfg.layout_name) if default_cfg.layout_name in AVAILABLE_LAYOUTS else 0,
    )
    uploaded_gds = st.file_uploader("Or upload custom .gds file", type=["gds", "gdsii"])
    custom_bytes = uploaded_gds.read() if uploaded_gds is not None else None

    st.divider()
    source_options = ["Quasar", "Annular", "Conventional", "X-Dipole", "Y-Dipole"]
    source_mode = st.selectbox(
        "Dual-DMD illumination (OAI)",
        options=source_options,
        index=source_options.index(default_cfg.source_mode) if default_cfg.source_mode in source_options else 0,
    )
    st.divider()
    st.subheader("Hardware DMD & FPGA timing")
    preset_keys = list(DMD_PRESETS.keys())
    dmd_preset = st.selectbox(
        "Hardware DMD modulator",
        options=preset_keys,
        index=preset_keys.index(default_cfg.dmd_preset) if default_cfg.dmd_preset in preset_keys else 0,
    )
    preset_pitch_um, preset_max_khz = DMD_PRESETS[dmd_preset]
    if dmd_preset == "Custom Modulator":
        dmd_max_khz = st.slider("Custom DMD max frame rate (kHz)", 1.0, 60.0, float(default_cfg.dmd_max_rate_khz), 0.5)
    else:
        dmd_max_khz = float(preset_max_khz)
    fpga_lat_us = st.slider("FPGA trigger sync latency (µs)", 0.05, 3.0, float(default_cfg.fpga_sync_latency_us), 0.05)

    if "exp04_scan_speed" not in st.session_state:
        st.session_state["exp04_scan_speed"] = float(default_cfg.scan_speed_mm_s)
    if st.button("Auto-cap scan speed to DMD limit", width="stretch"):
        native_nm = (preset_pitch_um * 1000.0) / float(baseline.demagnification)
        # Cap to 90% of max DMD frame rate for comfortable hardware margin
        v_safe = round(0.90 * dmd_max_khz * native_nm / 1e3, 2)
        st.session_state["exp04_scan_speed"] = float(np.clip(v_safe, 0.5, 20.0))
        st.rerun()

    oblique_k = st.select_slider("Oblique scan factor K (α = arctan(1/K))", options=[2, 4, 8, 16, 32], value=int(default_cfg.oblique_k))
    encoder_jitter_nm = st.slider("Encoder trigger jitter σ_enc (nm)", 0.0, 40.0, float(default_cfg.encoder_jitter_nm), 1.0)
    dead_mirror_rate_pct = st.slider("Dead micromirror rate (%)", 0.0, 2.0, float(default_cfg.dead_mirror_rate_pct), 0.05, format="%.2f")
    laser_pulse_noise_pct = st.slider("Laser pulse energy noise (%)", 0.0, 8.0, float(default_cfg.laser_pulse_noise_pct), 0.25)
    scan_speed_mm_s = st.slider("Continuous scan speed (mm/s)", 0.5, 20.0, key="exp04_scan_speed", step=0.25)
    resist_threshold = st.slider("Resist dose threshold", 0.15, 0.55, float(default_cfg.resist_threshold), 0.02)
    sem_view = st.toggle("Simulated Top-Down SEM view", value=True)

    cfg = Exp04ObliqueScanConfig(
        wavelength_nm=float(baseline.wavelength_nm),
        na_image=float(baseline.na_image),
        demagnification=float(baseline.demagnification),
        dmd_pitch_um=float(preset_pitch_um),
        dmd_preset=dmd_preset,
        dmd_max_rate_khz=float(dmd_max_khz),
        fpga_sync_latency_us=float(fpga_lat_us),
        oblique_k=int(oblique_k),
        layout_name=uploaded_gds.name if uploaded_gds is not None else layout_name,
        source_mode=source_mode,  # type: ignore[arg-type]
        sigma_in=float(default_cfg.sigma_in),
        sigma_out=float(default_cfg.sigma_out),
        opening_angle_deg=float(default_cfg.opening_angle_deg),
        encoder_jitter_nm=float(encoder_jitter_nm),
        dead_mirror_rate_pct=float(dead_mirror_rate_pct),
        laser_pulse_noise_pct=float(laser_pulse_noise_pct),
        scan_speed_mm_s=float(scan_speed_mm_s),
        resist_threshold=float(resist_threshold),
    )

    st.download_button(
        "Export config YAML",
        data=yaml.safe_dump(cfg.model_dump(), sort_keys=False),
        file_name="exp04_oblique_scan.yaml",
        mime="text/yaml",
        width="stretch",
    )


@st.cache_data(show_spinner="Compiling OS³L oblique frames & running Vector Abbe imaging...", ttl=600)
def _cached_run_exp04(cfg_dict: dict, gds_bytes_in: bytes | None):
    return run_exp04(Exp04ObliqueScanConfig(**cfg_dict), custom_gds_bytes=gds_bytes_in)


res = _cached_run_exp04(cfg.model_dump(), custom_bytes)
tp = res.throughput

# Live KPI Gate Banner
k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    st.markdown(
        gate_badge_html("Virtual Address Grid", f"{tp.virtual_grid_nm:.1f} nm", "< 54.0 nm", res.gate_statuses["virtual_grid"]),
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        gate_badge_html("Blank Dose Ripple", f"{res.blank_field_ripple_pct:.3f}%", "< 0.50%", res.gate_statuses["blank_ripple"]),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        gate_badge_html("10×10 mm Write Time", f"{tp.oblique_write_time_min:.2f} min", "< 5.0 min", res.gate_statuses["write_time"]),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        gate_badge_html("OS³L Mean EPE", f"{res.oblique_epe_rms_nm:.1f} nm", "< 20.0 nm", res.gate_statuses["oblique_epe"]),
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        gate_badge_html(
            "Topology / Bridging",
            f"{res.oblique_fg_count} fg / {res.oblique_hole_count} holes",
            f"Target: {res.target_fg_count} fg / {res.target_hole_count} holes",
            res.gate_statuses["topology"],
        ),
        unsafe_allow_html=True,
    )
with k6:
    st.markdown(
        gate_badge_html(
            "Hardware DMD / FPGA",
            f"{tp.required_dmd_rate_khz:.1f} / {tp.dmd_max_rate_khz:.1f} kHz",
            f"FPGA: {tp.fpga_sync_error_nm:.2f} nm | {tp.pulses_per_pixel_dwell:.1f} pls/px",
            res.gate_statuses["dmd_timing"],
        ),
        unsafe_allow_html=True,
    )

col_sv, col_gds, col_info = st.columns([1.2, 1.0, 2.5], vertical_alignment="center")
with col_sv:
    if st.button("Save artifacts for downstream experiments", type="primary", width="stretch"):
        p_npy, p_json = save_exp04_artifacts(res, cfg)
        st.success(f"Saved `{p_npy.name}` & `{p_json.name}`")
with col_gds:
    st.download_button(
        "Download GDSII (.gds)",
        data=res.gds_bytes,
        file_name=f"{cfg.layout_name.lower().replace(' ', '_').replace('/', '_')}.gds",
        mime="application/octet-stream",
        width="stretch",
    )
with col_info:
    st.caption(
        f"Native DMD pixel at wafer: `{tp.native_pixel_nm:.0f} nm` | Oblique tilt α = `{tp.tilt_angle_deg:.2f}°` | "
        f"Throughput speedup: `{tp.speedup_factor:.1f}×` (`{tp.n_swaths}` swaths)"
    )

# Row 1: 3-Panel Side-by-Side Visual Comparison
st.subheader("1. Target GDSII vs. static step-and-stitch (216 nm/px) vs. oblique continuous scan (OS³L)")
p1, p2, p3 = st.columns(3)


def _render_litho_panel(z_dose: np.ndarray, title: str, show_contour: bool = True) -> go.Figure:
    if sem_view and show_contour:
        z_disp = synthesize_sem_image(1.0 - z_dose, threshold=1.0 - cfg.resist_threshold)
        cscale = SEM_COLORSCALE
    else:
        z_disp = z_dose
        cscale = "Magma" if show_contour else "Gray"

    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=res.x_nm, y=res.x_nm, z=z_disp, colorscale=cscale, showscale=False))
    if show_contour:
        fig.add_trace(
            go.Contour(
                x=res.x_nm,
                y=res.x_nm,
                z=z_dose,
                contours=dict(start=cfg.resist_threshold, end=cfg.resist_threshold, size=0.01, coloring="none"),
                line=dict(color="#22c55e", width=1.8),
                showscale=False,
            )
        )
    fig.update_layout(
        title=dict(text=title, font=dict(size=13)),
        xaxis_title="X (nm)",
        yaxis_title="Y (nm)",
        yaxis_scaleanchor="x",
        height=370,
        margin=dict(l=30, r=10, t=35, b=35),
    )
    return fig


with p1:
    st.plotly_chart(_render_litho_panel(res.target_mask, "Target GDSII layout", show_contour=False), width="stretch")
with p2:
    st.plotly_chart(_render_litho_panel(res.static_dose_map, f"Static step-and-stitch (IoU={res.static_iou:.3f})", show_contour=True), width="stretch")
with p3:
    st.plotly_chart(_render_litho_panel(res.oblique_dose_map, f"Oblique OS³L K={cfg.oblique_k} (IoU={res.oblique_iou:.3f})", show_contour=True), width="stretch")

# Row 2: Throughput Bar Chart + 1D Cross-Section Comparison
r2c1, r2c2 = st.columns([1, 1.5])
with r2c1:
    st.subheader("2. 10×10 mm die write time (min)")
    fig_tp = go.Figure(
        data=go.Bar(
            x=["Static Step-and-Stitch", f"Oblique OS³L ({cfg.scan_speed_mm_s:.1f} mm/s)"],
            y=[tp.static_write_time_min, tp.oblique_write_time_min],
            text=[f"{tp.static_write_time_min:.1f} min", f"{tp.oblique_write_time_min:.2f} min"],
            textposition="auto",
            marker_color=["#ef4444", "#22c55e"],
        )
    )
    fig_tp.add_hline(y=5.0, line_dash="dot", line_color="#94a3b8", annotation_text="5 min Gate")
    fig_tp.update_layout(yaxis_title="Write time (min)", height=340, margin=dict(l=40, r=15, t=20, b=35))
    st.plotly_chart(fig_tp, width="stretch")

with r2c2:
    st.subheader("3. Horizontal dose cross-section (Y = 0 nm)")
    mid = res.target_mask.shape[0] // 2
    fig_cs = go.Figure()
    fig_cs.add_trace(go.Scatter(x=res.x_nm, y=res.target_mask[mid, :], name="Target GDSII", line=dict(color="#64748b", dash="dot")))
    fig_cs.add_trace(go.Scatter(x=res.x_nm, y=res.static_dose_map[mid, :], name="Static 216 nm stitch", line=dict(color="#ef4444", width=2.0)))
    fig_cs.add_trace(go.Scatter(x=res.x_nm, y=res.oblique_dose_map[mid, :], name=f"Oblique OS³L (K={cfg.oblique_k})", line=dict(color="#22c55e", width=2.5)))
    fig_cs.add_hline(y=cfg.resist_threshold, line_dash="dash", line_color="#38bdf8", annotation_text=f"Th={cfg.resist_threshold:.2f}")
    fig_cs.update_layout(
        xaxis_title="Wafer X (nm)",
        yaxis_title="Normalized dose",
        height=340,
        margin=dict(l=40, r=15, t=20, b=35),
        legend=dict(orientation="h", y=1.10),
    )
    st.plotly_chart(fig_cs, width="stretch")
