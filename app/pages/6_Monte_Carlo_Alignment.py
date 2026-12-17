"""Experiment 6: Monte Carlo Optomechanical Tolerancing & SVD Alignment Conditioning."""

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

from b2_sim.common.machine_profiles import safe_set_page_config
from b2_sim.common.plotting import gate_badge_html
from b2_sim.exp06_alignment_svd import Exp06Config, load_exp06_config, run_exp06, save_exp06_artifact

safe_set_page_config(page_title="Exp 6 — Monte Carlo & SVD Alignment", layout="wide")
st.title("Experiment 6: Monte Carlo Optomechanical Tolerancing & SVD Alignment Conditioning")
st.caption(
    "6-DOF CNC/kinematic perturbation Monte Carlo trials + SVD Jacobian conditioning + "
    "noisy 632.8 nm HeNe Tikhonov interferometric alignment recovery loop."
)

default_cfg = load_exp06_config()

with st.sidebar:
    st.header("Tolerancing & alignment parameters")
    n_mc = st.slider("Monte Carlo trials", 50, 1000, int(default_cfg.n_mc_trials), 50)
    decenter_um = st.slider("Decenter tolerance ±Δxy (µm)", 5.0, 100.0, float(default_cfg.decenter_tol_um), 5.0)
    spacing_um = st.slider("Spacing tolerance ±Δz (µm)", 5.0, 100.0, float(default_cfg.spacing_tol_um), 5.0)
    tilt_deg = st.slider("Tilt tolerance ±Δθ (°)", 0.002, 0.10, float(default_cfg.tilt_tol_deg), 0.002, format="%.3f")
    fig_err_nm = st.slider("Surface figure error (nm RMS)", 1.0, 25.0, float(default_cfg.figure_error_nm), 0.5)
    meas_noise_nm = st.slider("632.8 nm interferometer noise (nm)", 0.0, 15.0, float(default_cfg.interferometer_noise_nm), 0.5)
    tikhonov_lam = st.select_slider("Tikhonov damping λ_reg", options=[1e-5, 1e-4, 1e-3, 5e-3, 2e-2, 1e-1], value=float(default_cfg.tikhonov_lambda))
    active_comps = st.multiselect(
        "Active kinematic compensators (M1 fixed datum)",
        options=["M2", "Barrel_Z", "M1", "Barrel_XY_Tilt"],
        default=default_cfg.active_compensators,
    )

    cfg = Exp06Config(
        n_mc_trials=n_mc,
        decenter_tol_um=decenter_um,
        spacing_tol_um=spacing_um,
        tilt_tol_deg=tilt_deg,
        figure_error_nm=fig_err_nm,
        interferometer_noise_nm=meas_noise_nm,
        tikhonov_lambda=tikhonov_lam,
        active_compensators=active_comps or ["M2", "Barrel_Z"],
    )
    st.download_button(
        "Export config YAML",
        data=yaml.safe_dump(cfg.model_dump(), sort_keys=False),
        file_name="exp06_tolerancing_svd.yaml",
        mime="text/yaml",
        width="stretch",
    )


@st.cache_data(show_spinner="Running Monte Carlo tolerancing & SVD alignment loop...", ttl=600)
def _cached_exp06(cfg_dict: dict):
    return run_exp06(Exp06Config(**cfg_dict))


res = _cached_exp06(cfg.model_dump())

k1, k2, k3, k4 = st.columns(4)
k1.markdown(gate_badge_html("Post-Align Yield (<14.8 nm)", f"{res.yield_post_align_pct:.1f}%", "> 90.0%", res.gate_statuses["mc_yield"]), unsafe_allow_html=True)
k2.markdown(gate_badge_html("P95 Translation Stroke", f"{res.max_trans_stroke_p95_um:.1f} µm", "< 200 µm", res.gate_statuses["trans_stroke"]), unsafe_allow_html=True)
k3.markdown(gate_badge_html("P95 Tilt Stroke", f"{res.max_tilt_stroke_p95_deg:.4f}°", "< 0.10°", res.gate_statuses["tilt_stroke"]), unsafe_allow_html=True)
k4.markdown(gate_badge_html("SVD Condition κ(J)", f"{res.condition_number:.1f}", "< 100 (Well-Cond.)", res.gate_statuses["svd_cond"]), unsafe_allow_html=True)

c_sv, c_info = st.columns([1, 3], vertical_alignment="center")
with c_sv:
    if st.button("Save tolerance budget artifact", type="primary", width="stretch"):
        p = save_exp06_artifact(res, cfg)
        st.success(f"Saved `{p.name}`")
with c_info:
    st.caption(f"As-built yield before alignment: `{res.yield_as_built_pct:.1f}%` → Post-alignment yield: `{res.yield_post_align_pct:.1f}%` (median `{np.median(res.post_align_rms_nm):.2f} nm` RMS).")

r1c1, r1c2 = st.columns(2)
with r1c1:
    st.subheader("1. As-built vs. post-alignment RMS WFE CDF")
    x_ab = np.sort(res.as_built_rms_nm)
    x_pa = np.sort(res.post_align_rms_nm)
    y_cdf = np.linspace(0.0, 100.0, len(x_ab))
    fig_cdf = go.Figure()
    fig_cdf.add_trace(go.Scatter(x=x_ab, y=y_cdf, name="As-Built (Unaligned)", line=dict(color="#ef4444", width=2.2)))
    fig_cdf.add_trace(go.Scatter(x=x_pa, y=y_cdf, name="Post-Alignment (Tikhonov SVD)", line=dict(color="#22c55e", width=2.5)))
    fig_cdf.add_vline(x=cfg.wfe_yield_gate_nm, line_dash="dot", line_color="#38bdf8", annotation_text="λ/18 (14.8 nm)")
    fig_cdf.update_layout(xaxis_title="Max Field RMS WFE (nm)", yaxis_title="Cumulative Yield (%)", height=360, margin=dict(l=40, r=15, t=20, b=35), legend=dict(orientation="h", y=1.10))
    st.plotly_chart(fig_cdf, width="stretch")

with r1c2:
    st.subheader("2. Top-10 DOF Sensitivity Pareto (1σ impact)")
    fig_tor = go.Figure(
        data=go.Bar(
            x=res.tornado_sensitivities_nm[::-1],
            y=res.tornado_labels[::-1],
            orientation="h",
            marker_color="#f59e0b",
        )
    )
    fig_tor.update_layout(xaxis_title="RMS WFE Impact (nm)", height=360, margin=dict(l=120, r=15, t=20, b=35))
    st.plotly_chart(fig_tor, width="stretch")

r2c1, r2c2 = st.columns(2)
with r2c1:
    st.subheader("3. SVD singular value spectrum")
    fig_svd = go.Figure(data=go.Bar(x=[f"σ_{i+1}" for i in range(len(res.singular_values))], y=res.singular_values, marker_color="#38bdf8"))
    fig_svd.update_layout(yaxis_title="Singular value", yaxis_type="log", height=320, margin=dict(l=45, r=15, t=20, b=35))
    st.plotly_chart(fig_svd, width="stretch")

with r2c2:
    st.subheader("4. Multi-iteration alignment convergence")
    fig_it = go.Figure(data=go.Scatter(x=list(range(len(res.iter_convergence_rms_nm))), y=res.iter_convergence_rms_nm, mode="lines+markers", line=dict(color="#22c55e", width=2.5)))
    fig_it.add_hline(y=cfg.wfe_yield_gate_nm, line_dash="dot", line_color="#38bdf8", annotation_text="14.8 nm Gate")
    fig_it.update_layout(xaxis_title="Alignment iteration", yaxis_title="Mean RMS WFE (nm)", height=320, margin=dict(l=45, r=15, t=20, b=35))
    st.plotly_chart(fig_it, width="stretch")
