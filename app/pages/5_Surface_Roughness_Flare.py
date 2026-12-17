"""Experiment 5: Mirror Surface Roughness (MSF/HSF) & Optical Flare RFQ."""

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
from b2_sim.exp05_msf_flare import Exp05Config, load_exp05_config, run_exp05, save_exp05_artifact

safe_set_page_config(page_title="Exp 5 — Surface Roughness & Flare RFQ", layout="wide")
st.title("Experiment 5: Mirror Surface Roughness (MSF/HSF) & Optical Flare RFQ")
st.caption(
    "Rayleigh-Rice Total Integrated Scatter (TIS), synthetic SPDT vs. MRF Zerodur PSD height maps, "
    "Kirk dark-box flare simulation, and 140 nm Dense L/S NILS degradation."
)

default_cfg = load_exp05_config()

with st.sidebar:
    st.header("Mirror polish & scatter parameters")
    preset = st.segmented_control(
        "Polishing process",
        options=["MRF Superpolished Zerodur", "SPDT Electroless-Nickel", "Custom"],
        default=default_cfg.polish_process,
    ) or default_cfg.polish_process

    if preset == "MRF Superpolished Zerodur":
        msf_def, hsf_def, rip_def = 0.45, 0.25, 0.0
    elif preset == "SPDT Electroless-Nickel":
        msf_def, hsf_def, rip_def = 2.8, 1.6, 1.2
    else:
        msf_def, hsf_def, rip_def = default_cfg.msf_rms_nm, default_cfg.hsf_rms_nm, default_cfg.spdt_ripple_nm

    n_mirrors = st.slider("Number of reflective mirrors", 2, 5, int(default_cfg.n_mirrors), 1)
    msf_rms_nm = st.slider("Mid-Spatial Frequency (MSF) RMS (nm)", 0.10, 6.0, float(msf_def), 0.05)
    hsf_rms_nm = st.slider("High-Spatial Frequency (HSF) RMS (nm)", 0.05, 4.0, float(hsf_def), 0.05)
    psd_slope = st.slider("Fractal PSD slope", 1.4, 3.5, float(default_cfg.psd_slope), 0.1)
    spdt_ripple_nm = st.slider("SPDT periodic turning ripple (nm)", 0.0, 3.0, float(rip_def), 0.1)
    ghost_flare_pct = st.slider("Catadioptric AR ghost flare (%)", 0.0, 0.5, float(default_cfg.ghost_flare_pct), 0.01)

    cfg = Exp05Config(
        polish_process=preset,
        n_mirrors=n_mirrors,
        msf_rms_nm=msf_rms_nm,
        hsf_rms_nm=hsf_rms_nm,
        psd_slope=psd_slope,
        spdt_ripple_nm=spdt_ripple_nm,
        ghost_flare_pct=ghost_flare_pct,
    )
    st.download_button(
        "Export config YAML",
        data=yaml.safe_dump(cfg.model_dump(), sort_keys=False),
        file_name="exp05_msf_flare.yaml",
        mime="text/yaml",
        width="stretch",
    )


@st.cache_data(show_spinner="Computing PSD scatter & Kirk dark-box flare...", ttl=600)
def _cached_exp05(cfg_dict: dict):
    return run_exp05(Exp05Config(**cfg_dict))


res = _cached_exp05(cfg.model_dump())

k1, k2, k3, k4 = st.columns(4)
k1.markdown(gate_badge_html("Kirk Dark-Box Flare", f"{res.kirk_flare_pct:.3f}%", "< 2.50%", res.gate_statuses["kirk_flare"]), unsafe_allow_html=True)
k2.markdown(gate_badge_html("140 nm NILS Degradation", f"{res.nils_degradation_pct:.2f}%", "< 8.0%", res.gate_statuses["nils_degradation"]), unsafe_allow_html=True)
k3.markdown(gate_badge_html("Per-Mirror TIS (Num / Ana)", f"{res.tis_per_mirror_numerical_pct:.3f}% / {res.tis_per_mirror_analytical_pct:.3f}%", "Rayleigh-Rice", "PASS"), unsafe_allow_html=True)
k4.markdown(gate_badge_html("Derived RFQ Max σ / Mirror", f"<= {res.max_allowed_sigma_per_mirror_nm:.2f} nm", "MRF Zerodur Spec", "PASS"), unsafe_allow_html=True)

c_sv, c_note = st.columns([1, 3], vertical_alignment="center")
with c_sv:
    if st.button("Save RFQ artifact", type="primary", width="stretch"):
        p = save_exp05_artifact(res, cfg)
        st.success(f"Saved `{p.name}`")
with c_note:
    st.caption(f"SPDT Electroless-Nickel (3.0 nm RMS) reference flare: `{res.spdt_comparison_flare_pct:.2f}%` (FAIL) vs. current `{res.kirk_flare_pct:.2f}%`.")

r1c1, r1c2, r1c3 = st.columns(3)
with r1c1:
    st.subheader("1. Synthetic mirror roughness map (nm)")
    fig_h = go.Figure(data=go.Heatmap(z=res.height_map_nm, colorscale="RdBu", colorbar=dict(title="h (nm)")))
    fig_h.update_layout(yaxis_scaleanchor="x", height=360, margin=dict(l=25, r=10, t=20, b=25))
    st.plotly_chart(fig_h, width="stretch")
with r1c2:
    st.subheader("2. 1D Radial PSD (log-log)")
    fig_p = go.Figure(data=go.Scatter(x=res.psd_freq_inv_mm, y=res.psd_1d_nm2_mm2, mode="lines", line=dict(color="#38bdf8", width=2.5)))
    fig_p.update_layout(xaxis_title="Spatial freq (1/mm)", yaxis_title="PSD (nm²·mm²)", xaxis_type="log", yaxis_type="log", height=360, margin=dict(l=45, r=10, t=20, b=35))
    st.plotly_chart(fig_p, width="stretch")
with r1c3:
    st.subheader("3. Kirk dark-box flare simulation")
    fig_k = go.Figure(data=go.Heatmap(z=res.kirk_box_image, colorscale="Magma", zmin=0.0, zmax=1.0, colorbar=dict(title="I")))
    fig_k.update_layout(yaxis_scaleanchor="x", height=360, margin=dict(l=25, r=10, t=20, b=25))
    st.plotly_chart(fig_k, width="stretch")
