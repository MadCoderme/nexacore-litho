"""Experiment 3: Vector Partially Coherent Aerial Image & Bossung Process-Window Suite."""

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

from b2_sim.common.config import Exp03AerialBossungConfig, load_exp03_config, load_system_baseline
from b2_sim.common.machine_profiles import render_lab_machine_context_callout, safe_set_page_config
from b2_sim.common.plotting import SEM_COLORSCALE, gate_badge_html, synthesize_sem_image
from b2_sim.exp03_vector_aerial import run_exp03, save_exp03_artifact

safe_set_page_config(page_title="Exp 3 — Vector Aerial & Bossung", layout="wide")
st.title("Experiment 3: Vector Partially Coherent Aerial Image & Bossung Process Window")
st.caption(
    "PyTorch-accelerated Vector Abbe engine (266 nm, dry NA = 0.65) with Richards-Wolf polarization tensors, "
    "Dual-DMD programmable pupil illumination (SMO), Bossung curves, and Dense + Isolated overlap ED windows."
)
render_lab_machine_context_callout()

baseline = load_system_baseline()
default_cfg = load_exp03_config()

with st.sidebar:
    st.header("Source, pupil & pattern")
    if st.button("Reset to B2 baseline", width="stretch"):
        st.rerun()

    source_mode = st.segmented_control(
        "Dual-DMD pupil source",
        options=["Conventional", "Annular", "Quasar", "X-Dipole", "Y-Dipole"],
        default=default_cfg.source_mode,
    ) or default_cfg.source_mode

    sigma_out = st.slider("Outer coherence σ_out", 0.20, 0.95, float(default_cfg.sigma_out), 0.02)
    sigma_in = st.slider(
        "Inner coherence σ_in",
        0.0,
        max(0.05, float(sigma_out) - 0.05),
        min(float(default_cfg.sigma_in), max(0.05, float(sigma_out) - 0.05)),
        0.02,
    )
    opening_angle_deg = st.slider("Quasar / Dipole opening angle (°)", 15.0, 60.0, float(default_cfg.opening_angle_deg), 5.0)
    polarization = st.segmented_control(
        "Polarization",
        options=["Unpolarized", "TE", "TM"],
        default=default_cfg.polarization if default_cfg.polarization in ("Unpolarized", "TE", "TM") else "TE",
    ) or "TE"
    imaging_model = st.segmented_control(
        "Imaging physics",
        options=["Vector", "Scalar"],
        default=default_cfg.imaging_model,
    ) or "Vector"

    st.divider()
    pupil_mode = st.selectbox(
        "Pupil aberration source",
        options=["Ideal", "Target-Spec B2 (<13.3 nm)", "Loaded Exp 1 Pupil"],
        index=["Ideal", "Target-Spec B2 (<13.3 nm)", "Loaded Exp 1 Pupil"].index(default_cfg.pupil_mode),
    )
    exp01_field_idx = 4
    if pupil_mode == "Loaded Exp 1 Pupil":
        exp01_field_idx = st.slider("Exp 1 field index (0–8, 4=center)", 0, 8, 4, 1)

    with st.expander("Manual Zernike overrides (nm)", expanded=False):
        z4_nm = st.slider("Z4 Defocus (nm)", -40.0, 40.0, 0.0, 1.0)
        z5_nm = st.slider("Z5 Astigmatism 0° (nm)", -40.0, 40.0, 0.0, 1.0)
        z6_nm = st.slider("Z6 Astigmatism 45° (nm)", -40.0, 40.0, 0.0, 1.0)
        z7_nm = st.slider("Z7 X-Coma (nm)", -40.0, 40.0, 0.0, 1.0)
        z8_nm = st.slider("Z8 Y-Coma (nm)", -40.0, 40.0, 0.0, 1.0)
        z9_nm = st.slider("Z9 Primary Spherical (nm)", -40.0, 40.0, 0.0, 1.0)
    manual_z = {4: z4_nm, 5: z5_nm, 6: z6_nm, 7: z7_nm, 8: z8_nm, 9: z9_nm}

    st.divider()
    pattern_type = st.selectbox(
        "Test pattern",
        options=["Dense L/S", "Isolated Line", "2D Contacts", "Nested L-Bars"],
        index=0,
    )
    target_cd_nm = st.slider("Target CD (nm)", 90.0, 250.0, float(default_cfg.target_cd_nm), 5.0)
    pitch_ratio = st.slider("Pitch / CD ratio", 1.8, 5.0, float(default_cfg.pitch_ratio), 0.2)
    defocus_nm = st.slider("Defocus Δz (nm)", -500.0, 500.0, float(default_cfg.defocus_nm), 25.0)
    resist_threshold = st.slider("Resist threshold / dose", 0.15, 0.60, float(default_cfg.resist_threshold), 0.01)
    sem_view = st.toggle("Simulated Top-Down SEM view", value=False)
    high_res = st.toggle("High-res publication grid (512×512)", value=False)

    cfg = Exp03AerialBossungConfig(
        wavelength_nm=float(baseline.wavelength_nm),
        na_image=float(baseline.na_image),
        source_mode=source_mode,
        sigma_in=float(sigma_in),
        sigma_out=float(sigma_out),
        opening_angle_deg=float(opening_angle_deg),
        polarization=polarization,
        imaging_model=imaging_model,
        pupil_mode=pupil_mode,
        pattern_type=pattern_type,
        target_cd_nm=float(target_cd_nm),
        pitch_ratio=float(pitch_ratio),
        defocus_nm=float(defocus_nm),
        resist_threshold=float(resist_threshold),
    )

    st.download_button(
        "Export config YAML",
        data=yaml.safe_dump(cfg.model_dump(), sort_keys=False),
        file_name="exp03_aerial_bossung.yaml",
        mime="text/yaml",
        width="stretch",
    )


@st.cache_data(show_spinner="Running PyTorch Vector Abbe & Bossung sweep...", ttl=600)
def _cached_run_exp03(cfg_dict: dict, manual_z_items: tuple[tuple[int, float], ...], field_idx: int, hi_res: bool):
    return run_exp03(
        Exp03AerialBossungConfig(**cfg_dict),
        manual_zernike_nm=dict(manual_z_items),
        exp01_field_idx=field_idx,
        high_res=hi_res,
    )


res = _cached_run_exp03(cfg.model_dump(), tuple(sorted(manual_z.items())), exp01_field_idx, high_res)
ed = res.ed_window
boss = res.bossung

# Live KPI Gate Banner
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(gate_badge_html("NILS", f"{res.nils:.2f}", "> 2.00", res.gate_statuses["nils"]), unsafe_allow_html=True)
with k2:
    st.markdown(gate_badge_html("Michelson Contrast", f"{res.contrast:.3f}", "> 0.450", res.gate_statuses["contrast"]), unsafe_allow_html=True)
with k3:
    st.markdown(gate_badge_html("Overlap DoF", f"{ed.overlap_dof_nm:.0f} nm", ">= 250 nm", res.gate_statuses["dof"]), unsafe_allow_html=True)
with k4:
    st.markdown(gate_badge_html("Exposure Latitude", f"{ed.overlap_el_pct:.1f}%", ">= 8.0%", res.gate_statuses["el"]), unsafe_allow_html=True)
with k5:
    cd_err = abs(res.measured_cd_nm - cfg.target_cd_nm)
    cd_status = "PASS" if cd_err <= 0.10 * cfg.target_cd_nm else ("MARGINAL" if cd_err <= 0.15 * cfg.target_cd_nm else "FAIL")
    st.markdown(
        gate_badge_html("Measured CD", f"{res.measured_cd_nm:.1f} nm", f"{cfg.target_cd_nm:.0f} ±10%", cd_status),
        unsafe_allow_html=True,
    )

col_sv, col_meta = st.columns([1, 3], vertical_alignment="center")
with col_sv:
    if st.button("Save artifact for downstream experiments", type="primary", width="stretch"):
        out_p = save_exp03_artifact(res, cfg)
        st.success(f"Saved `{out_p.name}`")
with col_meta:
    k1_eff = cfg.target_cd_nm * cfg.na_image / cfg.wavelength_nm
    st.caption(
        f"Effective k₁ = `{k1_eff:.3f}` | Pupil RMS WFE = `{res.pupil_rms_nm:.1f} nm` ({cfg.pupil_mode}) | "
        f"Model = `{cfg.imaging_model}` ({cfg.polarization})"
    )

# Row 1: 2D Pupil Source Shape + 2D Aerial/SEM Image + 1D Cross-Section
r1c1, r1c2, r1c3 = st.columns([1, 1.35, 1.25])
with r1c1:
    st.subheader("1a. Dual-DMD pupil source S(s_x, s_y)")
    s_ax = np.linspace(-1.0, 1.0, res.source_map.shape[0])
    ang = np.linspace(0.0, 2.0 * np.pi, 180)
    fig_s = go.Figure()
    fig_s.add_trace(go.Heatmap(x=s_ax, y=s_ax, z=res.source_map, colorscale="Blues", showscale=False))
    fig_s.add_trace(go.Scatter(x=np.cos(ang), y=np.sin(ang), mode="lines", line=dict(color="#94a3b8", dash="dot"), showlegend=False))
    fig_s.update_layout(
        xaxis_title="σ_x",
        yaxis_title="σ_y",
        yaxis_scaleanchor="x",
        height=380,
        margin=dict(l=35, r=10, t=20, b=35),
    )
    st.plotly_chart(fig_s, width="stretch")

with r1c2:
    st.subheader("1b. Simulated Top-Down SEM" if sem_view else "1b. 2D aerial image & resist contour")
    if sem_view:
        z_img = synthesize_sem_image(res.aerial_image, threshold=cfg.resist_threshold)
        cscale = SEM_COLORSCALE
        cbar_title = "SE Signal"
    else:
        z_img = res.aerial_image
        cscale = "Magma"
        cbar_title = "Intensity"

    fig_a = go.Figure()
    fig_a.add_trace(go.Heatmap(x=res.x_nm, y=res.x_nm, z=z_img, colorscale=cscale, colorbar=dict(title=cbar_title)))
    fig_a.add_trace(
        go.Contour(
            x=res.x_nm,
            y=res.x_nm,
            z=res.aerial_image,
            contours=dict(start=cfg.resist_threshold, end=cfg.resist_threshold, size=0.01, coloring="none"),
            line=dict(color="#22c55e", width=2.0),
            showscale=False,
            name="Resist contour",
        )
    )
    fig_a.update_layout(
        xaxis_title="Wafer X (nm)",
        yaxis_title="Wafer Y (nm)",
        yaxis_scaleanchor="x",
        height=380,
        margin=dict(l=35, r=10, t=20, b=35),
    )
    st.plotly_chart(fig_a, width="stretch")

with r1c3:
    st.subheader("2. 1D intensity cross-section")
    fig_1d = go.Figure()
    fig_1d.add_trace(go.Scatter(x=res.x_nm, y=res.mask[res.mask.shape[0] // 2, :], name="Target mask", line=dict(color="#64748b", dash="dot")))
    fig_1d.add_trace(go.Scatter(x=res.x_nm, y=res.slice_1d, name="Aerial I(x)", line=dict(color="#38bdf8", width=2.5)))
    fig_1d.add_hline(y=cfg.resist_threshold, line_dash="dash", line_color="#22c55e", annotation_text=f"Th={cfg.resist_threshold:.2f}")
    fig_1d.update_layout(
        xaxis_title="Wafer X (nm)",
        yaxis_title="Normalized intensity",
        height=380,
        margin=dict(l=40, r=10, t=20, b=35),
        legend=dict(orientation="h", y=1.10),
    )
    st.plotly_chart(fig_1d, width="stretch")

# Row 2: Bossung Curves + Overlap ED Process Window
r2c1, r2c2 = st.columns(2)
with r2c1:
    st.subheader("3. Bossung curve family (CD vs. defocus)")
    fig_b = go.Figure()
    colors = ["#ef4444", "#f97316", "#22c55e", "#38bdf8", "#a855f7"]
    for i, d_pct in enumerate(boss.dose_offsets_pct):
        fig_b.add_trace(
            go.Scatter(
                x=boss.defocus_nm,
                y=boss.cd_matrix_nm[i, :],
                mode="lines+markers",
                name=f"Dose {d_pct:+.0f}%",
                line=dict(color=colors[i % len(colors)], width=2.2),
            )
        )
    fig_b.add_hline(y=cfg.target_cd_nm * (1.0 + cfg.cd_tol_pct / 100.0), line_dash="dot", line_color="#94a3b8", annotation_text="+10% CD")
    fig_b.add_hline(y=cfg.target_cd_nm * (1.0 - cfg.cd_tol_pct / 100.0), line_dash="dot", line_color="#94a3b8", annotation_text="-10% CD")
    fig_b.update_layout(
        xaxis_title="Defocus Δz (nm)",
        yaxis_title="Measured CD (nm)",
        height=380,
        margin=dict(l=45, r=15, t=20, b=40),
        legend=dict(orientation="h", y=1.10),
    )
    st.plotly_chart(fig_b, width="stretch")

with r2c2:
    st.subheader("4. Overlap Exposure-Defocus (ED) process window")
    fig_ed = go.Figure()
    fig_ed.add_trace(go.Scatter(x=ed.defocus_nm, y=ed.dose_max_dense_pct, name="Dense L/S (+10% CD)", line=dict(color="#38bdf8", width=2)))
    fig_ed.add_trace(go.Scatter(x=ed.defocus_nm, y=ed.dose_min_dense_pct, name="Dense L/S (-10% CD)", line=dict(color="#38bdf8", width=2, dash="dash")))
    fig_ed.add_trace(go.Scatter(x=ed.defocus_nm, y=ed.dose_max_iso_pct, name="Iso Line (+10% CD)", line=dict(color="#f59e0b", width=2)))
    fig_ed.add_trace(go.Scatter(x=ed.defocus_nm, y=ed.dose_min_iso_pct, name="Iso Line (-10% CD)", line=dict(color="#f59e0b", width=2, dash="dash")))

    if ed.overlap_dof_nm > 0 and ed.overlap_el_pct > 0:
        x0, x1 = ed.rect_defocus_bounds_nm
        y0, y1 = ed.rect_dose_bounds_pct
        fig_ed.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            line=dict(color="#22c55e", width=2.5),
            fillcolor="rgba(34, 197, 94, 0.22)",
        )
        fig_ed.add_annotation(
            x=0.5 * (x0 + x1),
            y=0.5 * (y0 + y1),
            text=f"DoF = {ed.overlap_dof_nm:.0f} nm<br>EL = {ed.overlap_el_pct:.1f}%",
            showarrow=False,
            font=dict(color="#f8fafc", size=12),
        )

    fig_ed.update_layout(
        xaxis_title="Defocus Δz (nm)",
        yaxis_title="Dose offset (%)",
        height=380,
        margin=dict(l=45, r=15, t=20, b=40),
        legend=dict(orientation="h", y=1.10),
    )
    st.plotly_chart(fig_ed, width="stretch")
