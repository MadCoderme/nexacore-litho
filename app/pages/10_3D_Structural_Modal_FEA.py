"""Experiment 10: 3D Structural Gravity, Modal & Random Vibration FEA (scikit-fem)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from b2_sim.common.machine_profiles import safe_set_page_config
from b2_sim.common.plotting import gate_badge_html
from b2_sim.exp10_structural_fea import (
    Exp10StructuralConfig,
    STATION_NAMES,
    load_exp10_config,
    run_cantilever_beam_benchmark,
    run_structural_fea,
    save_exp10_artifact,
)

safe_set_page_config(page_title="Exp 10 — 3D Structural & Modal FEA", layout="wide")
st.title("Experiment 10: 3D structural gravity, modal & random vibration FEA")
st.caption(
    "True 3D hexahedral finite-element elasticity and generalized modal eigensolver (scikit-fem) "
    "anchored to b2_machine_master_spec.json. Evaluates 1g gravity sag, elastic structural resonances (>120 Hz), "
    "and VC-class floor + ULPA fan random vibration (<10 nm RMS)."
)

default_cfg = load_exp10_config()

with st.sidebar:
    st.header("Structural FEA parameters")
    if st.button("Reset to B2 baseline", width="stretch"):
        for k in list(st.session_state.keys()):
            if k.startswith("exp10_"):
                del st.session_state[k]
        st.rerun()

    mesh_fidelity = st.segmented_control(
        "Mesh fidelity",
        options=["Fast Interactive", "Fine Verification"],
        default=default_cfg.mesh_fidelity,
        key="exp10_mesh_fidelity",
    ) or default_cfg.mesh_fidelity

    gantry_material = st.segmented_control(
        "Gantry & bridge material",
        options=["Invar-36", "Steel-304", "Al-6061"],
        default=default_cfg.gantry_material,
        key="exp10_gantry_material",
    ) or default_cfg.gantry_material

    col_t = st.slider(
        "Column thickness (mm)",
        15.0, 60.0, float(default_cfg.column_thickness_mm), 2.5,
        key="exp10_col_t",
    )
    bridge_t = st.slider(
        "Optical bridge thickness (mm)",
        20.0, 60.0, float(default_cfg.bridge_thickness_mm), 2.5,
        key="exp10_bridge_t",
    )
    base_t = st.slider(
        "Granite base thickness (mm)",
        80.0, 200.0, float(default_cfg.base_thickness_mm), 10.0,
        key="exp10_base_t",
    )

    st.divider()
    st.subheader("Isolation & vibration environment")
    bypass_iso = st.toggle(
        "Bypass pneumatic isolators (rigid bolts)",
        value=bool(default_cfg.bypass_isolators),
        key="exp10_bypass_iso",
    )
    f_iso = st.slider(
        "Pneumatic isolator cutoff f_iso (Hz)",
        1.0, 10.0, float(default_cfg.isolator_cutoff_hz), 0.25,
        disabled=bypass_iso,
        key="exp10_f_iso",
    )
    floor_options = ["Quiet Lab VC-C", "Standard Lab VC-A", "Noisy Industrial"]
    floor_class = st.selectbox(
        "Lab floor vibration class",
        floor_options,
        index=floor_options.index(default_cfg.floor_class),
        key="exp10_floor_class",
    )
    ulpa_fan_on = st.toggle(
        "Include ULPA blower fan vibration (50–180 Hz)",
        value=bool(default_cfg.ulpa_fan_on),
        key="exp10_ulpa_on",
    )
    ulpa_force = st.slider(
        "ULPA fan RMS excitation force (N)",
        0.0, 1.0, float(default_cfg.ulpa_fan_force_rms_n), 0.05,
        disabled=not ulpa_fan_on,
        key="exp10_ulpa_force",
    )
    zeta_struct = st.slider(
        "Structural damping ratio ζ",
        0.005, 0.050, float(default_cfg.structural_damping), 0.0025,
        format="%.4f",
        key="exp10_zeta",
    )

    st.divider()
    st.subheader("3D visualization controls")
    view_mode = st.segmented_control(
        "3D field overlay",
        options=["1g Gravity Sag (µm)", "Elastic Mode Shape"],
        default="1g Gravity Sag (µm)",
        key="exp10_view_mode",
    ) or "1g Gravity Sag (µm)"
    selected_mode = st.slider(
        "Elastic mode index (1..6)",
        1, 6, int(default_cfg.selected_mode_idx), 1,
        disabled=(view_mode != "Elastic Mode Shape"),
        key="exp10_mode_idx",
    )
    exag_scale = st.slider(
        "Deformation exaggeration",
        100.0, 100000.0, float(default_cfg.deform_exaggeration), 500.0,
        key="exp10_exag",
    )

    cfg = Exp10StructuralConfig(
        mesh_fidelity=mesh_fidelity,
        gantry_material=gantry_material,
        column_thickness_mm=col_t,
        bridge_thickness_mm=bridge_t,
        base_thickness_mm=base_t,
        isolator_cutoff_hz=f_iso,
        bypass_isolators=bypass_iso,
        floor_class=floor_class,
        ulpa_fan_on=ulpa_fan_on,
        ulpa_fan_force_rms_n=ulpa_force,
        structural_damping=zeta_struct,
        selected_mode_idx=selected_mode,
        deform_exaggeration=exag_scale,
    )

    st.download_button(
        "Export config YAML",
        data=yaml.safe_dump(cfg.model_dump(), sort_keys=False),
        file_name="exp10_structural_fea.yaml",
        mime="text/yaml",
        width="stretch",
    )


@st.cache_data(show_spinner="Solving 3D structural elasticity & modal eigensystem (scikit-fem)...", ttl=600)
def _cached_structural_fea(cfg_dict: dict):
    return run_structural_fea(Exp10StructuralConfig(**cfg_dict))


@st.cache_data(show_spinner="Running analytical Steel-304 cantilever FEM benchmark...", ttl=3600)
def _cached_cantilever_benchmark():
    return run_cantilever_beam_benchmark()


# Cache only physics parameters (not pure visualization sliders) so changing view/mode/scale is instant
physics_cfg_dict = cfg.model_dump()
physics_cfg_dict["selected_mode_idx"] = 1
physics_cfg_dict["deform_exaggeration"] = 5000.0

res = _cached_structural_fea(physics_cfg_dict)
bench = _cached_cantilever_benchmark()

# KPI Gate Banner
k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    gate_badge_html(
        "1st Elastic Resonance f₁",
        f"{res.f1_elastic_hz:.1f} Hz",
        "> 120.0 Hz",
        res.gate_statuses["f1_elastic"],
    ),
    unsafe_allow_html=True,
)
k2.markdown(
    gate_badge_html(
        "Relative Wafer–Optics RMS Vib",
        f"{res.rms_vibration_nm:.2f} nm (Floor: {res.rms_floor_nm:.2f} | Fan: {res.rms_fan_nm:.2f})",
        "< 10.0 nm",
        res.gate_statuses["rms_vibration"],
    ),
    unsafe_allow_html=True,
)
k3.markdown(
    gate_badge_html(
        "Max 1g Gravity Optical Tilt",
        f"{res.max_gravity_tilt_urad:.2f} µrad ({res.max_gravity_tilt_urad * 5.7296e-5:.5f}°)",
        "< 200.0 µrad",
        res.gate_statuses["gravity_tilt"],
    ),
    unsafe_allow_html=True,
)
k4.markdown(
    gate_badge_html(
        "Cantilever FEM Benchmark",
        f"Disp: {bench.tip_deflection_err_pct:.2f}% | f₁: {bench.f1_err_pct:.2f}%",
        "< 5.0% vs Euler-Bernoulli",
        "PASS" if bench.passed else "FAIL",
    ),
    unsafe_allow_html=True,
)

c_act1, c_act2 = st.columns([2, 3], vertical_alignment="center")
with c_act1:
    if st.button("Save artifact for downstream STOP (Exp 12)", type="primary", width="stretch"):
        out_p = save_exp10_artifact(res)
        st.success(f"Saved `{out_p.name}` ({res.element_count} hexes, {res.dof_count} DOFs)")
with c_act2:
    st.caption(
        f"Solve time: **{res.solve_time_s:.2f} s** | Mesh: **{res.element_count} hexes / {res.dof_count} DOFs** | "
        f"Total mass: **{res.total_mass_kg:.1f} kg** (Structural: {res.structural_mass_kg:.1f} kg + "
        f"Optics/Stage: {res.lumped_mass_kg:.1f} kg) | Static isolator compression: **{res.isolator_static_sag_mm:.2f} mm**"
    )

# Main Visualization Row: 3D Deformed FEA Mesh + FRF/PSD Plot
col_3d, col_psd = st.columns([1.15, 1.0])

with col_3d:
    elastic_modes = [m for m in res.modes if m.is_elastic]
    if view_mode == "1g Gravity Sag (µm)":
        disp_m = res.gravity_disp_xyz_m
        intensity = np.linalg.norm(disp_m, axis=1) * 1e6  # um
        cbar_title = "|u| (µm)"
        def_coords_mm = (res.node_coords_m + disp_m * exag_scale) * 1e3
        st.subheader(f"1. 3D deformed FEA heatmap — 1g gravity sag (×{exag_scale:,.0f})")
    else:
        m_idx = min(selected_mode, len(elastic_modes)) - 1
        mode_obj = elastic_modes[m_idx] if elastic_modes else res.modes[-1]
        # Scale unit-normalized modal shape to 35 mm * (exag/5000) for clear visual inspection
        vis_amp_m = 0.035 * (exag_scale / 5000.0)
        disp_m = mode_obj.modal_disp_xyz * vis_amp_m
        intensity = np.linalg.norm(mode_obj.modal_disp_xyz, axis=1)
        cbar_title = "Norm |φ|"
        def_coords_mm = (res.node_coords_m + disp_m) * 1e3
        st.subheader(
            f"1. 3D elastic mode {mode_obj.elastic_index} (global #{mode_obj.mode_number}) — "
            f"{mode_obj.frequency_hz:.1f} Hz"
        )

    tri = res.boundary_triangles
    fig3d = go.Figure()
    fig3d.add_trace(
        go.Mesh3d(
            x=def_coords_mm[:, 0],
            y=def_coords_mm[:, 1],
            z=def_coords_mm[:, 2],
            i=tri[:, 0],
            j=tri[:, 1],
            k=tri[:, 2],
            intensity=intensity,
            colorscale="Turbo",
            colorbar=dict(title=cbar_title, len=0.72),
            opacity=0.92,
            flatshading=True,
            name="B2 Structure",
            hovertemplate="X: %{x:.1f} mm<br>Y: %{y:.1f} mm<br>Z: %{z:.1f} mm<br>Val: %{intensity:.3f}<extra></extra>",
        )
    )

    # Overlay exact 6 optical station markers
    st_x = [res.stations_m[s][0] * 1e3 for s in STATION_NAMES]
    st_y = [res.stations_m[s][1] * 1e3 for s in STATION_NAMES]
    st_z = [res.stations_m[s][2] * 1e3 for s in STATION_NAMES]
    fig3d.add_trace(
        go.Scatter3d(
            x=st_x,
            y=st_y,
            z=st_z,
            mode="markers+text",
            text=list(STATION_NAMES),
            textposition="top center",
            marker=dict(size=6, color="#ffffff", line=dict(color="#111827", width=2)),
            name="Optical Stations",
        )
    )
    fig3d.update_layout(
        height=520,
        margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(
            xaxis_title="X (mm)",
            yaxis_title="Y (mm)",
            zaxis_title="Z (mm)",
            aspectmode="data",
            camera=dict(eye=dict(x=1.55, y=-1.55, z=0.85)),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, x=0.01),
    )
    st.plotly_chart(fig3d, width="stretch")

with col_psd:
    st.subheader("2. Vibration PSD, isolator TF & cumulative RMS (1–500 Hz)")
    fig_psd = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Displacement PSD (nm²/Hz) & Isolator Attenuation",
            "Cumulative Relative Wafer–Optics RMS (nm)",
        ),
    )
    fig_psd.add_trace(
        go.Scatter(
            x=res.freq_hz,
            y=np.maximum(res.floor_psd_nm2_hz, 1e-12),
            name=f"Input Floor ({cfg.floor_class})",
            line=dict(color="#94a3b8", dash="dot", width=1.8),
        ),
        row=1,
        col=1,
    )
    fig_psd.add_trace(
        go.Scatter(
            x=res.freq_hz,
            y=np.maximum(res.output_psd_nm2_hz, 1e-12),
            name="Total Relative Output PSD",
            line=dict(color="#38bdf8", width=2.4),
        ),
        row=1,
        col=1,
    )
    if cfg.ulpa_fan_on:
        fig_psd.add_trace(
            go.Scatter(
                x=res.freq_hz,
                y=np.maximum(res.fan_contrib_psd_nm2_hz, 1e-12),
                name="ULPA Fan Contribution",
                line=dict(color="#f59e0b", dash="dash", width=1.6),
            ),
            row=1,
            col=1,
        )

    fig_psd.add_trace(
        go.Scatter(
            x=res.freq_hz,
            y=res.cumulative_rms_nm,
            name="Cumulative RMS (nm)",
            line=dict(color="#22c55e", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(34, 197, 94, 0.14)",
        ),
        row=2,
        col=1,
    )
    fig_psd.add_hline(
        y=10.0,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text="10.0 nm Gate",
        annotation_position="top left",
        row=2,
        col=1,
    )
    fig_psd.add_vline(
        x=res.f1_elastic_hz,
        line_dash="dot",
        line_color="#a855f7",
        annotation_text=f"f₁={res.f1_elastic_hz:.0f} Hz",
        row=1,
        col=1,
    )
    fig_psd.update_xaxes(type="log", row=1, col=1)
    fig_psd.update_xaxes(type="log", title_text="Frequency (Hz)", row=2, col=1)
    fig_psd.update_yaxes(type="log", title_text="PSD (nm²/Hz)", row=1, col=1)
    fig_psd.update_yaxes(title_text="Cum. RMS (nm)", row=2, col=1)
    fig_psd.update_layout(
        height=520,
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0.0),
    )
    st.plotly_chart(fig_psd, width="stretch")

# Bottom Tables: 6-DOF Nodal Deflections + Modal Spectrum
col_tbl1, col_tbl2 = st.columns([1.35, 1.0])

with col_tbl1:
    st.subheader("3. 6-DOF elastic 1g gravity deflections at optical stations")
    rows_6dof = []
    for sname in STATION_NAMES:
        d = res.gravity_6dof[sname]
        pos = res.stations_m[sname] * 1e3
        rows_6dof.append(
            {
                "Station": sname,
                "Pos (mm)": f"({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})",
                "ΔX (nm)": round(d["dx_nm"], 2),
                "ΔY (nm)": round(d["dy_nm"], 2),
                "ΔZ (nm)": round(d["dz_nm"], 2),
                "ΔRx (µrad)": round(d["rx_urad"], 3),
                "ΔRy (µrad)": round(d["ry_urad"], 3),
                "ΔRz (µrad)": round(d["rz_urad"], 3),
            }
        )
    st.dataframe(pd.DataFrame(rows_6dof), width="stretch", hide_index=True)

with col_tbl2:
    st.subheader("4. 3D modal eigenvalue spectrum (lowest 12 modes)")
    rows_modes = [
        {
            "Mode #": m.mode_number,
            "Frequency (Hz)": round(m.frequency_hz, 2),
            "Classification": f"Elastic Mode {m.elastic_index}" if m.is_elastic else "Isolator Rigid-Body",
        }
        for m in res.modes
    ]
    st.dataframe(pd.DataFrame(rows_modes), width="stretch", hide_index=True)

with st.expander("Analytical verification: 3D Steel-304 cantilever beam (scikit-fem vs. Euler-Bernoulli)"):
    st.markdown(
        f"- **Geometry:** $L = {bench.length_m*1e3:.0f}\\,\\text{{mm}}$, "
        f"$b = {bench.width_m*1e3:.0f}\\,\\text{{mm}}$, $h = {bench.height_m*1e3:.0f}\\,\\text{{mm}}$, "
        f"tip load $F = {bench.tip_load_n:.0f}\\,\\text{{N}}$ (`ElementHex2`, {bench.dof_count} DOFs, solved in {bench.solve_time_s:.2f} s)\n"
        f"- **Static tip deflection:** FEM = `{bench.tip_deflection_fem_um:.3f} µm` vs. "
        f"Euler-Bernoulli = `{bench.tip_deflection_analytical_um:.3f} µm` "
        f"(**{bench.tip_deflection_err_pct:.2f}% error**, gate `< 5.0%`)\n"
        f"- **1st bending frequency:** FEM = `{bench.f1_fem_hz:.2f} Hz` vs. "
        f"Euler-Bernoulli = `{bench.f1_analytical_hz:.2f} Hz` "
        f"(**{bench.f1_err_pct:.2f}% error**, gate `< 5.0%`)"
    )
