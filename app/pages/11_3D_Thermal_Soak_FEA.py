"""Experiment 11: 3D Steady-State & 4-Hour Transient Thermal Soak FEA (B2-Catadioptric)."""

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
from b2_sim.common.materials import get_material
from b2_sim.common.plotting import gate_badge_html
from b2_sim.exp11_thermal_fea import (
    STATION_NAMES,
    Exp11ThermalConfig,
    load_exp11_config,
    run_thermal_bar_benchmark,
    run_thermal_soak_fea,
    save_exp11_artifact,
)

safe_set_page_config(page_title="Exp 11 — 3D Thermal Soak FEA", layout="wide")
st.title("Experiment 11: 3D steady-state & 4-hour transient thermal soak FEA")
st.caption(
    "Coupled 3D heat conduction, ULPA forced convection, active water-cooled coldplates, and 3D thermo-elastic "
    "deformation (scikit-fem) with Corning 7980 dn/dT thermo-optic shift over a 4-hour stepping run."
)

default_cfg = load_exp11_config()

# Initialize session state defaults for clean reset support
_DEFAULTS = {
    "exp11_bridge_material": default_cfg.bridge_material,
    "exp11_mesh_mode": default_cfg.mesh_mode,
    "exp11_soak_time_hr": float(default_cfg.soak_time_hr),
    "exp11_coldplates": bool(default_cfg.coldplates_enabled),
    "exp11_remote_laser": bool(default_cfg.remote_chilled_laser),
    "exp11_motor_w": float(default_cfg.xy_motor_power_w),
    "exp11_laser_w": float(default_cfg.laser_head_power_w),
    "exp11_amp_w": float(default_cfg.piezo_amp_power_w),
    "exp11_dmd_w": float(default_cfg.dmd_fpga_power_w),
    "exp11_uv_w": float(default_cfg.uv_absorption_power_w),
    "exp11_ulpa_h": float(default_cfg.ulpa_h_conv_w_m2k),
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


def _reset_baseline() -> None:
    for k, v in _DEFAULTS.items():
        st.session_state[k] = v


with st.sidebar:
    st.header("Thermal FEA controls")
    st.button("Reset to B2 baseline", on_click=_reset_baseline, width="stretch")

    mesh_mode = st.segmented_control(
        "Mesh fidelity",
        options=["Fast Interactive", "Fine Verification"],
        key="exp11_mesh_mode",
        width="stretch",
    ) or default_cfg.mesh_mode

    bridge_material = st.segmented_control(
        "Bridge & gantry material",
        options=["Invar-36", "Steel-304", "Al-6061"],
        key="exp11_bridge_material",
        width="stretch",
    ) or default_cfg.bridge_material

    soak_time_hr = st.slider(
        "Thermal soak time (hr)",
        min_value=0.0,
        max_value=4.0,
        step=0.25,
        key="exp11_soak_time_hr",
    )

    st.subheader("Active thermal management")
    coldplates_enabled = st.toggle(
        "Active water-cooled coldplates",
        key="exp11_coldplates",
        help="Chilled 20°C water coldplates on XY linear-motor coils, laser base, and electronics heatsinks.",
    )
    remote_chilled_laser = st.toggle(
        "Remote / water-chilled DPSS laser head",
        key="exp11_remote_laser",
        help="Cuts laser head heat dumped into frame from 25 W down to 2 W.",
    )
    ulpa_h = st.slider(
        "ULPA laminar airflow convection h (W/m²K)",
        min_value=5.0,
        max_value=30.0,
        step=1.0,
        key="exp11_ulpa_h",
    )

    st.subheader("Internal heat sources (W)")
    motor_w = st.slider("XY linear-motor coils (W)", 0.0, 40.0, step=1.0, key="exp11_motor_w")
    laser_w = st.slider("266 nm DPSS laser head (W)", 0.0, 50.0, step=1.0, key="exp11_laser_w")
    amp_w = st.slider("3-axis piezo & stage amps (W)", 0.0, 20.0, step=1.0, key="exp11_amp_w")
    dmd_w = st.slider("DMD & FPGA driver board (W)", 0.0, 25.0, step=1.0, key="exp11_dmd_w")
    uv_w = st.slider("Absorbed 266 nm UV photon heat (W)", 0.0, 2.0, step=0.1, key="exp11_uv_w")

    cfg = Exp11ThermalConfig(
        bridge_material=bridge_material,
        mesh_mode=mesh_mode,
        soak_time_hr=soak_time_hr,
        coldplates_enabled=coldplates_enabled,
        remote_chilled_laser=remote_chilled_laser,
        ulpa_h_conv_w_m2k=ulpa_h,
        xy_motor_power_w=motor_w,
        laser_head_power_w=laser_w,
        piezo_amp_power_w=amp_w,
        dmd_fpga_power_w=dmd_w,
        uv_absorption_power_w=uv_w,
    )

    st.download_button(
        "Export config YAML",
        data=yaml.safe_dump(cfg.model_dump(), sort_keys=False),
        file_name="exp11_thermal_fea.yaml",
        mime="text/yaml",
        width="stretch",
    )


@st.cache_data(show_spinner="Solving coupled 3D transient thermal + thermo-elastic FEA (scikit-fem)...", ttl=600)
def _cached_thermal_solve(cfg_dict: dict):
    return run_thermal_soak_fea(Exp11ThermalConfig(**cfg_dict))


@st.cache_data(show_spinner="Running analytical 3D Invar-36 thermal bar benchmark...", ttl=600)
def _cached_benchmark():
    return run_thermal_bar_benchmark()


res = _cached_thermal_solve(cfg.model_dump())

# --- Top Pass/Fail Gate KPI Banner ---
k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    gate_badge_html(
        "Lens barrel ΔT (L1–L4)",
        f"{res.lens_barrel_dt_k:.4f} K",
        f"< {cfg.gate_lens_dt_max_k:.2f} K",
        res.gate_statuses["lens_barrel_dt"],
    ),
    unsafe_allow_html=True,
)
k2.markdown(
    gate_badge_html(
        "Option-C lateral drift ΔB",
        f"{res.option_c_drift_nm:.2f} nm",
        f"< {cfg.gate_option_c_drift_max_nm:.1f} nm",
        res.gate_statuses["option_c_drift"],
    ),
    unsafe_allow_html=True,
)
k3.markdown(
    gate_badge_html(
        "Uncompensated focus drift",
        f"{res.uncompensated_focus_drift_nm:+.1f} nm",
        f"|ΔZ| < {cfg.gate_focus_drift_max_nm:.0f} nm",
        res.gate_statuses["uncompensated_focus_drift"],
    ),
    unsafe_allow_html=True,
)
k4.markdown(
    gate_badge_html(
        "Corning 7980 Δn (dn/dT)",
        f"{res.corning_7980_dn:+.2e}",
        f"Max frame ΔT: {res.max_temp_rise_k:.2f} K",
        "PASS" if res.all_gates_pass else "FAIL",
    ),
    unsafe_allow_html=True,
)

# Action bar: save artifact + solver stats
act1, act2 = st.columns([1, 2], vertical_alignment="center")
with act1:
    if st.button("Save artifact for Exp 12 STOP", type="primary", width="stretch"):
        out_path = save_exp11_artifact(res, cfg)
        st.success(f"Saved `{out_path.name}` (all_gates_pass={res.all_gates_pass})")
with act2:
    st.caption(
        f"Mesh: **{res.n_elements:,} hex elements / {res.n_nodes:,} nodes** ({res.mesh_mode}) | "
        f"Solve time: **{res.solve_time_s:.2f} s** | Effective laser frame heat: **{res.effective_laser_power_w:.1f} W** | "
        f"Total internal power: **{res.total_internal_power_w:.1f} W**"
    )

# --- 3D Visualization Controls + Plots ---
st.subheader("1. 3D temperature rise ΔT heatmap & exaggerated thermal expansion mesh")
v1, v2, v3 = st.columns([2, 2, 1], vertical_alignment="bottom")
with v1:
    view_mode = st.segmented_control(
        "3D mesh color / overlay",
        options=["ΔT Heatmap (°C)", "Exaggerated Thermal Expansion"],
        default="ΔT Heatmap (°C)",
        width="stretch",
    ) or "ΔT Heatmap (°C)"
with v2:
    exag_scale = st.slider(
        "Thermal expansion visual exaggeration (×)",
        min_value=1_000,
        max_value=200_000,
        value=25_000 if view_mode == "Exaggerated Thermal Expansion" else 1_000,
        step=1_000,
        disabled=(view_mode == "ΔT Heatmap (°C)"),
    )
with v3:
    show_stations = st.toggle("Show optical stations", value=True)

nodes = res.nodes_mm.copy()
if view_mode == "Exaggerated Thermal Expansion":
    # nodal_disp_m is in meters; convert to mm and scale by exag_scale
    disp_mm = res.nodal_disp_m * 1e3
    disp_mag_nm = np.linalg.norm(res.nodal_disp_m, axis=1) * 1e9
    coords_plot = nodes + disp_mm * float(exag_scale)
    intensity_vals = disp_mag_nm
    color_title = "|u| (nm)"
    colorscale = "Turbo"
else:
    coords_plot = nodes
    intensity_vals = res.nodal_dt_k
    color_title = "ΔT (K)"
    colorscale = "Inferno"

tris = res.surface_triangles
fig_3d = go.Figure()
fig_3d.add_trace(
    go.Mesh3d(
        x=coords_plot[:, 0],
        y=coords_plot[:, 1],
        z=coords_plot[:, 2],
        i=tris[:, 0],
        j=tris[:, 1],
        k=tris[:, 2],
        intensity=intensity_vals,
        colorscale=colorscale,
        colorbar=dict(title=color_title, thickness=16, len=0.75),
        opacity=0.92,
        flatshading=False,
        lighting=dict(ambient=0.55, diffuse=0.75, specular=0.2),
        name="B2 Thermal FEA Mesh",
        hovertemplate="X: %{x:.1f} mm<br>Y: %{y:.1f} mm<br>Z: %{z:.1f} mm<br>Val: %{intensity:.4f}<extra></extra>",
    )
)

if show_stations:
    sx = [res.station_coords_mm[s][0] for s in STATION_NAMES]
    sy = [res.station_coords_mm[s][1] for s in STATION_NAMES]
    sz = [res.station_coords_mm[s][2] for s in STATION_NAMES]
    labels = [f"{s} (ΔT={res.station_dt_k[s]:.3f} K)" for s in STATION_NAMES]
    fig_3d.add_trace(
        go.Scatter3d(
            x=sx,
            y=sy,
            z=sz,
            mode="markers+text",
            text=list(STATION_NAMES),
            hovertext=labels,
            textposition="top center",
            marker=dict(size=6, color="#38bdf8", symbol="diamond", line=dict(color="#0f172a", width=1.5)),
            name="Optical Stations",
        )
    )

fig_3d.update_layout(
    scene=dict(
        xaxis_title="X (mm)",
        yaxis_title="Y (mm)",
        zaxis_title="Z (mm)",
        aspectmode="data",
        camera=dict(eye=dict(x=1.55, y=-1.55, z=0.85)),
    ),
    height=520,
    margin=dict(l=10, r=10, t=15, b=10),
    legend=dict(orientation="h", y=1.02),
)
st.plotly_chart(fig_3d, width="stretch")

# --- 4-Hour Transient Curves ---
st.subheader("2. 4-hour transient thermal soak curves (0 → 240 min)")
fig_tr = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=(
        "Lens barrel ΔT (K)",
        "Option-C baseline drift ΔB (nm)",
        "Uncompensated focus drift (nm)",
    ),
)

t_min = res.time_min
soak_min = cfg.soak_time_hr * 60.0

fig_tr.add_trace(
    go.Scatter(x=t_min, y=res.lens_dt_history_k, name="Lens ΔT (K)", line=dict(color="#f97316", width=2.5)),
    row=1,
    col=1,
)
fig_tr.add_hline(y=cfg.gate_lens_dt_max_k, line_dash="dot", line_color="#22c55e", annotation_text="0.30 K gate", row=1, col=1)
fig_tr.add_vline(x=soak_min, line_dash="dash", line_color="#94a3b8", row=1, col=1)

fig_tr.add_trace(
    go.Scatter(x=t_min, y=res.option_c_drift_history_nm, name="Option-C ΔB (nm)", line=dict(color="#38bdf8", width=2.5)),
    row=1,
    col=2,
)
fig_tr.add_hline(y=cfg.gate_option_c_drift_max_nm, line_dash="dot", line_color="#22c55e", annotation_text="10 nm gate", row=1, col=2)
fig_tr.add_vline(x=soak_min, line_dash="dash", line_color="#94a3b8", row=1, col=2)

fig_tr.add_trace(
    go.Scatter(x=t_min, y=res.focus_drift_history_nm, name="Focus drift (nm)", line=dict(color="#a855f7", width=2.5)),
    row=1,
    col=3,
)
fig_tr.add_hline(y=cfg.gate_focus_drift_max_nm, line_dash="dot", line_color="#22c55e", annotation_text="+200 nm", row=1, col=3)
fig_tr.add_hline(y=-cfg.gate_focus_drift_max_nm, line_dash="dot", line_color="#22c55e", annotation_text="-200 nm", row=1, col=3)
fig_tr.add_vline(x=soak_min, line_dash="dash", line_color="#94a3b8", row=1, col=3)

fig_tr.update_xaxes(title_text="Soak time (min)")
fig_tr.update_yaxes(title_text="ΔT (K)", row=1, col=1)
fig_tr.update_yaxes(title_text="ΔB (nm)", row=1, col=2)
fig_tr.update_yaxes(title_text="ΔZ (nm)", row=1, col=3)
fig_tr.update_layout(height=340, showlegend=False, margin=dict(l=40, r=15, t=35, b=40))
st.plotly_chart(fig_tr, width="stretch")

# --- 6-DOF Thermal Drift Table + Thermo-Optic Summary ---
st.subheader("3. Optical station 6-DOF thermal drifts & Corning 7980 thermo-optic summary")
col_tbl, col_to = st.columns([3, 1.4])

with col_tbl:
    rows = []
    for name in STATION_NAMES:
        s = res.thermal_6dof[name]
        xyz = res.station_coords_mm[name]
        rows.append(
            {
                "Station": name,
                "Coord (X,Y,Z) mm": f"({xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f})",
                "Local ΔT (K)": round(res.station_dt_k[name], 4),
                "ΔX (nm)": round(s.dx_nm, 2),
                "ΔY (nm)": round(s.dy_nm, 2),
                "ΔZ (nm)": round(s.dz_nm, 2),
                "ΔRx (µrad)": round(s.rx_urad, 3),
                "ΔRy (µrad)": round(s.ry_urad, 3),
                "ΔRz (µrad)": round(s.rz_urad, 3),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

with col_to:
    corning = get_material("Corning-7980")
    mat_bridge = get_material(cfg.bridge_material)
    with st.container(border=True):
        st.markdown("**Corning 7980 thermo-optic shift**")
        st.metric("dn/dT @ 266 nm", f"{corning.dn_dt_per_k:.2e} K⁻¹")
        st.metric("Lens barrel ΔT", f"{res.lens_barrel_dt_k:.4f} K")
        st.metric("Refractive index Δn", f"{res.corning_7980_dn:+.3e}")
        st.metric(
            "Focus breakdown (Mech / dn/dT)",
            f"{res.mechanical_focus_drift_nm:+.1f} / {res.thermo_optic_focus_drift_nm:+.1f} nm",
        )
        st.caption(
            f"Bridge: **{mat_bridge.name}** (CTE = {mat_bridge.cte_ppm_per_k:.2f} ppm/K, "
            f"k = {mat_bridge.thermal_cond_w_mk:.1f} W/m·K)"
        )

# --- Analytical Benchmark Verification ---
with st.expander("Analytical 3D FEM verification (Invar-36 thermal expansion & conduction benchmark)", expanded=False):
    bm = _cached_benchmark()
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Analytical ΔL (α·L·ΔT)", f"{bm.analytical_expansion_nm:.3f} nm")
    b2.metric("scikit-fem 3D ΔL", f"{bm.fem_expansion_nm:.3f} nm")
    b3.metric("Expansion relative error", f"{bm.rel_error_pct:.2e} %", delta="PASS (<1%)" if bm.passed else "FAIL")
    b4.metric("1D conduction relative error", f"{bm.conduction_rel_error_pct:.2e} %")
    st.caption(
        f"3D {bm.material} bar (L = {bm.length_mm:.0f} mm, CTE = {bm.cte_ppm_per_k:.2f} ppm/K, ΔT = {bm.delta_t_k:.1f} K) "
        f"solved directly with the Experiment 11 scikit-fem thermo-elastic & heat-conduction weak forms."
    )
