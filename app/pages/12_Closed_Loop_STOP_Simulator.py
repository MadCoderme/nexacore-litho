"""Experiment 12: Closed-Loop STOP (Structural-Thermal-Optical Performance) Simulator."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from b2_sim.common.machine_profiles import render_lab_machine_context_callout, safe_set_page_config
from b2_sim.common.plotting import SEM_COLORSCALE, gate_badge_html
from b2_sim.exp12_stop_coupled import (
    HARDWARE_PRESETS,
    STATION_NAMES,
    Exp12Config,
    get_preset_config,
    load_exp12_config,
    run_exp12,
    save_exp12_artifact,
)

safe_set_page_config(page_title="Exp 12 — Closed-Loop STOP Simulator", layout="wide")
st.title("Experiment 12: Closed-Loop STOP Simulator (Mechanical → Optical → 130 nm SRAM)")
st.caption(
    "Couples 3D structural FEA (Exp 10: 1g gravity 6-DOF + random vibration RMS) and 3D thermal soak FEA "
    "(Exp 11: 4-hr thermal 6-DOF + Corning 7980 dn/dT + Option-C drift) directly back into Phase 1's Optiland "
    "Catadioptric prescription, VectorAbbeEngine + vibration MTF blur, Exp 7B DILT 130 nm 6T SRAM resist, and Exp 8B 3σ overlay."
)
render_lab_machine_context_callout()

preset_names = list(HARDWARE_PRESETS.keys())
default_cfg = load_exp12_config()

# Initialize session state for preset-driven controls
if "exp12_preset" not in st.session_state:
    st.session_state["exp12_preset"] = preset_names[0]
    st.session_state["exp12_bridge_material"] = default_cfg.bridge_material
    st.session_state["exp12_coldplates_on"] = default_cfg.coldplates_on
    st.session_state["exp12_remote_laser_on"] = default_cfg.remote_laser_on
    st.session_state["exp12_isolators_on"] = default_cfg.isolators_on
    st.session_state["exp12_autofocus_mode"] = default_cfg.autofocus_mode
    st.session_state["exp12_fiducial_recal_on"] = default_cfg.fiducial_recal_on
    st.session_state["exp12_recal_interval"] = float(default_cfg.fiducial_recal_interval_min)
    st.session_state["exp12_soak_time"] = float(default_cfg.soak_time_hr)
    st.session_state["exp12_floor_class"] = default_cfg.floor_class
    st.session_state["exp12_g_scale"] = float(default_cfg.gravity_scale)
    st.session_state["exp12_v_scale"] = float(default_cfg.vibration_scale)
    st.session_state["exp12_t_scale"] = float(default_cfg.thermal_scale)


def _apply_preset_to_state(name: str) -> None:
    pcfg = get_preset_config(name)
    st.session_state["exp12_preset"] = name
    st.session_state["exp12_bridge_material"] = pcfg.bridge_material
    st.session_state["exp12_coldplates_on"] = pcfg.coldplates_on
    st.session_state["exp12_remote_laser_on"] = pcfg.remote_laser_on
    st.session_state["exp12_isolators_on"] = pcfg.isolators_on
    st.session_state["exp12_autofocus_mode"] = pcfg.autofocus_mode
    st.session_state["exp12_fiducial_recal_on"] = pcfg.fiducial_recal_on
    st.session_state["exp12_recal_interval"] = float(pcfg.fiducial_recal_interval_min)
    st.session_state["exp12_soak_time"] = float(pcfg.soak_time_hr)
    st.session_state["exp12_floor_class"] = pcfg.floor_class
    st.session_state["exp12_g_scale"] = 1.0
    st.session_state["exp12_v_scale"] = 1.0
    st.session_state["exp12_t_scale"] = 1.0


with st.sidebar:
    st.header("Hardware What-If Presets")
    chosen_preset = st.selectbox(
        "Quick hardware preset",
        preset_names,
        index=preset_names.index(st.session_state["exp12_preset"])
        if st.session_state["exp12_preset"] in preset_names
        else 0,
    )
    p_col1, p_col2 = st.columns(2)
    if p_col1.button("Apply preset", type="primary", width="stretch"):
        _apply_preset_to_state(chosen_preset)
        st.rerun()
    if p_col2.button("Reset B2", width="stretch"):
        _apply_preset_to_state(preset_names[0])
        st.rerun()

    st.divider()
    st.header("Mechanical & Thermal Hardware")
    bridge_mat = st.selectbox(
        "Metrology bridge material",
        ["Invar-36", "Steel-304", "Al-6061"],
        key="exp12_bridge_material",
    )
    coldplates_on = st.toggle("Water-cooled coldplates ON", key="exp12_coldplates_on")
    remote_laser_on = st.toggle("Remote-chilled 266 nm laser ON", key="exp12_remote_laser_on")
    isolators_on = st.toggle("Pneumatic isolators (2 Hz) ON", key="exp12_isolators_on")
    floor_class = st.selectbox(
        "Lab floor vibration class",
        ["VC-C", "VC-A", "Noisy"],
        key="exp12_floor_class",
    )
    soak_time_hr = st.slider("Thermal soak duration (hr)", 0.0, 4.0, step=0.25, key="exp12_soak_time")

    st.divider()
    st.header("Active Compensation Loops")
    af_mode = st.selectbox(
        "Autofocus & tilt leveling",
        ["3-Axis (Z, Rx, Ry)", "1-Axis (Z Only)", "Off"],
        key="exp12_autofocus_mode",
    )
    fiducial_recal_on = st.toggle("Periodic Option-C fiducial recalibration", key="exp12_fiducial_recal_on")
    recal_interval_min = st.slider(
        "Recalibration interval (min)",
        5.0,
        240.0,
        step=5.0,
        key="exp12_recal_interval",
        disabled=not fiducial_recal_on,
    )

    with st.expander("Physics sensitivity scales (0 = Identity test)"):
        g_scale = st.slider("Gravity load scale", 0.0, 2.0, step=0.1, key="exp12_g_scale")
        v_scale = st.slider("Vibration scale", 0.0, 2.0, step=0.1, key="exp12_v_scale")
        t_scale = st.slider("Thermal load scale", 0.0, 2.0, step=0.1, key="exp12_t_scale")

    cfg = Exp12Config(
        preset_name=st.session_state["exp12_preset"],
        bridge_material=bridge_mat,
        coldplates_on=coldplates_on,
        remote_laser_on=remote_laser_on,
        isolators_on=isolators_on,
        autofocus_mode=af_mode,
        fiducial_recal_on=fiducial_recal_on,
        fiducial_recal_interval_min=recal_interval_min,
        soak_time_hr=soak_time_hr,
        floor_class=floor_class,
        gravity_scale=g_scale,
        vibration_scale=v_scale,
        thermal_scale=t_scale,
        dilt_iterations=default_cfg.dilt_iterations,
    )

    st.download_button(
        "Export config YAML",
        data=yaml.safe_dump(cfg.model_dump(), sort_keys=False),
        file_name="exp12_stop_coupled.yaml",
        mime="text/yaml",
        width="stretch",
    )


@st.cache_data(show_spinner="Running closed-loop STOP coupling (Optiland + VectorAbbe + 130 nm SRAM)...", ttl=600)
def _cached_exp12(cfg_dict: dict):
    return run_exp12(Exp12Config(**cfg_dict))


res = _cached_exp12(cfg.model_dump())

# Top KPI Pass/Fail Gate Banner
k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    gate_badge_html(
        "Post-STOP Max RMS WFE",
        f"{res.post_max_wfe_nm:.2f} nm (Nom: {res.nom_max_wfe_nm:.2f})",
        f"< {cfg.wfe_gate_nm:.1f} nm (λ/18)",
        res.gate_statuses["post_wfe"],
    ),
    unsafe_allow_html=True,
)
k2.markdown(
    gate_badge_html(
        "Post-STOP Min Strehl",
        f"{res.post_min_strehl:.4f} (Nom: {res.nom_min_strehl:.4f})",
        f"> {cfg.strehl_gate:.2f}",
        res.gate_statuses["post_strehl"],
    ),
    unsafe_allow_html=True,
)
k3.markdown(
    gate_badge_html(
        "Post-STOP 3σ Overlay",
        f"{res.post_overlay_3s_nm:.2f} nm (Nom: {res.nom_overlay_3s_nm:.2f})",
        f"< {cfg.overlay_3s_gate_nm:.1f} nm (130 nm)",
        res.gate_statuses["post_overlay"],
    ),
    unsafe_allow_html=True,
)
k4.markdown(
    gate_badge_html(
        "130 nm SRAM EPE & Topology",
        f"{res.post_sram_epe_nm:.2f} nm | {res.post_sram_topology_label} ({res.post_sram_fg_count}/{res.post_sram_hole_count})",
        f"< {cfg.sram_epe_gate_nm:.1f} nm & INTACT (1/4)",
        res.gate_statuses["post_sram"],
    ),
    unsafe_allow_html=True,
)

act_col1, act_col2 = st.columns([1, 3])
if act_col1.button("Save Exp 12 STOP artifact", type="primary", width="stretch"):
    out_p = save_exp12_artifact(res, cfg)
    st.success(f"Saved `{out_p.name}`")
act_col2.caption(
    f"**Active FEA inputs:** {res.fea_source_note} | "
    f"RMS Vib = `{res.rms_vibration_nm:.2f} nm` | Lens ΔT = `{res.lens_barrel_dt_k:.3f} K` (`Δn = {res.corning_7980_dn:+.2e}`) | "
    f"Option-C Drift = `{res.option_c_drift_effective_nm:.2f} nm` (raw `{res.option_c_drift_raw_nm:.2f} nm`) | "
    f"Corner Defocus = `{res.residual_defocus_corner_nm:+.1f} nm`"
)

st.divider()

# 1. Nominal Phase 1 vs. Post-STOP Degraded Scorecard
st.subheader("1. Nominal Phase 1 vs. Post-STOP Real Machine Scorecard")
scorecard_df = pd.DataFrame(
    [
        {
            "Metric": "Max RMS Wavefront Error (nm)",
            "Nominal Phase 1": f"{res.nom_max_wfe_nm:.2f}",
            "Post-STOP Machine": f"{res.post_max_wfe_nm:.2f}",
            "Delta": f"{res.post_max_wfe_nm - res.nom_max_wfe_nm:+.2f}",
            "Pass Gate": f"< {cfg.wfe_gate_nm:.1f} nm",
            "Status": res.gate_statuses["post_wfe"],
        },
        {
            "Metric": "Min Strehl Ratio",
            "Nominal Phase 1": f"{res.nom_min_strehl:.4f}",
            "Post-STOP Machine": f"{res.post_min_strehl:.4f}",
            "Delta": f"{res.post_min_strehl - res.nom_min_strehl:+.4f}",
            "Pass Gate": f"> {cfg.strehl_gate:.2f}",
            "Status": res.gate_statuses["post_strehl"],
        },
        {
            "Metric": "Image-Side Telecentricity (deg)",
            "Nominal Phase 1": f"{res.nom_telecentricity_deg:.4f}",
            "Post-STOP Machine": f"{res.post_telecentricity_deg:.4f}",
            "Delta": f"{res.post_telecentricity_deg - res.nom_telecentricity_deg:+.4f}",
            "Pass Gate": "< 0.3000°",
            "Status": "PASS" if res.post_telecentricity_deg < 0.30 else "FAIL",
        },
        {
            "Metric": "Max Grid Distortion (nm)",
            "Nominal Phase 1": f"{res.nom_distortion_nm:.2f}",
            "Post-STOP Machine": f"{res.post_distortion_nm:.2f}",
            "Delta": f"{res.post_distortion_nm - res.nom_distortion_nm:+.2f}",
            "Pass Gate": "< 15.0 nm",
            "Status": "PASS" if res.post_distortion_nm < 15.0 else "FAIL",
        },
        {
            "Metric": "Multi-Layer 3σ Overlay (nm)",
            "Nominal Phase 1": f"{res.nom_overlay_3s_nm:.2f}",
            "Post-STOP Machine": f"{res.post_overlay_3s_nm:.2f}",
            "Delta": f"{res.post_overlay_3s_nm - res.nom_overlay_3s_nm:+.2f}",
            "Pass Gate": f"< {cfg.overlay_3s_gate_nm:.1f} nm",
            "Status": res.gate_statuses["post_overlay"],
        },
        {
            "Metric": "130 nm 6T SRAM Mean EPE (nm)",
            "Nominal Phase 1": f"{res.nom_sram_epe_nm:.2f}",
            "Post-STOP Machine": f"{res.post_sram_epe_nm:.2f}",
            "Delta": f"{res.post_sram_epe_nm - res.nom_sram_epe_nm:+.2f}",
            "Pass Gate": f"< {cfg.sram_epe_gate_nm:.1f} nm",
            "Status": res.gate_statuses["post_sram"],
        },
        {
            "Metric": "130 nm 6T SRAM Topology (fg / holes)",
            "Nominal Phase 1": f"{res.nom_sram_topology_label} ({res.nom_sram_fg_count}/{res.nom_sram_hole_count})",
            "Post-STOP Machine": f"{res.post_sram_topology_label} ({res.post_sram_fg_count}/{res.post_sram_hole_count})",
            "Delta": "INTACT" if res.post_sram_topology_label == "INTACT" else "DEFECT",
            "Pass Gate": "INTACT (1/4)",
            "Status": "PASS" if res.post_sram_topology_label == "INTACT" else "FAIL",
        },
    ]
)
st.dataframe(scorecard_df, width="stretch", hide_index=True)

# 2. Side-by-Side Simulated Top-Down SEM of 130 nm 6T SRAM
st.subheader("2. Side-by-Side 130 nm 6T SRAM Lithography: Ideal Phase 1 vs. Post-STOP Real Machine")
view_mode = st.segmented_control(
    "Lithography visualization mode",
    ["Simulated Top-Down SEM", "Resist Contour + Target Outline"],
    default="Simulated Top-Down SEM",
)

s1, s2 = st.columns(2)
n_sram = res.sram_target_mask.shape[0]
axis_nm = np.arange(n_sram) * float(cfg.sram_pixel_size_nm)

with s1:
    st.markdown(
        f"**Ideal Phase 1 Machine** — EPE `{res.nom_sram_epe_nm:.2f} nm` | "
        f"`{res.nom_sram_topology_label} ({res.nom_sram_fg_count} fg / {res.nom_sram_hole_count} holes)`"
    )
    if view_mode == "Simulated Top-Down SEM":
        fig_s1 = go.Figure(
            data=go.Heatmap(
                x=axis_nm,
                y=axis_nm,
                z=res.nom_sram_sem,
                colorscale=SEM_COLORSCALE,
                zmin=0.0,
                zmax=1.0,
                showscale=False,
            )
        )
    else:
        fig_s1 = go.Figure(
            data=go.Heatmap(
                x=axis_nm,
                y=axis_nm,
                z=res.nom_sram_resist,
                colorscale="Viridis",
                zmin=0.0,
                zmax=1.0,
                showscale=False,
            )
        )
        fig_s1.add_trace(
            go.Contour(
                x=axis_nm,
                y=axis_nm,
                z=res.sram_target_mask,
                contours=dict(start=0.5, end=0.5, size=0.5, coloring="none"),
                line=dict(color="#ef4444", width=1.5),
                showscale=False,
                name="Target",
            )
        )
    fig_s1.update_layout(
        xaxis_title="Wafer X (nm)",
        yaxis_title="Wafer Y (nm)",
        yaxis_scaleanchor="x",
        height=380,
        margin=dict(l=45, r=15, t=15, b=40),
    )
    st.plotly_chart(fig_s1, width="stretch")

with s2:
    st.markdown(
        f"**Post-STOP Real Mechanical Machine** — EPE `{res.post_sram_epe_nm:.2f} nm` | "
        f"`{res.post_sram_topology_label} ({res.post_sram_fg_count} fg / {res.post_sram_hole_count} holes)`"
    )
    if view_mode == "Simulated Top-Down SEM":
        fig_s2 = go.Figure(
            data=go.Heatmap(
                x=axis_nm,
                y=axis_nm,
                z=res.post_sram_sem,
                colorscale=SEM_COLORSCALE,
                zmin=0.0,
                zmax=1.0,
                showscale=False,
            )
        )
    else:
        fig_s2 = go.Figure(
            data=go.Heatmap(
                x=axis_nm,
                y=axis_nm,
                z=res.post_sram_resist,
                colorscale="Viridis",
                zmin=0.0,
                zmax=1.0,
                showscale=False,
            )
        )
        fig_s2.add_trace(
            go.Contour(
                x=axis_nm,
                y=axis_nm,
                z=res.sram_target_mask,
                contours=dict(start=0.5, end=0.5, size=0.5, coloring="none"),
                line=dict(color="#ef4444", width=1.5),
                showscale=False,
                name="Target",
            )
        )
    fig_s2.update_layout(
        xaxis_title="Wafer X (nm)",
        yaxis_title="Wafer Y (nm)",
        yaxis_scaleanchor="x",
        height=380,
        margin=dict(l=45, r=15, t=15, b=40),
    )
    st.plotly_chart(fig_s2, width="stretch")

# 3. Side-by-Side Pupil OPD & Bossung Window Shift
st.subheader("3. Worst-Field Pupil OPD & 140 nm Dense Bossung Window Shift")
p1, p2, p3 = st.columns([1, 1, 1.35])
opd_lim = max(
    35.0,
    float(np.nanmax(np.abs(res.nom_opd_map_nm))),
    float(np.nanmax(np.abs(res.post_opd_map_nm))),
)

with p1:
    fig_opd1 = go.Figure(
        data=go.Heatmap(
            x=res.pupil_grid_xy,
            y=res.pupil_grid_xy,
            z=res.nom_opd_map_nm,
            colorscale="RdBu",
            zmin=-opd_lim,
            zmax=opd_lim,
            colorbar=dict(title="nm", len=0.75),
        )
    )
    fig_opd1.update_layout(
        title=f"Nominal OPD ({res.nom_max_wfe_nm:.2f} nm RMS)",
        xaxis_title="Pupil ρ_x",
        yaxis_title="Pupil ρ_y",
        yaxis_scaleanchor="x",
        height=330,
        margin=dict(l=40, r=10, t=35, b=35),
    )
    st.plotly_chart(fig_opd1, width="stretch")

with p2:
    fig_opd2 = go.Figure(
        data=go.Heatmap(
            x=res.pupil_grid_xy,
            y=res.pupil_grid_xy,
            z=res.post_opd_map_nm,
            colorscale="RdBu",
            zmin=-opd_lim,
            zmax=opd_lim,
            colorbar=dict(title="nm", len=0.75),
        )
    )
    fig_opd2.update_layout(
        title=f"Post-STOP OPD ({res.post_max_wfe_nm:.2f} nm RMS)",
        xaxis_title="Pupil ρ_x",
        yaxis_title="Pupil ρ_y",
        yaxis_scaleanchor="x",
        height=330,
        margin=dict(l=40, r=10, t=35, b=35),
    )
    st.plotly_chart(fig_opd2, width="stretch")

with p3:
    fig_boss = go.Figure()
    fig_boss.add_trace(
        go.Scatter(
            x=res.bossung_defocus_nm,
            y=res.bossung_cd_nom_nm,
            mode="lines+markers",
            name="Nominal Phase 1",
            line=dict(color="#22c55e", width=2.5),
        )
    )
    fig_boss.add_trace(
        go.Scatter(
            x=res.bossung_defocus_nm,
            y=res.bossung_cd_post_nm,
            mode="lines+markers",
            name="Post-STOP Real Machine",
            line=dict(color="#f97316", width=2.5, dash="dash"),
        )
    )
    fig_boss.add_hrect(
        y0=126.0,
        y1=154.0,
        fillcolor="rgba(34, 197, 94, 0.10)",
        line_width=0,
        annotation_text="±10% CD Window (126–154 nm)",
        annotation_position="top left",
    )
    fig_boss.update_layout(
        title="140 nm Dense L/S Bossung Shift",
        xaxis_title="Defocus (nm)",
        yaxis_title="Printed CD (nm)",
        height=330,
        margin=dict(l=45, r=15, t=35, b=35),
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig_boss, width="stretch")

# 4. STOP Error Budget Breakdown Bar Chart
st.subheader("4. STOP Error Budget Breakdown (Gravity vs. Vibration vs. Thermal vs. dn/dT vs. AF Tilt)")
b1, b2 = st.columns(2)
with b1:
    fig_bw = go.Figure(
        data=go.Bar(
            x=res.budget_categories,
            y=res.budget_wfe_pct,
            text=[f"{p:.1f}% ({v:.2f} nm)" for p, v in zip(res.budget_wfe_pct, res.budget_wfe_impact_nm)],
            textposition="outside",
            marker_color=["#38bdf8", "#a855f7", "#f59e0b", "#ef4444", "#ec4899"],
        )
    )
    fig_bw.update_layout(
        title="Wavefront / Focus Degradation Share (%)",
        yaxis_title="Share of STOP WFE Loss (%)",
        yaxis_range=[0, 115],
        height=320,
        margin=dict(l=45, r=15, t=35, b=40),
    )
    st.plotly_chart(fig_bw, width="stretch")

with b2:
    fig_bo = go.Figure(
        data=go.Bar(
            x=res.budget_categories,
            y=res.budget_overlay_pct,
            text=[f"{p:.1f}% ({v:.2f} nm)" for p, v in zip(res.budget_overlay_pct, res.budget_overlay_impact_nm)],
            textposition="outside",
            marker_color=["#38bdf8", "#a855f7", "#f59e0b", "#ef4444", "#ec4899"],
        )
    )
    fig_bo.update_layout(
        title="3σ Overlay Degradation Share (%)",
        yaxis_title="Share of STOP Overlay Loss (%)",
        yaxis_range=[0, 115],
        height=320,
        margin=dict(l=45, r=15, t=35, b=40),
    )
    st.plotly_chart(fig_bo, width="stretch")

with st.expander("Applied Relative 6-DOF Elastic Perturbations (Referenced to L1–L4 Optical Datum)"):
    rows_6dof = []
    for st_name in STATION_NAMES:
        d = res.effective_relative_6dof.get(st_name, {})
        rows_6dof.append(
            {
                "Station": st_name,
                "ΔX (nm)": round(float(d.get("dx_nm", 0.0)), 2),
                "ΔY (nm)": round(float(d.get("dy_nm", 0.0)), 2),
                "ΔZ (nm)": round(float(d.get("dz_nm", 0.0)), 2),
                "ΔRx (µrad)": round(float(d.get("rx_urad", 0.0)), 3),
                "ΔRy (µrad)": round(float(d.get("ry_urad", 0.0)), 3),
                "ΔRz (µrad)": round(float(d.get("rz_urad", 0.0)), 3),
            }
        )
    st.dataframe(pd.DataFrame(rows_6dof), width="stretch", hide_index=True)
