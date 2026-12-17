"""Public Studio Page 4: Live Coupled Structural-Thermal-Optical (STOP) Crash-Test."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from b2_sim.common.design_loader import DesignSpec, load_builtin_design
from b2_sim.common.machine_profiles import MachineProfile, get_active_machine_profile, safe_set_page_config
from b2_sim.common.plotting import SEM_COLORSCALE, gate_badge_html
from b2_sim.public_studio import (
    STOP_CRASH_PRESETS,
    MachineStopResult,
    run_machine_stop_audit,
)

safe_set_page_config(page_title="Live STOP Crash-Test", page_icon=":material/bolt:", layout="wide")

st.title(":material/bolt: Live Closed-Loop STOP Crash-Test Simulator")
profile = get_active_machine_profile()
active_design: DesignSpec = st.session_state.get("active_design") or load_builtin_design("SKY130 / 130 nm 6T SRAM Bitcell", grid_size=128)

st.caption(
    f"Couple structural vibration, thermal expansion & Corning 7980 thermo-optic dn/dT directly into "
    f"**{profile.display_name}** printing **{active_design.name}**. Compare recommended Invar/coldplate/isolator hardware vs. cheap budget failure modes."
)

# ---------------------------------------------------------------------------
# 1. One-Click Hardware Crash-Test Scenario Buttons
# ---------------------------------------------------------------------------
if "studio_stop_scenario" not in st.session_state:
    st.session_state["studio_stop_scenario"] = "Recommended Baseline"
    st.session_state["studio_stop_bridge"] = profile.bridge_material
    st.session_state["studio_stop_coldplates"] = bool(profile.has_coldplates)
    st.session_state["studio_stop_remote_laser"] = bool(profile.has_remote_laser)
    st.session_state["studio_stop_isolators"] = bool(profile.has_isolators)
    st.session_state["studio_stop_af"] = profile.autofocus_mode
    st.session_state["studio_stop_floor"] = "VC-C"
    st.session_state["studio_stop_soak"] = 4.0
    st.session_state["studio_stop_recal"] = True
    st.session_state["studio_stop_last_prof"] = profile.preset_id

# Sync hardware defaults automatically if the user switched active machine preset
if st.session_state.get("studio_stop_last_prof") != profile.preset_id and st.session_state.get("studio_stop_scenario") == "Recommended Baseline":
    st.session_state["studio_stop_bridge"] = profile.bridge_material
    st.session_state["studio_stop_coldplates"] = bool(profile.has_coldplates)
    st.session_state["studio_stop_remote_laser"] = bool(profile.has_remote_laser)
    st.session_state["studio_stop_isolators"] = bool(profile.has_isolators)
    st.session_state["studio_stop_af"] = profile.autofocus_mode
    st.session_state["studio_stop_last_prof"] = profile.preset_id

p_cols = st.columns(len(STOP_CRASH_PRESETS))
for col, (sc_name, sc_cfg) in zip(p_cols, STOP_CRASH_PRESETS.items()):
    is_cur = st.session_state["studio_stop_scenario"] == sc_name
    if col.button(sc_name, type="primary" if is_cur else "secondary", width="stretch", help=sc_cfg["description"]):
        st.session_state["studio_stop_scenario"] = sc_name
        st.session_state["studio_stop_bridge"] = sc_cfg["bridge_material"] or profile.bridge_material
        st.session_state["studio_stop_coldplates"] = profile.has_coldplates if sc_cfg["coldplates_on"] is None else bool(sc_cfg["coldplates_on"])
        st.session_state["studio_stop_remote_laser"] = profile.has_remote_laser if sc_cfg["remote_laser_on"] is None else bool(sc_cfg["remote_laser_on"])
        st.session_state["studio_stop_isolators"] = profile.has_isolators if sc_cfg["isolators_on"] is None else bool(sc_cfg["isolators_on"])
        st.session_state["studio_stop_af"] = sc_cfg["autofocus_mode"] or profile.autofocus_mode
        st.session_state["studio_stop_floor"] = str(sc_cfg["floor_class"])
        st.session_state["studio_stop_soak"] = float(sc_cfg["soak_time_hr"])
        st.session_state["studio_stop_recal"] = bool(sc_cfg["fiducial_recal_on"])
        st.rerun()

# Sidebar fine sliders
with st.sidebar:
    st.divider()
    st.subheader("STOP Environment & Frame")
    bridge_options = ["Zerodur", "Invar-36", "Steel-304", "Al-6061"]
    cur_b = st.session_state["studio_stop_bridge"]
    bridge_mat = st.selectbox("Metrology Bridge Material", bridge_options, index=bridge_options.index(cur_b) if cur_b in bridge_options else 1)
    floor_options = ["VC-C", "VC-A", "Noisy"]
    cur_fl = st.session_state["studio_stop_floor"]
    floor_cls = st.selectbox("Cleanroom Floor Vibration Class", floor_options, index=floor_options.index(cur_fl) if cur_fl in floor_options else 0)
    soak_hr = st.slider("Continuous Stepping Soak (hr)", 0.0, 8.0, float(st.session_state["studio_stop_soak"]), 0.5)
    cold_on = st.checkbox("Active Water-Cooled Coldplates", value=bool(st.session_state["studio_stop_coldplates"]))
    rem_on = st.checkbox("Remote Chilled Fiber Laser", value=bool(st.session_state["studio_stop_remote_laser"]))
    iso_on = st.checkbox("Pneumatic Vibration Isolators", value=bool(st.session_state["studio_stop_isolators"]))
    af_opts = ["3-Axis (Z, Rx, Ry)", "1-Axis Z-Only", "Fixed Z-Focus (Manual)"]
    cur_af = st.session_state["studio_stop_af"]
    af_mode = st.selectbox("Autofocus Mode", af_opts, index=af_opts.index(cur_af) if cur_af in af_opts else 0)
    recal_on = st.checkbox("Periodic Option-C Fiducial Recalibration", value=bool(st.session_state["studio_stop_recal"]))


@st.cache_data(show_spinner="Running coupled Mechanical-Thermal-Optical (STOP) simulation...", max_entries=16)
def _cached_stop(
    prof_json: str,
    design_name: str,
    mask_bytes: bytes,
    mask_shape: tuple[int, int],
    win_um: float,
    min_cd: float,
    rec_src: str,
    sc_name: str,
    b_mat: str,
    cold: bool,
    iso: bool,
    rem: bool,
    af: str,
    flr: str,
    soak: float,
    recal: bool,
) -> MachineStopResult:
    p = MachineProfile.model_validate_json(prof_json)
    arr = np.frombuffer(mask_bytes, dtype=np.float64).reshape(mask_shape).copy()
    d = DesignSpec(
        name=design_name,
        source_kind="builtin",
        target_mask=arr,
        window_width_um=win_um,
        pixel_size_nm=(win_um * 1000.0) / float(mask_shape[0]),
        recommended_min_cd_nm=min_cd,
        recommended_source_mode=rec_src,
    )
    return run_machine_stop_audit(
        profile=p,
        design=d,
        scenario_name=sc_name,
        bridge_material_override=b_mat,
        coldplates_override=cold,
        isolators_override=iso,
        remote_laser_override=rem,
        autofocus_override=af,
        floor_class=flr,
        soak_time_hr=soak,
        fiducial_recal_on=recal,
    )


stop_res = _cached_stop(
    profile.model_dump_json(),
    active_design.name,
    np.ascontiguousarray(active_design.target_mask, dtype=np.float64).tobytes(),
    active_design.target_mask.shape,
    float(active_design.window_width_um),
    float(active_design.recommended_min_cd_nm),
    active_design.recommended_source_mode,
    st.session_state["studio_stop_scenario"],
    bridge_mat,
    bool(cold_on),
    bool(iso_on),
    bool(rem_on),
    af_mode,
    floor_cls,
    float(soak_hr),
    bool(recal_on),
)

# Share last STOP summary with Page 2 report exporter
st.session_state["last_stop_summary"] = {
    "scenario_name": stop_res.scenario_name,
    "post_wfe_nm": stop_res.post_wfe_nm,
    "gate_wfe": stop_res.gate_statuses["post_wfe"],
    "post_strehl": stop_res.post_strehl,
    "gate_strehl": stop_res.gate_statuses["post_strehl"],
    "f1_hz": stop_res.f1_hz,
    "overlay_3s_nm": stop_res.overlay_3s_nm,
    "gate_overlay": stop_res.gate_statuses["post_overlay"],
    "post_design_epe_nm": stop_res.post_design_epe_nm,
    "post_design_topology": stop_res.post_design_topology,
    "gate_design": stop_res.gate_statuses["post_design"],
}

# ---------------------------------------------------------------------------
# 2. KPI Comparison Banner (Nominal vs Post-STOP)
# ---------------------------------------------------------------------------
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.markdown(gate_badge_html("Post-STOP RMS WFE", f"{stop_res.post_wfe_nm:.2f} nm", f"Nom {stop_res.nom_wfe_nm:.2f} nm", stop_res.gate_statuses["post_wfe"]), unsafe_allow_html=True)
k2.markdown(gate_badge_html("Post-STOP Strehl", f"{stop_res.post_strehl:.4f}", f"Nom {stop_res.nom_strehl:.4f}", stop_res.gate_statuses["post_strehl"]), unsafe_allow_html=True)
k3.markdown(gate_badge_html("1st Structural Mode", f"{stop_res.f1_hz:.1f} Hz", f"Vib {stop_res.rms_vibration_nm:.2f} nm", "PASS" if stop_res.f1_hz >= 120.0 else "MARGINAL"), unsafe_allow_html=True)
k4.markdown(gate_badge_html("Bridge Thermal Drift", f"{stop_res.option_c_drift_eff_nm:.1f} nm", f"Raw {stop_res.option_c_drift_raw_nm:.1f} nm", "PASS" if stop_res.option_c_drift_eff_nm < 10.0 else "FAIL"), unsafe_allow_html=True)
k5.markdown(gate_badge_html("3σ Multi-Layer Overlay", f"{stop_res.overlay_3s_nm:.2f} nm", stop_res.overlay_node_compat, stop_res.gate_statuses["post_overlay"]), unsafe_allow_html=True)
k6.markdown(gate_badge_html(f"{active_design.name[:16]} Print", f"{stop_res.post_design_epe_nm:.2f} nm EPE", f"{stop_res.post_design_topology} ({stop_res.post_design_fg}/{stop_res.post_design_holes})", stop_res.gate_statuses["post_design"]), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 3. Side-by-Side Nominal vs Post-STOP SEM + Overlay Variance Chart
# ---------------------------------------------------------------------------
c_left, c_right = st.columns([1.25, 1.0])

with c_left:
    fig_sem = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Nominal Unperturbed SEM (EPE={stop_res.nom_design_epe_nm:.2f} nm)",
            f"Post-STOP Crash-Test SEM ({stop_res.post_design_topology}, EPE={stop_res.post_design_epe_nm:.2f} nm)",
        ),
    )
    fig_sem.add_trace(go.Heatmap(z=stop_res.nom_design_sem, colorscale=SEM_COLORSCALE, showscale=False), row=1, col=1)
    fig_sem.add_trace(go.Heatmap(z=stop_res.post_design_sem, colorscale=SEM_COLORSCALE, showscale=False), row=1, col=2)
    for col_i in (1, 2):
        fig_sem.update_xaxes(showticklabels=False, row=1, col=col_i)
        fig_sem.update_yaxes(showticklabels=False, scaleanchor=f"x{col_i if col_i > 1 else ''}", scaleratio=1, row=1, col=col_i)
    fig_sem.update_layout(template="plotly_dark", height=390, margin=dict(l=10, r=10, t=42, b=10))
    st.plotly_chart(fig_sem, width="stretch")

with c_right:
    fig_ov = go.Figure(
        go.Bar(
            x=stop_res.overlay_var_pct,
            y=stop_res.overlay_names,
            orientation="h",
            marker_color="#38bdf8",
            text=[f"{v:.1f}%" for v in stop_res.overlay_var_pct],
            textposition="auto",
        )
    )
    fig_ov.update_layout(
        title=f"STOP Overlay / Perturbation Variance Share (3σ = {stop_res.overlay_3s_nm:.2f} nm)",
        xaxis_title="Variance Share (%)",
        template="plotly_dark",
        height=390,
        margin=dict(l=10, r=20, t=42, b=20),
    )
    st.plotly_chart(fig_ov, width="stretch")

# Telemetry breakdown table
st.dataframe(
    pd.DataFrame(
        [
            {"Parameter": "Scenario Preset", "Value": stop_res.scenario_name, "Physics Note": stop_res.notes},
            {"Parameter": "Bridge / Thermal Rise ΔT", "Value": f"{stop_res.bridge_material} | ΔT = {stop_res.lens_barrel_dt_k:.3f} K", "Physics Note": f"Residual corner tilt/dn focus shift = {stop_res.residual_defocus_corner_nm:.1f} nm"},
            {"Parameter": "Vibration Blur σ_vib", "Value": f"{stop_res.rms_vibration_nm:.2f} nm RMS", "Physics Note": f"Isolators={'ON' if stop_res.isolators_on else 'OFF'}, Floor={stop_res.floor_class}"},
            {"Parameter": "Fiducial Recalibration", "Value": f"{'Enabled' if recal_on else 'Disabled'}", "Physics Note": f"Raw thermal drift {stop_res.option_c_drift_raw_nm:.1f} nm -> Effective {stop_res.option_c_drift_eff_nm:.1f} nm"},
        ]
    ),
    width="stretch",
    hide_index=True,
)
