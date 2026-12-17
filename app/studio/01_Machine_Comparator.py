"""Public Studio Page 1: Machine & Budget Studio (4 Tiers + Custom Machine Builder)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from b2_sim.common.machine_profiles import (
    PRESET_ORDER,
    MachineProfile,
    build_custom_profile,
    get_active_machine_profile,
    load_all_machine_presets,
    safe_set_page_config,
    set_active_machine_profile,
)

safe_set_page_config(page_title="Machine & Budget Studio", page_icon=":material/tune:", layout="wide")

st.title(":material/tune: Machine & Budget Studio")
st.caption(
    "Compare lithography architectures from a ~$2.5K open-hardware 405 nm maker tool up to a $5M+ 248 nm production scanner—or "
    "configure a custom machine and cascade its optics, modulator, frame, and BOM live into Printability, 3D CAD, and STOP Crash-Tests."
)

presets = load_all_machine_presets()
active_prof = get_active_machine_profile()

# ---------------------------------------------------------------------------
# 1. Interactive Machine Preset Cards
# ---------------------------------------------------------------------------
cols = st.columns(len(PRESET_ORDER))
for col, pid in zip(cols, PRESET_ORDER):
    p = presets[pid]
    is_active = active_prof.preset_id == pid
    bom_usd = p.total_bom_usd()
    min_cd = p.min_dense_cd_nm()
    dof_nm = p.theoretical_dof_nm()
    wt = p.estimated_write_time_min_per_cm2()
    border = "#38bdf8" if is_active else "#1e293b"
    bg = "rgba(56,189,248,0.10)" if is_active else "#111827"

    with col:
        st.markdown(
            f"""
            <div style="border:1.5px solid {border};background:{bg};border-radius:10px;padding:14px;min-height:225px;">
              <div style="font-size:0.72rem;color:#38bdf8;font-weight:700;text-transform:uppercase;">{p.tier}</div>
              <div style="font-size:1.08rem;font-weight:700;color:#f8fafc;margin:4px 0;">{p.display_name}</div>
              <div style="font-size:1.25rem;font-weight:800;color:#22d3ee;margin-bottom:6px;">${bom_usd:,.0f}</div>
              <div style="font-size:0.80rem;color:#cbd5e1;line-height:1.45;">
                <b>Optics:</b> {p.wavelength_nm:.0f} nm &middot; NA {p.na_image:.2f} &middot; {p.demagnification:.0f}x<br/>
                <b>Min Dense CD:</b> {min_cd:.0f} nm<br/>
                <b>Total DoF:</b> &plusmn;{0.5 * dof_nm:.0f} nm<br/>
                <b>Speed (1 cm&sup2;):</b> {wt:.2f} min<br/>
                <b>Target:</b> {p.target_apps}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        btn_label = "Active Machine" if is_active else f"Select {p.display_name.split()[0]}"
        if st.button(
            btn_label,
            key=f"select_preset_{pid}",
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            set_active_machine_profile(p)
            st.rerun()

# ---------------------------------------------------------------------------
# 2. Cost vs Resolution Pareto & Side-by-Side Comparison Matrix
# ---------------------------------------------------------------------------
st.subheader("Cost vs. Resolution Pareto & Architecture Matrix")
c_left, c_right = st.columns([1.25, 1.0])

all_compare: list[MachineProfile] = [presets[pid] for pid in PRESET_ORDER]
if active_prof.preset_id == "custom":
    all_compare.append(active_prof)

with c_left:
    fig_pareto = go.Figure()
    for p in all_compare:
        bom = p.total_bom_usd()
        cd = p.min_dense_cd_nm()
        is_sel = p.preset_id == active_prof.preset_id
        fig_pareto.add_trace(
            go.Scatter(
                x=[bom],
                y=[cd],
                mode="markers+text",
                name=p.display_name,
                text=[f"{p.display_name}<br>${bom:,.0f} · {cd:.0f} nm"],
                textposition="top center",
                marker=dict(
                    size=22 if is_sel else 14,
                    symbol="star" if is_sel else "circle",
                    color="#38bdf8" if p.preset_id == "flagship_b2_266" else ("#f59e0b" if is_sel else "#94a3b8"),
                    line=dict(width=2, color="#f8fafc" if is_sel else "#0f172a"),
                ),
            )
        )
    fig_pareto.add_hline(y=180.0, line_dash="dash", line_color="#22c55e", annotation_text="180 nm CMOS Threshold")
    fig_pareto.add_hline(y=130.0, line_dash="dot", line_color="#38bdf8", annotation_text="130 nm CMOS Target")
    fig_pareto.update_layout(
        title="Hardware BOM ($) vs. Minimum Printable Half-Pitch CD (nm)",
        xaxis_title="Estimated Hardware BOM (USD, log scale)",
        yaxis_title="Minimum Dense Half-Pitch CD (nm, log scale)",
        xaxis_type="log",
        yaxis_type="log",
        template="plotly_dark",
        height=400,
        showlegend=False,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig_pareto, width="stretch")

with c_right:
    # Stacked BOM Breakdown across machines
    sub_names = [
        "1. Illumination Source",
        "2. Projection Optics",
        "3. Pattern Modulator",
        "4. Stage & Frame",
        "5. Metrology & Env",
    ]
    fig_bom = go.Figure()
    for sub in sub_names:
        vals = []
        names = []
        for p in all_compare:
            _, items = p.estimate_bom()
            vals.append(sum(i.total_usd for i in items if i.subsystem == sub))
            names.append(p.display_name.split()[0] + (" (Custom)" if p.preset_id == "custom" else ""))
        fig_bom.add_trace(go.Bar(name=sub, x=names, y=vals))
    fig_bom.update_layout(
        barmode="stack",
        title="Subsystem Cost Breakdown (USD, log scale recommended below $200K)",
        yaxis_title="Subsystem Cost (USD)",
        yaxis_type="log",
        template="plotly_dark",
        height=400,
        legend=dict(orientation="h", y=-0.22),
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig_bom, width="stretch")

# Spec comparison table
spec_rows = []
for p in all_compare:
    spec_rows.append(
        {
            "Machine": p.display_name,
            "BOM (USD)": f"${p.total_bom_usd():,.0f}",
            "Wavelength": f"{p.wavelength_nm:.0f} nm",
            "NA / Mag": f"{p.na_image:.2f} / {p.demagnification:.0f}×",
            "Min Dense CD": f"{p.min_dense_cd_nm():.1f} nm",
            "Min Iso CD": f"{p.min_iso_cd_nm():.1f} nm",
            "Total DoF": f"±{0.5 * p.theoretical_dof_nm():.0f} nm",
            "OS³L Grid": f"{p.virtual_grid_nm:.1f} nm" if p.is_maskless else "Reticle (Analog)",
            "Dual-DMD SMO": "Yes" if p.enable_dual_dmd_smo else "No",
            "Bridge": p.bridge_material,
            "Isolators": f"{p.isolator_freq_hz:.1f} Hz" if p.has_isolators else "None",
            "Autofocus": p.autofocus_mode,
            "Write Time": f"{p.estimated_write_time_min_per_cm2():.2f} min/cm²",
        }
    )
st.dataframe(pd.DataFrame(spec_rows), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# 3. Custom Machine Builder + Live BOM & YAML Export
# ---------------------------------------------------------------------------
st.subheader(":material/build: Custom Machine Builder")
with st.form("custom_machine_builder"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Source & Projection Optics**")
        base_seed = st.selectbox(
            "Start from Base Preset",
            options=list(PRESET_ORDER),
            index=list(PRESET_ORDER).index(active_prof.preset_id) if active_prof.preset_id in PRESET_ORDER else 2,
            format_func=lambda k: presets[k].display_name,
        )
        wl_nm = st.select_slider("Wavelength (nm)", options=[193.0, 248.0, 266.0, 325.0, 365.0, 405.0], value=float(active_prof.wavelength_nm) if active_prof.wavelength_nm in [193.0, 248.0, 266.0, 325.0, 365.0, 405.0] else 266.0)
        na_img = st.slider("Image-Side NA", 0.15, 0.90, float(active_prof.na_image), 0.01)
        mag = st.slider("Demagnification (×)", 4.0, 80.0, float(active_prof.demagnification), 2.0)
        base_wfe = st.slider("Baseline Optical RMS WFE (nm)", 3.0, 60.0, float(active_prof.baseline_rms_wfe_nm), 0.5)

    with c2:
        st.markdown("**Modulator & Illumination RET**")
        mod_choice = st.selectbox(
            "Pattern Modulator",
            [
                "TI DLP9500UV Quartz (10.8 um, 23.1 kHz)",
                "TI DLP7000UV (13.68 um, 32.5 kHz)",
                "TI DLP4500 (7.56 um, 4.2 kHz)",
                "Physical 6-inch Quartz Reticle (4x Scanner)",
            ],
            index=0,
        )
        enable_os3l = st.checkbox("Enable OS³L Oblique Continuous Scan", value=bool(active_prof.enable_os3l))
        oblique_k = st.slider("Oblique Interlace Factor K", 1, 16, int(active_prof.oblique_k), 1)
        enable_smo = st.checkbox("Enable Dual-DMD Source-Mask Optimization (SMO)", value=bool(active_prof.enable_dual_dmd_smo))
        scan_spd = st.slider("Scan Speed (mm/s)", 0.5, 50.0, float(min(50.0, active_prof.scan_speed_mm_s)), 0.5)

    with c3:
        st.markdown("**Frame, Isolation & Metrology**")
        bridge_mat = st.selectbox("Metrology Bridge Material", ["Zerodur", "Invar-36", "Steel-304", "Al-6061"], index=["Zerodur", "Invar-36", "Steel-304", "Al-6061"].index(active_prof.bridge_material) if active_prof.bridge_material in {"Zerodur", "Invar-36", "Steel-304", "Al-6061"} else 1)
        gantry_mat = st.selectbox("Gantry Column Material", ["Invar-36", "Steel-304", "Al-6061"], index=["Invar-36", "Steel-304", "Al-6061"].index(active_prof.gantry_material) if active_prof.gantry_material in {"Invar-36", "Steel-304", "Al-6061"} else 1)
        base_mat = st.selectbox("Baseplate Material", ["Granite", "Steel-304", "Al-6061"], index=["Granite", "Steel-304", "Al-6061"].index(active_prof.base_material) if active_prof.base_material in {"Granite", "Steel-304", "Al-6061"} else 0)
        af_mode = st.selectbox("Autofocus Control", ["3-Axis (Z, Rx, Ry)", "1-Axis Z-Only", "Fixed Z-Focus (Manual)"], index=["3-Axis (Z, Rx, Ry)", "1-Axis Z-Only", "Fixed Z-Focus (Manual)"].index(active_prof.autofocus_mode))
        c3a, c3b, c3c = st.columns(3)
        has_iso = c3a.checkbox("Isolators", value=bool(active_prof.has_isolators))
        has_cold = c3b.checkbox("Coldplates", value=bool(active_prof.has_coldplates))
        has_amc = c3c.checkbox("ULPA+AMC", value=bool(active_prof.has_ulpa_amc))

    submitted = st.form_submit_button("Apply Custom Machine Configuration", type="primary", width="stretch")

if submitted:
    px_map = {
        "TI DLP9500UV Quartz (10.8 um, 23.1 kHz)": (10.8, 23.1),
        "TI DLP7000UV (13.68 um, 32.5 kHz)": (13.68, 32.5),
        "TI DLP4500 (7.56 um, 4.2 kHz)": (7.56, 4.2),
        "Physical 6-inch Quartz Reticle (4x Scanner)": (0.0, 0.0),
    }
    dmd_px, dmd_khz = px_map[mod_choice]
    custom_prof = build_custom_profile(
        base_preset_id=base_seed,
        wavelength_nm=float(wl_nm),
        na_image=float(na_img),
        demagnification=float(mag),
        baseline_rms_wfe_nm=float(base_wfe),
        modulator_type=mod_choice,
        dmd_pixel_um=dmd_px,
        dmd_max_rate_khz=dmd_khz,
        enable_os3l=bool(enable_os3l),
        oblique_k=int(oblique_k),
        enable_dual_dmd_smo=bool(enable_smo),
        scan_speed_mm_s=float(scan_spd),
        bridge_material=bridge_mat,
        gantry_material=gantry_mat,
        base_material=base_mat,
        autofocus_mode=af_mode,
        has_isolators=bool(has_iso),
        has_coldplates=bool(has_cold),
        has_ulpa_amc=bool(has_amc),
    )
    set_active_machine_profile(custom_prof)
    st.success(f"Updated active machine to {custom_prof.display_name} — Estimated BOM: ${custom_prof.total_bom_usd():,.0f}")
    st.rerun()

# Active Machine Detailed Line-Item BOM & YAML Download
cur_prof = get_active_machine_profile()
bom_total, bom_items = cur_prof.estimate_bom()
with st.expander(f"Active Machine Line-Item BOM (${bom_total:,.0f}) & YAML Export"):
    st.dataframe(
        pd.DataFrame([b.model_dump() for b in bom_items]),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        label="Download Active Machine Config (.yaml)",
        data=cur_prof.to_yaml_str(),
        file_name=f"{cur_prof.preset_id}.yaml",
        mime="text/yaml",
    )
