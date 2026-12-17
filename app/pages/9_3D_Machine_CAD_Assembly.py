"""Experiment 9: Parametric 3D Machine CAD Assembly & Ray-to-Metal Clash Check."""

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
from b2_sim.common.plotting import gate_badge_html
from b2_sim.exp09_cad_assembly import (
    Exp09CadConfig,
    Exp09CadResult,
    export_cad_artifacts,
    load_exp09_config,
    run_exp09_cad_assembly,
)

safe_set_page_config(
    page_title="Exp 9: 3D Machine CAD Assembly",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
)

st.title("Experiment 9: Parametric 3D machine CAD assembly & ray-to-metal clash check")
st.caption(
    "Full 8-subsystem build123d solid assembly of Architecture B2-Catadioptric driven directly by "
    "Phase 1 Optiland coordinates (WD = 12.46 mm, 50× NA = 0.65), with live 3D UV ray-triangle clash verification."
)
render_lab_machine_context_callout()

default_cfg = load_exp09_config()


@st.cache_resource(show_spinner="Building parametric 3D CAD assembly & running ray-clash check...")
def _cached_build_cad(cfg_json: str) -> Exp09CadResult:
    cfg = Exp09CadConfig.model_validate_json(cfg_json)
    return run_exp09_cad_assembly(cfg=cfg, export_files=False)


# ---------------- Sidebar Controls ----------------
with st.sidebar:
    st.header("Exp 9 CAD parameters")

    if st.button("Reset to B2 baseline", width="stretch"):
        for k in list(st.session_state.keys()):
            if k.startswith("exp09_"):
                del st.session_state[k]
        st.rerun()

    bridge_material = st.selectbox(
        "Metrology bridge material",
        options=["Invar-36", "Steel-304", "Al-6061"],
        index=["Invar-36", "Steel-304", "Al-6061"].index(default_cfg.bridge_material),
        key="exp09_bridge_mat",
    )
    gantry_wall_mm = st.slider(
        "Gantry wall thickness (mm)",
        min_value=15.0,
        max_value=50.0,
        value=float(default_cfg.gantry_wall_thickness_mm),
        step=5.0,
        key="exp09_gantry_wall",
    )
    baseplate_mm = st.slider(
        "Granite baseplate thickness (mm)",
        min_value=80.0,
        max_value=200.0,
        value=float(default_cfg.baseplate_thickness_mm),
        step=10.0,
        key="exp09_baseplate",
    )
    wafer_diam_mm = st.slider(
        "Silicon wafer diameter (mm)",
        min_value=50.0,
        max_value=150.0,
        value=float(default_cfg.wafer_diameter_mm),
        step=25.0,
        key="exp09_wafer_d",
    )
    abbe_offset_mm = st.slider(
        "Encoder Abbe offset h_Abbe (mm)",
        min_value=2.0,
        max_value=15.0,
        value=float(default_cfg.abbe_offset_mm),
        step=0.5,
        key="exp09_abbe",
    )
    option_c_offset_mm = st.slider(
        "Option-C pod offset B (mm)",
        min_value=28.0,
        max_value=55.0,
        value=float(default_cfg.option_c_offset_mm),
        step=1.0,
        key="exp09_optc",
    )
    pupil_shaper = st.selectbox(
        "Pupil shaper hardware",
        options=["Motorized 5-Slot Aperture Wheel", "Second Pupil-Plane DMD"],
        index=["Motorized 5-Slot Aperture Wheel", "Second Pupil-Plane DMD"].index(
            default_cfg.pupil_shaper_mode
        ),
        key="exp09_shaper",
    )

    st.divider()
    st.subheader("3D viewport controls")
    show_hood = st.toggle("Show ULPA + AMC hood", value=True, key="exp09_show_hood")
    show_rays = st.toggle("Show 266 nm UV ray bundles", value=True, key="exp09_show_rays")
    housing_opacity = st.slider(
        "Metal housing opacity",
        min_value=0.15,
        max_value=1.0,
        value=0.85,
        step=0.05,
        key="exp09_opacity",
    )

    active_cfg = Exp09CadConfig(
        bridge_material=bridge_material,
        gantry_material=default_cfg.gantry_material,
        granite_width_mm=default_cfg.granite_width_mm,
        granite_depth_mm=default_cfg.granite_depth_mm,
        baseplate_thickness_mm=baseplate_mm,
        gantry_wall_thickness_mm=gantry_wall_mm,
        wafer_diameter_mm=wafer_diam_mm,
        abbe_offset_mm=abbe_offset_mm,
        option_c_offset_mm=option_c_offset_mm,
        pupil_shaper_mode=pupil_shaper,
        isolator_freq_hz=default_cfg.isolator_freq_hz,
        include_hood=True,
        tessellation_tolerance_mm=default_cfg.tessellation_tolerance_mm,
        gates=default_cfg.gates,
    )

    st.download_button(
        "Export config YAML",
        data=yaml.safe_dump(active_cfg.model_dump(), sort_keys=False),
        file_name="exp09_cad_assembly.yaml",
        mime="text/yaml",
        width="stretch",
    )

# ---------------- Run / Load Cached CAD Assembly ----------------
res = _cached_build_cad(active_cfg.model_dump_json())

# ---------------- Top Pass/Fail Gate Banner ----------------
g1, g2, g3, g4 = st.columns(4)
with g1:
    st.markdown(
        gate_badge_html(
            "3D Ray-to-Metal Clashes",
            f"{res.total_clashes}",
            f"= {active_cfg.gates.max_ray_clashes}",
            res.gate_statuses["ray_clashes"],
        ),
        unsafe_allow_html=True,
    )
with g2:
    st.markdown(
        gate_badge_html(
            "Min Ray-to-Housing Margin",
            f"{res.min_ray_margin_mm:.2f} mm",
            f">= {active_cfg.gates.min_ray_margin_mm:.1f} mm",
            res.gate_statuses["min_ray_margin"],
        ),
        unsafe_allow_html=True,
    )
with g3:
    st.markdown(
        gate_badge_html(
            "Stage Abbe Offset (h_Abbe)",
            f"{res.abbe_offset_mm:.2f} mm",
            f"<= {active_cfg.gates.max_abbe_offset_mm:.1f} mm",
            res.gate_statuses["abbe_offset"],
        ),
        unsafe_allow_html=True,
    )
with g4:
    st.markdown(
        gate_badge_html(
            "Option-C Pod Clearance",
            f"{res.option_c_clearance_mm:.2f} mm",
            f">= {active_cfg.gates.min_option_c_clearance_mm:.1f} mm",
            res.gate_statuses["option_c_clearance"],
        ),
        unsafe_allow_html=True,
    )

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total machine mass", f"{res.total_mass_kg:.1f} kg")
m2.metric(
    "System CG (X, Y, Z)",
    f"({res.system_cg_mm[0]:.1f}, {res.system_cg_mm[1]:.1f}, {res.system_cg_mm[2]:.1f}) mm",
)
m3.metric(
    "Machine envelope",
    f"{res.bounding_box_mm[0]:.0f} × {res.bounding_box_mm[1]:.0f} × {res.bounding_box_mm[2]:.0f} mm",
)
m4.metric("CAD rebuild + clash time", f"{res.build_time_s:.2f} s")

# ---------------- Interactive 3D CAD + UV Ray Viewport ----------------
st.subheader("Interactive 3D machine CAD assembly & live 266 nm UV ray bundles")

all_subsystems = sorted({p.subsystem for p in res.parts})
default_visible = [
    s for s in all_subsystems if show_hood or not s.startswith("8.")
]
visible_subsystems = st.multiselect(
    "Visible mechanical & optical subsystems",
    options=all_subsystems,
    default=default_visible,
    key="exp09_vis_sub",
)

fig = go.Figure()

for part in res.parts:
    if part.subsystem not in visible_subsystems:
        continue
    if not show_hood and part.subsystem.startswith("8."):
        continue
    mesh = part.mesh
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        continue
    v = mesh.vertices
    f = mesh.faces
    op = min(part.opacity, housing_opacity) if part.is_metal_housing else part.opacity
    fig.add_trace(
        go.Mesh3d(
            x=v[:, 0],
            y=v[:, 1],
            z=v[:, 2],
            i=f[:, 0],
            j=f[:, 1],
            k=f[:, 2],
            name=part.name,
            color=part.color,
            opacity=op,
            flatshading=True,
            lighting={"ambient": 0.55, "diffuse": 0.75, "specular": 0.25, "roughness": 0.6},
            hovertemplate=(
                f"<b>{part.name}</b><br>"
                f"Subsystem: {part.subsystem}<br>"
                f"Material: {part.material_name}<br>"
                f"Mass: {part.mass_kg:.2f} kg<extra></extra>"
            ),
            showlegend=True,
        )
    )

if show_rays:
    # Combine rays by field into single Scatter3d traces with None separators for fast WebGL rendering
    field_colors = {
        "Center (0,0)": "#c084fc",
        "Corner (+1,+1)": "#38bdf8",
        "Corner (-1,+1)": "#22d3ee",
        "Corner (+1,-1)": "#f472b6",
        "Corner (-1,-1)": "#fb7185",
    }
    grouped: dict[str, tuple[list[float | None], list[float | None], list[float | None]]] = {}
    for poly in res.ray_polylines_mm:
        lbl = poly["field"]
        if lbl not in grouped:
            grouped[lbl] = ([], [], [])
        xs, ys, zs = grouped[lbl]
        pts = poly["points_mm"]
        xs.extend(pts[:, 0].tolist() + [None])
        ys.extend(pts[:, 1].tolist() + [None])
        zs.extend(pts[:, 2].tolist() + [None])

    for lbl, (xs, ys, zs) in grouped.items():
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                name=f"UV 266 nm: {lbl}",
                line={"color": field_colors.get(lbl, "#a855f7"), "width": 3},
            )
        )

fig.update_layout(
    height=680,
    margin={"l": 0, "r": 0, "t": 10, "b": 0},
    paper_bgcolor="#0f172a",
    scene={
        "xaxis": {"title": "X (mm)", "backgroundcolor": "#0f172a", "gridcolor": "#1e293b", "color": "#cbd5e1"},
        "yaxis": {"title": "Y (mm)", "backgroundcolor": "#0f172a", "gridcolor": "#1e293b", "color": "#cbd5e1"},
        "zaxis": {"title": "Z (mm)", "backgroundcolor": "#0f172a", "gridcolor": "#1e293b", "color": "#cbd5e1"},
        "aspectmode": "data",
        "camera": {"eye": {"x": 1.45, "y": -1.55, "z": 0.95}},
    },
    legend={
        "font": {"color": "#e2e8f0", "size": 11},
        "bgcolor": "rgba(15, 23, 42, 0.78)",
        "x": 0.01,
        "y": 0.99,
    },
)
st.plotly_chart(fig, width="stretch")

# ---------------- Tables: Clash Matrix & Subsystem Mass/CG ----------------
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("3D ray-to-metal clash & margin matrix")
    clash_df = pd.DataFrame(
        [
            {
                "Metal housing": r.part_name,
                "Subsystem": r.subsystem,
                "Clashes": r.clash_count,
                "Min margin (mm)": round(r.min_ray_margin_mm, 2),
                "Gate": r.status,
            }
            for r in res.clash_rows
        ]
    )
    st.dataframe(clash_df, width="stretch", hide_index=True)

with col_right:
    st.subheader("Subsystem mass & center-of-gravity breakdown")
    mass_df = pd.DataFrame(
        [
            {
                "Component": p.name,
                "Material": p.material_name,
                "Volume (cm³)": round(p.volume_cm3, 1),
                "Mass (kg)": round(p.mass_kg, 2),
                "CG X (mm)": round(p.cg_mm[0], 1),
                "CG Y (mm)": round(p.cg_mm[1], 1),
                "CG Z (mm)": round(p.cg_mm[2], 1),
            }
            for p in res.parts
        ]
    )
    st.dataframe(mass_df, width="stretch", hide_index=True)

# ---------------- STEP / STL / Manifest Export ----------------
st.divider()
st.subheader("Manufacturable CAD export (STEP, STL & manifest)")

step_file = ROOT / "artifacts" / "cad" / "b2_full_machine.step"
stl_file = ROOT / "artifacts" / "cad" / "b2_full_machine.stl"
manifest_file = ROOT / "artifacts" / "exp09_cad_manifest.json"

c_exp, c_step, c_stl, c_man = st.columns(4)
with c_exp:
    if st.button("Save STEP / STL / Manifest", type="primary", width="stretch"):
        with st.spinner("Exporting B-Rep STEP, STL & JSON manifest..."):
            export_cad_artifacts(res, root=ROOT)
        st.success("Exported STEP, STL, and exp09_cad_manifest.json.")

with c_step:
    if step_file.exists():
        st.download_button(
            f"Download STEP ({step_file.stat().st_size / 1e6:.2f} MB)",
            data=step_file.read_bytes(),
            file_name="b2_full_machine.step",
            mime="application/step",
            width="stretch",
        )
    else:
        st.info("Click Save STEP / STL / Manifest first.")

with c_stl:
    if stl_file.exists():
        st.download_button(
            f"Download STL ({stl_file.stat().st_size / 1e6:.2f} MB)",
            data=stl_file.read_bytes(),
            file_name="b2_full_machine.stl",
            mime="model/stl",
            width="stretch",
        )

with c_man:
    if manifest_file.exists():
        st.download_button(
            "Download CAD manifest JSON",
            data=manifest_file.read_bytes(),
            file_name="exp09_cad_manifest.json",
            mime="application/json",
            width="stretch",
        )
