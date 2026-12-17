"""Public Studio Page 3: Interactive Multi-Machine 3D CAD & Ray-Trace Cutaway."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from b2_sim.common.machine_profiles import (
    MachineProfile,
    get_active_machine_profile,
    safe_set_page_config,
)
from b2_sim.common.plotting import gate_badge_html
from b2_sim.exp09_cad_assembly.multi_machine_cad import (
    MultiMachineCadResult,
    apply_exploded_offsets,
    build_cad_bom_csv,
    build_machine_cad,
    export_multi_machine_cad_bytes,
    extract_cutaway_mesh,
)

safe_set_page_config(page_title="3D CAD & Ray Cutaway", page_icon=":material/view_in_ar:", layout="wide")

st.title(":material/view_in_ar: Interactive 3D CAD & Ray-Trace Cutaway")
profile = get_active_machine_profile()
st.caption(
    f"Live `build123d` solid assembly for **{profile.display_name}** (BOM ${profile.total_bom_usd():,.0f}) "
    "with real 3D UV/vis ray-triangle clash detection, Exploded View, Cutaway/X-Ray, and STEP/STL export."
)

with st.sidebar:
    st.divider()
    st.subheader("3D CAD & Cutaway Controls")
    exploded_pct = st.slider("Exploded Assembly View (%)", 0.0, 100.0, 0.0, 5.0)
    cutaway_mode = st.checkbox("Cutaway Section (Clip X > 0 housings)", value=False)
    xray_mode = st.checkbox("X-Ray Optics Mode (Translucent Metal)", value=True)
    include_hood = st.checkbox("Include Cleanroom / Safety Enclosure Hood", value=True)
    show_rays = st.checkbox("Overlay 3D Optical Ray Bundles", value=True)


@st.cache_resource(show_spinner="Generating parametric 3D CAD solids & verifying ray clearances...")
def _cached_cad(prof_json: str, inc_hood: bool) -> MultiMachineCadResult:
    p = MachineProfile.model_validate_json(prof_json)
    return build_machine_cad(p, include_hood=inc_hood, tessellation_tol_mm=0.9, export_to_disk=False)


cad_res = _cached_cad(profile.model_dump_json(), bool(include_hood))

# ---------------------------------------------------------------------------
# 1. KPI Banner
# ---------------------------------------------------------------------------
bbox = cad_res.bounding_box_mm
k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(gate_badge_html("Ray-to-Metal Clashes", str(cad_res.total_clashes), "0 Clashes", cad_res.gate_statuses["ray_clashes"]), unsafe_allow_html=True)
k2.markdown(gate_badge_html("Min Ray Margin", f"{cad_res.min_ray_margin_mm:.2f} mm", "> 2.0 mm", cad_res.gate_statuses["min_ray_margin"]), unsafe_allow_html=True)
k3.markdown(gate_badge_html("Total Machine Mass", f"{cad_res.total_mass_kg:,.1f} kg", f"{len(cad_res.parts)} Solids", "PASS"), unsafe_allow_html=True)
k4.markdown(gate_badge_html("Footprint (L×W×H)", f"{bbox[0]:.0f}×{bbox[1]:.0f}×{bbox[2]:.0f} mm", "3D Envelope", "PASS"), unsafe_allow_html=True)
k5.markdown(gate_badge_html("Estimated BOM", f"${cad_res.bom_total_usd:,.0f}", profile.tier, "PASS"), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 2. Subsystem Visibility + Interactive 3D Plotly Viewport
# ---------------------------------------------------------------------------
subsystems = sorted({p.subsystem for p in cad_res.parts})
sel_subs = st.multiselect("Visible Subsystems", options=subsystems, default=subsystems)
sel_set = set(sel_subs)

offsets = apply_exploded_offsets(cad_res.parts, exploded_pct=exploded_pct)
fig3d = go.Figure()

for idx, part in enumerate(cad_res.parts):
    if part.subsystem not in sel_set:
        continue
    mesh = part.mesh
    if cutaway_mode and part.is_metal_housing:
        mesh = extract_cutaway_mesh(mesh, clip_x_positive=True)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        continue

    dx, dy, dz = offsets[idx]
    verts = mesh.vertices
    faces = mesh.faces
    op = part.opacity
    if xray_mode and part.is_metal_housing:
        op = min(op, 0.28)
    elif not part.is_metal_housing:
        op = max(op, 0.80)

    fig3d.add_trace(
        go.Mesh3d(
            x=verts[:, 0] + dx,
            y=verts[:, 1] + dy,
            z=verts[:, 2] + dz,
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            color=part.color,
            opacity=op,
            name=f"{part.name} ({part.mass_kg:.2f} kg)",
            hoverinfo="name",
            flatshading=True,
            showlegend=False,
        )
    )

if show_rays:
    for r_idx, poly in enumerate(cad_res.ray_polylines_mm):
        pts = poly["points_mm"]
        # Shift ray trace only minimally (rays live in optical column coordinates)
        col = "#38bdf8" if r_idx % 2 == 0 else "#a855f7"
        fig3d.add_trace(
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                mode="lines",
                line=dict(color=col, width=3.5),
                name="Optical Beam",
                showlegend=(r_idx == 0),
                hoverinfo="skip",
            )
        )

fig3d.update_layout(
    title=f"3D Interactive Machine Assembly — {cad_res.display_name} ({exploded_pct:.0f}% Exploded)",
    template="plotly_dark",
    height=620,
    scene=dict(
        aspectmode="data",
        xaxis_title="X (mm)",
        yaxis_title="Y (mm)",
        zaxis_title="Z Optical Axis (mm)",
        bgcolor="#0b1120",
    ),
    margin=dict(l=10, r=10, t=45, b=10),
)
st.plotly_chart(fig3d, width="stretch")

# ---------------------------------------------------------------------------
# 3. Clash Table & STEP / STL / BOM CSV Downloads
# ---------------------------------------------------------------------------
c_t1, c_t2 = st.columns([1.4, 1.0])
with c_t1:
    st.subheader("Ray-to-Metal Clearance & Subsystem Mass Breakdown")
    clash_map = {r.part_name: (r.clash_count, r.min_ray_margin_mm, r.status) for r in cad_res.clash_rows}
    rows = []
    for i, p in enumerate(cad_res.parts):
        dx, dy, dz = offsets[i]
        cl, mar, st_g = clash_map.get(p.name, (0, float("nan"), "OPTIC"))
        rows.append(
            {
                "Part": p.name,
                "Subsystem": p.subsystem,
                "Material": p.material_name,
                "Mass (kg)": round(p.mass_kg, 3),
                "CG Z (mm)": round(p.cg_mm[2] + dz, 1),
                "Clashes": cl,
                "Ray Margin (mm)": round(mar, 2) if np.isfinite(mar) else None,
                "Status": st_g,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=320)

with c_t2:
    st.subheader("Export Native CAD & BOM")
    st.info(
        f"System CG (Assembled): **({cad_res.system_cg_mm[0]:.1f}, {cad_res.system_cg_mm[1]:.1f}, {cad_res.system_cg_mm[2]:.1f}) mm**\n\n"
        f"{cad_res.notes}"
    )

    @st.cache_data(show_spinner="Exporting native OpenCASCADE STEP & STL files...", max_entries=6)
    def _cached_cad_exports(prof_json: str, inc_hood: bool) -> tuple[bytes, bytes, str]:
        p = MachineProfile.model_validate_json(prof_json)
        res_local = _cached_cad(prof_json, inc_hood)
        step_b, stl_b = export_multi_machine_cad_bytes(res_local)
        bom_csv = build_cad_bom_csv(res_local, p)
        return step_b, stl_b, bom_csv

    step_b, stl_b, bom_csv = _cached_cad_exports(profile.model_dump_json(), bool(include_hood))
    st.download_button(
        f"Download 3D CAD (.STEP, {len(step_b)/1024:.0f} KB)",
        data=step_b,
        file_name=f"{profile.preset_id}_machine.step",
        mime="application/octet-stream",
        width="stretch",
    )
    st.download_button(
        f"Download 3D Mesh (.STL, {len(stl_b)/1024:.0f} KB)",
        data=stl_b,
        file_name=f"{profile.preset_id}_machine.stl",
        mime="application/octet-stream",
        width="stretch",
    )
    st.download_button(
        "Download Mass & Costed BOM (.CSV)",
        data=bom_csv,
        file_name=f"{profile.preset_id}_cad_bom.csv",
        mime="text/csv",
        width="stretch",
    )
