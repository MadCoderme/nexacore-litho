"""Public Studio Page 2: Universal Chip Design Upload & AI Printability Audit."""

from __future__ import annotations

import json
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

from b2_sim.common.config import get_project_root
from b2_sim.common.design_loader import (
    BUILTIN_DESIGN_NAMES,
    DesignSpec,
    inspect_gds_oas_bytes,
    load_builtin_design,
    load_gds_oas_design,
    load_raster_design,
    load_svg_design,
    mask_to_gds_bytes,
)
from b2_sim.common.machine_profiles import MachineProfile, get_active_machine_profile, safe_set_page_config
from b2_sim.common.plotting import SEM_COLORSCALE, gate_badge_html
from b2_sim.common.report_exporter import generate_audit_html, generate_audit_markdown, mask_to_png_bytes
from b2_sim.exp08_barc_overlay.barc_tmm import SUBSTRATE_OPTICAL_CONSTANTS
from b2_sim.public_studio import (
    PrintabilityAuditResult,
    compare_design_across_all_presets,
    run_printability_audit,
)

safe_set_page_config(page_title="Design Upload & AI Printability Audit", page_icon=":material/upload_file:", layout="wide")

st.title(":material/upload_file: Chip Design Upload & AI Printability Audit")
profile = get_active_machine_profile()
st.caption(
    f"Active Machine: **{profile.display_name}** ({profile.wavelength_nm:.0f} nm · NA {profile.na_image:.2f} · "
    f"{profile.demagnification:.0f}× · Est. Min CD {profile.min_dense_cd_nm():.0f} nm). Test built-in Open-Silicon cells or upload your own GDSII/OASIS/SVG/Image."
)

# ---------------------------------------------------------------------------
# 1. Design Source Selector (Built-in vs GDS/OAS vs SVG/Raster)
# ---------------------------------------------------------------------------
mode = st.segmented_control(
    "Design Input Source",
    options=["Built-in Open-Silicon Library", "Upload GDSII / OASIS", "Upload SVG / PNG / JPG"],
    default="Built-in Open-Silicon Library",
) or "Built-in Open-Silicon Library"

design: DesignSpec | None = None
upload_error: str | None = None

with st.container(border=True):
    if mode == "Built-in Open-Silicon Library":
        c1, c2 = st.columns([2.2, 1.0])
        with c1:
            selected_name = st.selectbox(
                "Select Benchmark Test Vehicle",
                options=list(BUILTIN_DESIGN_NAMES),
                index=0,
            )
        with c2:
            invert_bi = st.checkbox("Invert Mask Polarity", value=False, key="bi_invert")
        design = load_builtin_design(selected_name, grid_size=128, invert_polarity=invert_bi)
        st.caption(design.notes)

    elif mode == "Upload GDSII / OASIS":
        up_gds = st.file_uploader("Upload .gds, .gdsii, or .oas layout (max 10 MB)", type=["gds", "gdsii", "oas", "oasis"])
        if up_gds is not None:
            try:
                raw_b = up_gds.getvalue()
                meta = inspect_gds_oas_bytes(raw_b, up_gds.name)
                c1, c2, c3, c4 = st.columns(4)
                cell_name = c1.selectbox("Cell", options=meta["cell_names"], index=meta["cell_names"].index(meta["default_cell"]))
                layers = meta["layers_by_cell"].get(cell_name, [])
                layer_opts = ["All Layers"] + [f"L{ld[0]}:D{ld[1]}" for ld in layers]
                layer_str = c2.selectbox("Layer Filter", options=layer_opts)
                layer_filter = None if layer_str == "All Layers" else layers[layer_opts.index(layer_str) - 1]
                bb = meta["bbox_um_by_cell"].get(cell_name, (-1.0, -1.0, 1.0, 1.0))
                cx_def = 0.5 * (bb[0] + bb[2])
                cy_def = 0.5 * (bb[1] + bb[3])
                win_w = c3.slider("Window Width (µm)", 0.5, 20.0, float(np.clip(max(bb[2] - bb[0], bb[3] - bb[1], 1.024), 0.5, 10.0)), 0.25)
                invert_gds = c4.checkbox("Invert Polarity", value=False)
                rc1, rc2 = st.columns(2)
                cx_roi = rc1.number_input("ROI Center X (µm)", value=float(cx_def), step=0.25)
                cy_roi = rc2.number_input("ROI Center Y (µm)", value=float(cy_def), step=0.25)
                design = load_gds_oas_design(
                    raw_b,
                    up_gds.name,
                    cell_name=cell_name,
                    layer_filter=layer_filter,
                    roi_center_um=(float(cx_roi), float(cy_roi)),
                    window_width_um=float(win_w),
                    grid_size=128,
                    invert_polarity=invert_gds,
                )
            except ValueError as exc:
                upload_error = str(exc)
            except Exception as exc:
                upload_error = f"Could not load GDSII/OASIS file: {exc}"
        else:
            st.info("Drop a `.gds`, `.gdsii`, or `.oas` file above, or switch to the Built-in Open-Silicon Library.")

    else:  # SVG / Raster
        up_img = st.file_uploader("Upload .svg, .png, .jpg, or .bmp artwork (max 10 MB)", type=["svg", "png", "jpg", "jpeg", "bmp"])
        if up_img is not None:
            try:
                raw_b = up_img.getvalue()
                c1, c2, c3 = st.columns(3)
                win_w = c1.slider("Physical Window Width (µm)", 0.5, 40.0, 2.0, 0.25)
                thresh = c2.slider("Binary Threshold (Raster)", 0.1, 0.9, 0.5, 0.05)
                invert_img = c3.checkbox("Invert Polarity", value=False)
                if Path(up_img.name).suffix.lower() == ".svg":
                    design = load_svg_design(raw_b, up_img.name, window_width_um=float(win_w), grid_size=128, invert_polarity=invert_img)
                else:
                    design = load_raster_design(raw_b, up_img.name, window_width_um=float(win_w), grid_size=128, threshold=float(thresh), invert_polarity=invert_img)
                if design.gds_bytes:
                    st.download_button(
                        "Download Converted .GDS",
                        data=design.gds_bytes,
                        file_name=f"{design.name}.gds",
                        mime="application/octet-stream",
                    )
            except ValueError as exc:
                upload_error = str(exc)
            except Exception as exc:
                upload_error = f"Could not decode vector/image file: {exc}"
        else:
            st.info("Upload an SVG logo, MEMS mask PNG/JPG, or waveguide artwork to simulate real lithography.")

if upload_error:
    st.error(upload_error, icon=":material/error:")

if design is not None:
    st.session_state["active_design"] = design

    # -----------------------------------------------------------------------
    # 2. Audit Controls
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.divider()
        st.subheader("Printability Controls")
        src_opt = st.selectbox(
            "Illumination Pupil",
            ["Auto", "Quasar", "Annular", "Cross-Quad", "X-Dipole", "Y-Dipole", "Conventional"],
            index=0,
        )
        defocus_nm = st.slider("Defocus Offset (nm)", -300.0, 300.0, 0.0, 20.0)
        substrate = st.selectbox("Substrate Stack", list(SUBSTRATE_OPTICAL_CONSTANTS.keys()), index=0)
        barc_on = st.checkbox("Enable Anti-Reflective BARC", value=True)
        run_dilt_toggle = st.checkbox("Run AI DILT Mask Repair (PyTorch)", value=True)
        dilt_iters = st.slider("AI DILT Iterations (Public Cap 100)", 15, 100, 70, 5, disabled=not run_dilt_toggle)

    @st.cache_data(show_spinner="Running Vector Abbe Optics, Resist Chemistry & AI DILT...", max_entries=16)
    def _cached_audit(
        prof_json: str,
        design_name: str,
        mask_bytes: bytes,
        mask_shape: tuple[int, int],
        win_um: float,
        min_cd_nm: float,
        rec_src: str,
        src_ov: str,
        dz_nm: float,
        do_dilt: bool,
        n_it: int,
        do_barc: bool,
        sub_name: str,
    ) -> PrintabilityAuditResult:
        p = MachineProfile.model_validate_json(prof_json)
        arr = np.frombuffer(mask_bytes, dtype=np.float64).reshape(mask_shape).copy()
        d = DesignSpec(
            name=design_name,
            source_kind="builtin",
            target_mask=arr,
            window_width_um=win_um,
            pixel_size_nm=(win_um * 1000.0) / float(mask_shape[0]),
            recommended_min_cd_nm=min_cd_nm,
            recommended_source_mode=rec_src,
        )
        return run_printability_audit(
            profile=p,
            design=d,
            source_mode_override=src_ov,
            defocus_nm=dz_nm,
            run_dilt=do_dilt,
            dilt_iters=n_it,
            barc_enabled=do_barc,
            substrate_name=sub_name,
        )

    audit = _cached_audit(
        profile.model_dump_json(),
        design.name,
        np.ascontiguousarray(design.target_mask, dtype=np.float64).tobytes(),
        design.target_mask.shape,
        float(design.window_width_um),
        float(design.recommended_min_cd_nm),
        design.recommended_source_mode,
        src_opt,
        float(defocus_nm),
        bool(run_dilt_toggle),
        int(dilt_iters),
        bool(barc_on),
        substrate,
    )

    # -----------------------------------------------------------------------
    # 3. Verdict Banner & KPI Gate Cards
    # -----------------------------------------------------------------------
    v_colors = {"PASS": ("#16a34a", "rgba(22,163,74,0.14)"), "MARGINAL": ("#d97706", "rgba(217,119,6,0.14)"), "FAIL": ("#dc2626", "rgba(220,38,38,0.14)")}
    vc, vbg = v_colors[audit.verdict_status]
    st.markdown(
        f"""
        <div style="border:2px solid {vc};background:{vbg};border-radius:10px;padding:12px 16px;margin:8px 0 14px 0;
                    display:flex;justify-content:space-between;align-items:center;">
          <div>
            <div style="font-size:0.78rem;color:#cbd5e1;font-weight:600;">PRINTABILITY AUDIT VERDICT</div>
            <div style="font-size:1.35rem;font-weight:800;color:#f8fafc;">{audit.verdict}</div>
          </div>
          <div style="text-align:right;font-size:0.85rem;color:#cbd5e1;">
            Pupil: <b>{audit.source_mode_used}</b> &middot; Cutoff Pitch: <b>{audit.rayleigh_cutoff_pitch_nm:.0f} nm</b><br/>
            Design Est. Min CD: <b>{design.recommended_min_cd_nm:.0f} nm</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_epe = audit.post_dilt_epe_nm if (audit.dilt_ran and audit.post_dilt_epe_nm is not None) else audit.raw_epe_nm
    active_topo = (
        f"{audit.dilt_topology_status} ({audit.dilt_fg_count} fg / {audit.dilt_hole_count} h)"
        if audit.dilt_ran
        else f"{audit.raw_topology_status} ({audit.raw_fg_count} fg / {audit.raw_hole_count} h)"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(gate_badge_html("Mean Edge Placement Error", f"{active_epe:.2f} nm", f"< {audit.epe_gate_nm:.1f} nm", audit.gate_statuses["epe"]), unsafe_allow_html=True)
    k2.markdown(gate_badge_html("Topology / Short-Open", active_topo, f"{audit.target_fg_count} fg / {audit.target_hole_count} h", audit.gate_statuses["topology"]), unsafe_allow_html=True)
    k3.markdown(gate_badge_html("Aerial Image Contrast", f"{audit.aerial_contrast:.3f}", "> 0.25", audit.gate_statuses["contrast"]), unsafe_allow_html=True)
    k4.markdown(gate_badge_html("BARC Back-Reflectivity", f"{audit.barc_reflectivity_pct:.2f}%", "< 1.0%", audit.gate_statuses["barc_reflectivity"]), unsafe_allow_html=True)
    k5.markdown(gate_badge_html("Standing-Wave Swing", f"{audit.swing_ratio_pct:.2f}%", f"d={audit.barc_thickness_used_nm:.0f} nm", "PASS" if audit.swing_ratio_pct < 5.0 else "MARGINAL"), unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # 4. Target Mask | Raw Printed SEM | AI DILT Repaired Mask & SEM
    # -----------------------------------------------------------------------
    if audit.dilt_ran and audit.dilt_sem is not None and audit.dilt_mask is not None:
        fig_maps = make_subplots(
            rows=1,
            cols=4,
            subplot_titles=(
                "1. Target Design Mask",
                f"2. Raw Printed SEM ({audit.raw_epe_nm:.1f} nm)",
                "3. AI DILT Mask Pattern",
                f"4. Post-DILT SEM ({audit.post_dilt_epe_nm:.2f} nm)",
            ),
        )
        fig_maps.add_trace(go.Heatmap(z=audit.target_mask, colorscale="Greys_r", showscale=False), row=1, col=1)
        fig_maps.add_trace(go.Heatmap(z=audit.raw_sem, colorscale=SEM_COLORSCALE, showscale=False), row=1, col=2)
        fig_maps.add_trace(go.Heatmap(z=audit.dilt_mask, colorscale="Viridis", showscale=False), row=1, col=3)
        fig_maps.add_trace(go.Heatmap(z=audit.dilt_sem, colorscale=SEM_COLORSCALE, showscale=False), row=1, col=4)
        for col_i in range(1, 5):
            fig_maps.update_xaxes(showticklabels=False, row=1, col=col_i)
            fig_maps.update_yaxes(showticklabels=False, scaleanchor=f"x{col_i if col_i > 1 else ''}", scaleratio=1, row=1, col=col_i)
    else:
        fig_maps = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("1. Target Design Mask", f"2. Raw Printed Simulated SEM ({audit.raw_epe_nm:.1f} nm EPE)"),
        )
        fig_maps.add_trace(go.Heatmap(z=audit.target_mask, colorscale="Greys_r", showscale=False), row=1, col=1)
        fig_maps.add_trace(go.Heatmap(z=audit.raw_sem, colorscale=SEM_COLORSCALE, showscale=False), row=1, col=2)
        for col_i in (1, 2):
            fig_maps.update_xaxes(showticklabels=False, row=1, col=col_i)
            fig_maps.update_yaxes(showticklabels=False, scaleanchor=f"x{col_i if col_i > 1 else ''}", scaleratio=1, row=1, col=col_i)

    fig_maps.update_layout(template="plotly_dark", height=360, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_maps, width="stretch")

    # BARC Sweep + Convergence row
    c_b1, c_b2 = st.columns(2)
    with c_b1:
        if audit.barc_result is not None:
            fig_barc = go.Figure()
            fig_barc.add_trace(go.Scatter(x=audit.barc_result.barc_sweep_nm, y=audit.barc_result.reflectivity_sweep_pct, mode="lines", name="Substrate Reflectivity (%)"))
            fig_barc.add_vline(x=audit.barc_thickness_used_nm, line_dash="dash", line_color="#22c55e", annotation_text=f"Selected d={audit.barc_thickness_used_nm:.0f} nm")
            fig_barc.add_hline(y=1.0, line_dash="dot", line_color="#ef4444", annotation_text="1.0% Gate")
            fig_barc.update_layout(
                title=f"BARC TMM Reflectivity Curve ({profile.wavelength_nm:.0f} nm on {substrate})",
                xaxis_title="BARC Thickness (nm)",
                yaxis_title="Back-Reflectivity (%)",
                template="plotly_dark",
                height=290,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_barc, width="stretch")

    with c_b2:
        if audit.dilt_ran and audit.loss_history:
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(y=audit.loss_history, mode="lines", name="DILT Loss", line=dict(color="#38bdf8", width=2.5)))
            fig_loss.update_layout(
                title="AI DILT Gradient Optimization Convergence",
                xaxis_title="PyTorch Adam Iteration",
                yaxis_title="Composite EPE + PVB + Gap Loss",
                template="plotly_dark",
                height=290,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_loss, width="stretch")
        else:
            st.info("Enable **Run AI DILT Mask Repair (PyTorch)** in the sidebar to see inverse lithography OPC optimization.")

    # -----------------------------------------------------------------------
    # 5. Cross-Machine Comparison Table (One Click)
    # -----------------------------------------------------------------------
    with st.expander("Compare This Exact Design Across All 4 Machine Tiers"):
        cache_p = get_project_root() / "artifacts" / "public_cache" / "builtin_printability_matrix.json"
        cached_rows = None
        if mode == "Built-in Open-Silicon Library" and not st.session_state.get("bi_invert", False) and cache_p.exists():
            try:
                cached = json.loads(cache_p.read_text(encoding="utf-8"))
                cached_rows = cached.get(design.name)
            except Exception:
                cached_rows = None

        recompute_clicked = st.button("Recompute Live Across All 4 Machines", key="btn_cmp_all")
        if recompute_clicked:
            rows = compare_design_across_all_presets(design, run_dilt_on_feasible=True)
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        elif cached_rows is not None:
            st.caption("Showing precomputed startup cache (click button above to recompute live).")
            st.dataframe(pd.DataFrame(cached_rows), width="stretch", hide_index=True)
        else:
            st.caption("Click **Recompute Live Across All 4 Machines** above to benchmark this design across all 4 tiers.")

    # -----------------------------------------------------------------------
    # 6. Export Audit Reports & Repaired Mask
    # -----------------------------------------------------------------------
    st.subheader("Export Audit Report & Repaired Mask")
    summary_dict = audit.to_summary_dict()
    stop_dict = st.session_state.get("last_stop_summary")
    md_report = generate_audit_markdown(profile, design, summary_dict, stop_dict)
    html_report = generate_audit_html(profile, design, summary_dict, stop_dict)

    repaired_arr = audit.dilt_mask if (audit.dilt_ran and audit.dilt_mask is not None) else audit.effective_input_mask
    repaired_gds = mask_to_gds_bytes(repaired_arr, design.pixel_size_nm, cell_name="REPAIRED_MASK")
    sem_to_export = audit.dilt_sem if (audit.dilt_ran and audit.dilt_sem is not None) else audit.raw_sem
    sem_png = mask_to_png_bytes(sem_to_export)

    e1, e2, e3, e4 = st.columns(4)
    e1.download_button("Audit Report (.md)", data=md_report, file_name=f"{design.name}_audit.md", mime="text/markdown", width="stretch")
    e2.download_button("Audit Report (.html)", data=html_report, file_name=f"{design.name}_audit.html", mime="text/html", width="stretch")
    e3.download_button("Repaired Mask (.gds)", data=repaired_gds, file_name=f"{design.name}_repaired.gds", mime="application/octet-stream", width="stretch")
    e4.download_button("Simulated SEM (.png)", data=sem_png, file_name=f"{design.name}_sem.png", mime="image/png", width="stretch")
