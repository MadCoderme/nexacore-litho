"""Unified Mission Control Dashboard for Architecture B2 Digital Twin (Phase 1 + Phase 2 STOP)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from b2_sim.common.config import get_project_root, load_system_baseline
from b2_sim.common.machine_profiles import safe_set_page_config
from b2_sim.common.plotting import gate_badge_html

safe_set_page_config(
    page_title="Architecture B2 — Mission Control",
    page_icon="🔬",
    layout="wide",
)

st.title("Architecture B2: 266 nm Maskless Lithography & 3D STOP Digital Twin")
st.caption(
    "130–180 nm Dry 266 nm UVC Stepper | NA 0.65 | 50× Demagnification | 200 × 200 µm Field | "
    "Phase 1 Optics & Lithography (Exps 1–8) + Phase 2 3D Mechanical-Thermal-Optical STOP (Exps 9–12)"
)

baseline = load_system_baseline()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Wavelength", f"{baseline.wavelength_nm:.1f} nm")
c2.metric("Image NA", f"{baseline.na_image:.2f}")
c3.metric("Demagnification", f"{baseline.demagnification:.0f}×")
c4.metric("Wafer FOV", f"{baseline.field_size_um:.0f} × {baseline.field_size_um:.0f} µm")

st.divider()
st.subheader("Phase 1: Optics, Illumination, Aerial Imaging & Process Validation (Experiments 1–8)")

# Experiment 1 Scorecard
exp1_json = get_project_root() / "artifacts" / "exp01_best_prescription.json"
if exp1_json.exists():
    with exp1_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    m = data.get("metrics", {})
    gs = m.get("gate_statuses", {})
    st.markdown(f"**Experiment 1: Freeform Optics (`{data.get('topology')}`, `{data.get('basis')}`)**")
    cols = st.columns(4)
    cols[0].markdown(
        gate_badge_html("Max RMS WFE", f"{m.get('max_rms_wfe_nm', 0):.2f} nm", "< 13.3 nm", gs.get("rms_wfe", "FAIL")),
        unsafe_allow_html=True,
    )
    cols[1].markdown(
        gate_badge_html("Telecentricity", f"{m.get('max_telecentricity_deg', 0):.3f}°", "< 0.30°", gs.get("telecentricity", "FAIL")),
        unsafe_allow_html=True,
    )
    cols[2].markdown(
        gate_badge_html("Max Distortion", f"{m.get('max_distortion_nm', 0):.2f} nm", "< 15.0 nm", gs.get("distortion", "FAIL")),
        unsafe_allow_html=True,
    )
    cols[3].markdown(
        gate_badge_html("Min Clearance", f"{m.get('min_clearance_mm', 0):.2f} mm", "> 5.0 mm", gs.get("clearance", "FAIL")),
        unsafe_allow_html=True,
    )
else:
    st.info("No saved Experiment 1 artifact yet. Open **1 Freeform Optics** in the sidebar to run and save.")

# Experiment 2 Scorecard
exp2_json = get_project_root() / "artifacts" / "exp02_illumination_budget.json"
if exp2_json.exists():
    d2 = json.loads(exp2_json.read_text(encoding="utf-8"))
    g2 = d2.get("gate_statuses", {})
    st.markdown(f"**Experiment 2: DMD Blazed Grating & Speckle (`{d2.get('source_mode')}`)**")
    cols2 = st.columns(4)
    cols2[0].markdown(gate_badge_html("Blaze Efficiency", f"{d2.get('blaze_efficiency_pct', 0):.2f}%", "> 60.0%", g2.get("blaze_efficiency", "FAIL")), unsafe_allow_html=True)
    cols2[1].markdown(gate_badge_html("Speckle Contrast", f"{d2.get('speckle_contrast_pct', 0):.2f}%", "< 1.50%", g2.get("speckle_contrast", "FAIL")), unsafe_allow_html=True)
    cols2[2].markdown(gate_badge_html("DMD Irradiance", f"{d2.get('dmd_irradiance_mw_cm2', 0):.3f} mW/cm²", "< 2.0", g2.get("dmd_irradiance", "FAIL")), unsafe_allow_html=True)
    cols2[3].markdown(gate_badge_html("Wafer Irradiance", f"{d2.get('wafer_irradiance_mw_cm2', 0):.1f} mW/cm²", ">= 50.0", g2.get("wafer_irradiance", "FAIL")), unsafe_allow_html=True)
else:
    st.info("No saved Experiment 2 artifact yet. Open **2 DMD Illumination Speckle** in the sidebar to run and save.")

# Experiment 3 Scorecard
exp3_json = get_project_root() / "artifacts" / "exp03_process_window.json"
if exp3_json.exists():
    d3 = json.loads(exp3_json.read_text(encoding="utf-8"))
    g3 = d3.get("gate_statuses", {})
    st.markdown(f"**Experiment 3: Vector Aerial & Bossung (`{d3.get('source_mode')}`, `{d3.get('polarization')}`, `{d3.get('target_cd_nm', 0):.0f} nm`)**")
    cols3 = st.columns(4)
    cols3[0].markdown(gate_badge_html("NILS", f"{d3.get('nils', 0):.2f}", "> 2.00", g3.get("nils", "FAIL")), unsafe_allow_html=True)
    cols3[1].markdown(gate_badge_html("Contrast", f"{d3.get('contrast', 0):.3f}", "> 0.450", g3.get("contrast", "FAIL")), unsafe_allow_html=True)
    cols3[2].markdown(gate_badge_html("Overlap DoF", f"{d3.get('overlap_dof_nm', 0):.0f} nm", ">= 250 nm", g3.get("dof", "FAIL")), unsafe_allow_html=True)
    cols3[3].markdown(gate_badge_html("Exposure Latitude", f"{d3.get('overlap_el_pct', 0):.1f}%", ">= 8.0%", g3.get("el", "FAIL")), unsafe_allow_html=True)
else:
    st.info("No saved Experiment 3 artifact yet. Open **3 Vector Aerial Bossung** in the sidebar to run and save.")

# Experiment 4 Scorecard
exp4_json = get_project_root() / "artifacts" / "exp04_scanner_specs.json"
if exp4_json.exists():
    d4 = json.loads(exp4_json.read_text(encoding="utf-8"))
    g4 = d4.get("gate_statuses", {})
    st.markdown(f"**Experiment 4: OS³L Oblique Scanner (`{d4.get('layout_name')}`, `K={d4.get('oblique_k')}`)**")
    cols4 = st.columns(4)
    cols4[0].markdown(gate_badge_html("Virtual Grid", f"{d4.get('virtual_grid_nm', 0):.1f} nm", "< 54.0 nm", g4.get("virtual_grid", "FAIL")), unsafe_allow_html=True)
    cols4[1].markdown(gate_badge_html("Blank Ripple", f"{d4.get('blank_field_ripple_pct', 0):.3f}%", "< 0.50%", g4.get("blank_ripple", "FAIL")), unsafe_allow_html=True)
    cols4[2].markdown(gate_badge_html("10×10 mm Write Time", f"{d4.get('oblique_write_time_min', 0):.2f} min", "< 5.0 min", g4.get("write_time", "FAIL")), unsafe_allow_html=True)
    cols4[3].markdown(gate_badge_html("OS³L Mean EPE", f"{d4.get('oblique_epe_rms_nm', 0):.1f} nm", "< 20.0 nm", g4.get("oblique_epe", "FAIL")), unsafe_allow_html=True)
else:
    st.info("No saved Experiment 4 artifact yet. Open **4 Oblique Scanner GDS** in the sidebar to run and save.")

# Experiment 5 Scorecard
exp5_json = get_project_root() / "artifacts" / "exp05_mirror_polish_rfq.json"
if exp5_json.exists():
    d5 = json.loads(exp5_json.read_text(encoding="utf-8"))
    g5 = d5.get("gate_statuses", {})
    st.markdown(f"**Experiment 5: Mirror Surface Roughness & Flare (`{d5.get('polish_process')}`)**")
    cols5 = st.columns(4)
    cols5[0].markdown(gate_badge_html("Kirk Dark-Box Flare", f"{d5.get('kirk_flare_pct', 0):.3f}%", "< 2.50%", g5.get("kirk_flare", "FAIL")), unsafe_allow_html=True)
    cols5[1].markdown(gate_badge_html("140 nm NILS Deg.", f"{d5.get('nils_degradation_pct', 0):.2f}%", "< 8.0%", g5.get("nils_degradation", "FAIL")), unsafe_allow_html=True)
    cols5[2].markdown(gate_badge_html("RFQ Max σ / Mirror", f"<= {d5.get('derived_rfq_max_sigma_per_mirror_nm', 0):.2f} nm", "MRF Zerodur", "PASS"), unsafe_allow_html=True)
    cols5[3].markdown(gate_badge_html("SPDT Ref Flare", f"{d5.get('spdt_comparison_flare_pct', 0):.2f}%", "Rejected (>2.5%)", "FAIL"), unsafe_allow_html=True)
else:
    st.info("No saved Experiment 5 artifact yet. Open **5 Surface Roughness Flare** in the sidebar to run and save.")

# Experiment 6 Scorecard
exp6_json = get_project_root() / "artifacts" / "exp06_tolerance_budget.json"
if exp6_json.exists():
    d6 = json.loads(exp6_json.read_text(encoding="utf-8"))
    g6 = d6.get("gate_statuses", {})
    st.markdown(f"**Experiment 6: Monte Carlo Tolerancing & SVD Alignment (`N={d6.get('n_mc_trials')}`)**")
    cols6 = st.columns(4)
    cols6[0].markdown(gate_badge_html("Post-Align Yield", f"{d6.get('yield_post_align_pct', 0):.1f}%", "> 90.0%", g6.get("mc_yield", "FAIL")), unsafe_allow_html=True)
    cols6[1].markdown(gate_badge_html("P95 Trans. Stroke", f"{d6.get('p95_trans_stroke_um', 0):.1f} µm", "< 200 µm", g6.get("trans_stroke", "FAIL")), unsafe_allow_html=True)
    cols6[2].markdown(gate_badge_html("P95 Tilt Stroke", f"{d6.get('p95_tilt_stroke_deg', 0):.4f}°", "< 0.10°", g6.get("tilt_stroke", "FAIL")), unsafe_allow_html=True)
    cols6[3].markdown(gate_badge_html("SVD Condition κ(J)", f"{d6.get('svd_condition_number', 0):.1f}", "< 100", g6.get("svd_cond", "PASS")), unsafe_allow_html=True)
else:
    st.info("No saved Experiment 6 artifact yet. Open **6 Monte Carlo Alignment** in the sidebar to run and save.")

# Experiment 7 Scorecard
exp7a_json = get_project_root() / "artifacts" / "exp07_mechatronics_budget.json"
exp7b_json = get_project_root() / "artifacts" / "exp07_dilt_results.json"
if exp7a_json.exists() and exp7b_json.exists():
    d7a = json.loads(exp7a_json.read_text(encoding="utf-8"))
    d7b = json.loads(exp7b_json.read_text(encoding="utf-8"))
    st.markdown("**Experiment 7: 3-Axis Autofocus Dynamics (7A) & KrF Resist / PyTorch DILT (7B)**")
    cols7 = st.columns(4)
    cols7[0].markdown(gate_badge_html("3-Axis Focus RMS", f"{d7a.get('rms_3axis_z_rx_ry_nm', 0):.1f} nm", "< 40.0 nm", d7a.get("gate_statuses", {}).get("focus_rms", "FAIL")), unsafe_allow_html=True)
    cols7[1].markdown(gate_badge_html("Post-DILT EPE", f"{d7b.get('post_dilt_epe_nm', 0):.2f} nm", "< 10.0 nm", d7b.get("gate_statuses", {}).get("dilt_epe", "FAIL")), unsafe_allow_html=True)
    cols7[2].markdown(gate_badge_html("Defocus PVB", f"{d7b.get('pvb_nm', 0):.2f} nm", "< 20.0 nm", d7b.get("gate_statuses", {}).get("dilt_pvb", "FAIL")), unsafe_allow_html=True)
    cols7[3].markdown(gate_badge_html("15-min AMC CD Drift", f"{d7b.get('amc_cd_drift_15min_nm', 0):.2f} nm", "< 5.0 nm", d7b.get("gate_statuses", {}).get("amc_cd_drift", "FAIL")), unsafe_allow_html=True)
else:
    st.info("No saved Experiment 7 artifacts yet. Open **7 Autofocus Resist DILT** in the sidebar to run and save.")

# Experiment 8 Scorecard
exp8a_json = get_project_root() / "artifacts" / "exp08_barc_stack.json"
exp8b_json = get_project_root() / "artifacts" / "exp08_overlay_budget.json"
if exp8a_json.exists() and exp8b_json.exists():
    d8a = json.loads(exp8a_json.read_text(encoding="utf-8"))
    d8b = json.loads(exp8b_json.read_text(encoding="utf-8"))
    st.markdown("**Experiment 8: 266 nm BARC Standing Waves (8A) & Multi-Layer Overlay Budget (8B)**")
    cols8 = st.columns(4)
    cols8[0].markdown(gate_badge_html("BARC R_sub", f"{d8a.get('r_sub_current_pct', 0):.2f}%", "< 1.00%", d8a.get("gate_statuses", {}).get("r_sub", "FAIL")), unsafe_allow_html=True)
    cols8[1].markdown(gate_badge_html("Standing-Wave Swing", f"{d8a.get('swing_ratio_with_barc_pct', 0):.2f}%", "< 5.00%", d8a.get("gate_statuses", {}).get("swing_ratio", "FAIL")), unsafe_allow_html=True)
    worst_ov = max(float(d8b.get("mc_3s_x_nm", 0)), float(d8b.get("mc_3s_y_nm", 0)))
    cols8[2].markdown(gate_badge_html("Total 3σ Overlay", f"{worst_ov:.2f} nm", "< 30.0 nm (130 nm)", d8b.get("gate_statuses", {}).get("overlay_130nm", "FAIL")), unsafe_allow_html=True)
    cols8[3].markdown(gate_badge_html("Node Compatibility", str(d8b.get("node_compatibility", "")), "Multi-Layer L1→L2", d8b.get("gate_statuses", {}).get("overlay_130nm", "FAIL")), unsafe_allow_html=True)
else:
    st.info("No saved Experiment 8 artifacts yet. Open **8 BARC and Overlay Budget** in the sidebar to run and save.")

st.divider()
st.subheader("Phase 2: Complete 3D Mechanical-Thermal-Optical STOP Machine Simulator (Experiments 9–12)")

# Experiment 9 Scorecard
exp9_json = get_project_root() / "artifacts" / "exp09_cad_manifest.json"
if exp9_json.exists():
    d9 = json.loads(exp9_json.read_text(encoding="utf-8"))
    m9 = d9.get("metrics", {})
    g9 = d9.get("gate_statuses", {})
    st.markdown(f"**Experiment 9: Parametric 3D Machine CAD Assembly & Ray-Clash Check (`{m9.get('total_mass_kg', 0):.1f} kg`)**")
    cols9 = st.columns(4)
    cols9[0].markdown(gate_badge_html("3D Ray-to-Metal Clashes", f"{m9.get('total_clashes', -1)}", "= 0", g9.get("ray_clashes", "FAIL")), unsafe_allow_html=True)
    cols9[1].markdown(gate_badge_html("Min Ray-to-Housing Margin", f"{m9.get('min_ray_margin_mm', 0):.2f} mm", ">= 2.0 mm", g9.get("min_ray_margin", "FAIL")), unsafe_allow_html=True)
    cols9[2].markdown(gate_badge_html("Stage Abbe Offset", f"{m9.get('abbe_offset_mm', 0):.1f} mm", "<= 10.0 mm", g9.get("abbe_offset", "FAIL")), unsafe_allow_html=True)
    cols9[3].markdown(gate_badge_html("Option-C Pod Clearance", f"{m9.get('option_c_clearance_mm', 0):.2f} mm", ">= 5.0 mm", g9.get("option_c_clearance", "FAIL")), unsafe_allow_html=True)
else:
    st.info("No saved Experiment 9 CAD manifest yet. Open **9 3D Machine CAD Assembly** in the sidebar to run and save.")

# Experiment 10 Scorecard
exp10_json = get_project_root() / "artifacts" / "exp10_structural_6dof.json"
if exp10_json.exists():
    d10 = json.loads(exp10_json.read_text(encoding="utf-8"))
    g10 = d10.get("gate_statuses", {})
    st.markdown(f"**Experiment 10: 3D Structural Gravity, Modal & Random Vibration FEA (`{d10.get('config', {}).get('gantry_material', 'Invar-36')}`)**")
    cols10 = st.columns(4)
    cols10[0].markdown(gate_badge_html("1st Elastic Resonance f₁", f"{d10.get('f1_elastic_hz', 0):.1f} Hz", "> 120.0 Hz", g10.get("f1_elastic", "FAIL")), unsafe_allow_html=True)
    cols10[1].markdown(gate_badge_html("RMS Optical Vibration", f"{d10.get('rms_vibration_nm', 0):.3f} nm", "< 10.0 nm", g10.get("rms_vibration", "FAIL")), unsafe_allow_html=True)
    cols10[2].markdown(gate_badge_html("1g Gravity Optical Tilt", f"{d10.get('max_gravity_tilt_urad', 0):.2f} µrad", "< 200 µrad", g10.get("gravity_tilt", "FAIL")), unsafe_allow_html=True)
    cols10[3].markdown(gate_badge_html("FEM Structural Mass", f"{d10.get('total_mass_kg', 0):.1f} kg", f"{d10.get('dof_count', 0)} DOFs", "PASS" if d10.get("all_gates_pass") else "FAIL"), unsafe_allow_html=True)
else:
    st.info("No saved Experiment 10 structural FEA artifact yet. Open **10 3D Structural Modal FEA** in the sidebar to run and save.")

# Experiment 11 Scorecard
exp11_json = get_project_root() / "artifacts" / "exp11_thermal_6dof.json"
if exp11_json.exists():
    d11 = json.loads(exp11_json.read_text(encoding="utf-8"))
    g11 = d11.get("gate_statuses", {})
    st.markdown(f"**Experiment 11: 3D 4-Hour Transient Thermal Soak FEA (`{d11.get('bridge_material', 'Invar-36')}`, `{d11.get('soak_time_hr', 4.0):.1f} hr`)**")
    cols11 = st.columns(4)
    cols11[0].markdown(gate_badge_html("Lens Barrel ΔT", f"{d11.get('lens_barrel_dt_k', 0):.3f} K", "< 0.30 K", g11.get("lens_barrel_dt", "FAIL")), unsafe_allow_html=True)
    cols11[1].markdown(gate_badge_html("Option-C Thermal Drift", f"{d11.get('option_c_drift_nm', 0):.2f} nm", "< 10.0 nm", g11.get("option_c_drift", "FAIL")), unsafe_allow_html=True)
    cols11[2].markdown(gate_badge_html("Uncomp. Focus Drift", f"{d11.get('uncompensated_focus_drift_nm', 0):+.1f} nm", "|ΔZ| < 200 nm", g11.get("uncompensated_focus_drift", "FAIL")), unsafe_allow_html=True)
    cols11[3].markdown(gate_badge_html("Corning 7980 Δn", f"{d11.get('corning_7980_dn', 0):+.2e}", "dn/dT = +9.9e-6/K", "PASS" if d11.get("all_gates_pass") else "FAIL"), unsafe_allow_html=True)
else:
    st.info("No saved Experiment 11 thermal FEA artifact yet. Open **11 3D Thermal Soak FEA** in the sidebar to run and save.")

# Experiment 12 Scorecard
exp12_json = get_project_root() / "artifacts" / "exp12_stop_summary.json"
if exp12_json.exists():
    d12 = json.loads(exp12_json.read_text(encoding="utf-8"))
    p12 = d12.get("post_stop", {})
    g12 = d12.get("gate_statuses", {})
    st.markdown(f"**Experiment 12: Closed-Loop STOP Simulator (`{d12.get('preset_name', 'B2 Recommended')}`)**")
    cols12 = st.columns(4)
    cols12[0].markdown(gate_badge_html("Post-STOP Max WFE", f"{p12.get('max_rms_wfe_nm', 0):.2f} nm", "< 14.8 nm (λ/18)", g12.get("post_wfe", "FAIL")), unsafe_allow_html=True)
    cols12[1].markdown(gate_badge_html("Post-STOP Min Strehl", f"{p12.get('min_strehl', 0):.4f}", "> 0.88", g12.get("post_strehl", "FAIL")), unsafe_allow_html=True)
    cols12[2].markdown(gate_badge_html("Post-STOP 3σ Overlay", f"{p12.get('overlay_3s_nm', 0):.2f} nm", "< 30.0 nm (130 nm)", g12.get("post_overlay", "FAIL")), unsafe_allow_html=True)
    cols12[3].markdown(
        gate_badge_html(
            "130 nm SRAM EPE & Topo",
            f"{p12.get('sram_epe_nm', 0):.2f} nm | {p12.get('sram_topology_label', '')} ({p12.get('sram_fg_count', 0)}/{p12.get('sram_hole_count', 0)})",
            "< 10.0 nm & INTACT",
            g12.get("post_sram", "FAIL"),
        ),
        unsafe_allow_html=True,
    )
else:
    st.info("No saved Experiment 12 STOP summary yet. Open **12 Closed Loop STOP Simulator** in the sidebar to run and save.")
