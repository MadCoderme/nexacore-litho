"""NexaCore Litho Studio — Unified Public Multi-Machine Studio & B2 Engineering Lab Entry Point."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from b2_sim.common.design_loader import load_builtin_design
from b2_sim.common.machine_profiles import (
    get_active_machine_profile,
    render_active_machine_sidebar_badge,
)

st.set_page_config(
    page_title="NexaCore Litho Studio",
    page_icon=":material/memory:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Prevent legacy Phase 1/2 pages from calling st.set_page_config a second time inside st.navigation
st.session_state["_nexacore_nav_active"] = True

# Initialize shared active machine & design defaults
get_active_machine_profile()
if "active_design" not in st.session_state:
    st.session_state["active_design"] = load_builtin_design("SKY130 / 130 nm 6T SRAM Bitcell", grid_size=128)

with st.sidebar:
    st.markdown("### :material/memory: NexaCore Litho Studio")
    render_active_machine_sidebar_badge(allow_preset_switch=True)

public_pages = [
    st.Page(
        "studio/01_Machine_Comparator.py",
        title="Machine & Budget Studio",
        icon=":material/tune:",
        url_path="machine-studio",
        default=True,
    ),
    st.Page(
        "studio/02_Design_Upload_Audit.py",
        title="Design Upload & AI Audit",
        icon=":material/upload_file:",
        url_path="design-audit",
    ),
    st.Page(
        "studio/03_3D_CAD_Cutaway.py",
        title="3D CAD & Ray Cutaway",
        icon=":material/view_in_ar:",
        url_path="cad-cutaway",
    ),
    st.Page(
        "studio/04_Live_STOP_CrashTest.py",
        title="Live STOP Crash-Test",
        icon=":material/bolt:",
        url_path="stop-crashtest",
    ),
]

lab_pages = [
    st.Page("Home.py", title="B2 Mission Control", icon=":material/dashboard:", url_path="mission-control"),
    st.Page("pages/1_Freeform_Optics.py", title="Exp 1: Catadioptric Optics", icon=":material/lens:", url_path="exp01-optics"),
    st.Page("pages/2_DMD_Illumination_Speckle.py", title="Exp 2: DMD & Speckle", icon=":material/flare:", url_path="exp02-dmd"),
    st.Page("pages/3_Vector_Aerial_Bossung.py", title="Exp 3: Vector Aerial & SMO", icon=":material/grid_on:", url_path="exp03-aerial"),
    st.Page("pages/4_Oblique_Scanner_GDS.py", title="Exp 4: OS3L Scanner & GDS", icon=":material/scanner:", url_path="exp04-scanner"),
    st.Page("pages/5_Surface_Roughness_Flare.py", title="Exp 5: Roughness & Flare", icon=":material/waves:", url_path="exp05-flare"),
    st.Page("pages/6_Monte_Carlo_Alignment.py", title="Exp 6: Alignment SVD", icon=":material/center_focus_strong:", url_path="exp06-alignment"),
    st.Page("pages/7_Autofocus_Resist_DILT.py", title="Exp 7: Autofocus & DILT", icon=":material/auto_fix_high:", url_path="exp07-dilt"),
    st.Page("pages/8_BARC_and_Overlay_Budget.py", title="Exp 8: BARC & Overlay", icon=":material/layers:", url_path="exp08-barc"),
    st.Page("pages/9_3D_Machine_CAD_Assembly.py", title="Exp 9: 3D CAD Assembly", icon=":material/precision_manufacturing:", url_path="exp09-cad"),
    st.Page("pages/10_3D_Structural_Modal_FEA.py", title="Exp 10: Structural FEA", icon=":material/vibration:", url_path="exp10-structural"),
    st.Page("pages/11_3D_Thermal_Soak_FEA.py", title="Exp 11: Thermal Soak FEA", icon=":material/thermostat:", url_path="exp11-thermal"),
    st.Page("pages/12_Closed_Loop_STOP_Simulator.py", title="Exp 12: Coupled STOP", icon=":material/hub:", url_path="exp12-stop"),
]

nav = st.navigation(
    {
        "Public Studio": public_pages,
        "Engineering Lab (Exps 1-12)": lab_pages,
    }
)
nav.run()
