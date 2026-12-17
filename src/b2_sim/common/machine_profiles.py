"""Multi-machine lithographic profile schema, preset loaders, live BOM estimator, and Streamlit state helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from b2_sim.common.config import get_project_root

PRESET_ORDER: tuple[str, ...] = (
    "edu_405_desktop",
    "pro_365_iline",
    "flagship_b2_266",
    "industrial_krf_248",
)


class BomLineItem(BaseModel):
    subsystem: str
    description: str
    unit_cost_usd: float
    qty: int = 1
    total_usd: float


class MachineProfile(BaseModel):
    """Unified physical, optical, structural, thermal, and BOM specification for any litho platform."""

    preset_id: str = "flagship_b2_266"
    display_name: str = "Flagship B2-266 Catadioptric"
    tier: str = "Accessible Sub-150 nm Maskless"
    description: str = ""

    # Source & Optics
    wavelength_nm: float = Field(default=266.0, ge=157.0, le=500.0)
    source_type: str = "266 nm 50 kHz DPSS Laser (Fiber-Coupled)"
    bandwidth_nm: float = Field(default=0.01, ge=0.0001, le=30.0)
    source_power_mw: float = Field(default=200.0, gt=0.0)
    na_image: float = Field(default=0.65, ge=0.10, le=0.95)
    demagnification: float = Field(default=50.0, ge=1.0, le=100.0)
    optics_architecture: str = "catadioptric_fused_silica_mirror"
    baseline_rms_wfe_nm: float = Field(default=13.01, ge=0.5, le=200.0)
    working_distance_mm: float = Field(default=12.46, ge=1.0, le=100.0)
    wafer_fov_um: float = Field(default=200.0, ge=20.0, le=50000.0)
    optical_throughput_pct: float = Field(default=75.9, ge=10.0, le=99.0)
    flare_pct: float = Field(default=1.8, ge=0.1, le=15.0)

    # Modulator, Illumination & Scanning
    modulator_type: str = "TI DLP9500UV Quartz (10.8 um, 23.1 kHz)"
    dmd_pixel_um: float = Field(default=10.8, ge=0.0, le=30.0)
    dmd_max_rate_khz: float = Field(default=23.1, ge=0.0, le=100.0)
    enable_os3l: bool = True
    oblique_k: int = Field(default=8, ge=1, le=32)
    enable_dual_dmd_smo: bool = True
    default_source_mode: Literal["Conventional", "Annular", "Quasar", "Cross-Quad", "X-Dipole", "Y-Dipole"] = "Quasar"
    sigma_in: float = Field(default=0.55, ge=0.0, le=0.95)
    sigma_out: float = Field(default=0.88, ge=0.1, le=0.99)
    scan_speed_mm_s: float = Field(default=4.5, ge=0.1, le=1000.0)
    wafer_size_mm: float = Field(default=50.0, ge=25.0, le=300.0)

    # Mechanical, Thermal & Metrology
    bridge_material: str = "Invar-36"
    gantry_material: str = "Steel-304"
    base_material: str = "Granite"
    has_isolators: bool = True
    isolator_freq_hz: float = Field(default=2.0, ge=0.5, le=30.0)
    has_coldplates: bool = True
    has_remote_laser: bool = True
    autofocus_mode: Literal["Fixed Z-Focus (Manual)", "1-Axis Z-Only", "3-Axis (Z, Rx, Ry)"] = "3-Axis (Z, Rx, Ry)"
    has_ulpa_amc: bool = True
    amc_nh3_ppb: float = Field(default=1.0, ge=0.0, le=50.0)
    delta_t_k: float = Field(default=0.10, ge=0.005, le=5.0)
    abbe_offset_mm: float = Field(default=6.5, ge=0.0, le=100.0)
    stage_tracking_1s_nm: float = Field(default=4.0, ge=0.2, le=1000.0)
    align_centroid_1s_nm: float = Field(default=4.0, ge=0.2, le=1000.0)
    fiducial_cal_1s_nm: float = Field(default=3.5, ge=0.2, le=1000.0)
    option_c_baseline_mm: float = Field(default=35.0, ge=0.0, le=100.0)

    # Metadata
    cad_footprint_mm: list[float] = Field(default_factory=lambda: [800.0, 650.0, 1045.0])
    target_cd_nm_label: str = "130-180 nm"
    target_apps: str = "130-180 nm CMOS, GaN MMIC, SOI Photonics, 5G SAW"

    @property
    def is_maskless(self) -> bool:
        return self.dmd_pixel_um > 0.0

    @property
    def native_pixel_nm(self) -> float:
        if not self.is_maskless:
            return 0.0
        return float(self.dmd_pixel_um * 1000.0 / self.demagnification)

    @property
    def virtual_grid_nm(self) -> float:
        if not self.is_maskless:
            return 0.0
        if self.enable_os3l and self.oblique_k >= 2:
            return self.native_pixel_nm / float(self.oblique_k)
        return self.native_pixel_nm

    def effective_k1(self) -> float:
        """Estimate practical k1 factor driven by SMO & OS3L capability."""
        if self.enable_dual_dmd_smo and (self.enable_os3l or not self.is_maskless):
            return 0.34
        if self.enable_os3l:
            return 0.44
        return 0.55

    def min_dense_cd_nm(self) -> float:
        """Estimate minimum printable dense half-pitch CD (nm) combining Rayleigh & address grid limits."""
        rayleigh = self.effective_k1() * float(self.wavelength_nm) / float(self.na_image)
        if self.is_maskless:
            grid_limit = 2.0 * self.virtual_grid_nm
            # Penalize coarse un-stitched pixels if OS3L is disabled
            if not self.enable_os3l:
                grid_limit = max(grid_limit, self.native_pixel_nm)
            return float(max(rayleigh, grid_limit))
        return float(rayleigh)

    def min_iso_cd_nm(self) -> float:
        """Estimate minimum printable isolated gate/waveguide CD (nm)."""
        return float(0.78 * self.min_dense_cd_nm())

    def theoretical_dof_nm(self) -> float:
        """Return total +/- focus budget magnitude (total DoF = lambda / NA^2 * k_dof ~ 1.0 * lambda / NA^2)."""
        return float(self.wavelength_nm / (self.na_image**2))

    def required_dmd_rate_khz(self) -> float:
        if not self.is_maskless or self.native_pixel_nm <= 0.0:
            return 0.0
        # f_req (kHz) = v_scan (mm/s = 1e6 nm/s) / (native_pixel_nm) / 1000
        return float((self.scan_speed_mm_s * 1e6 / self.native_pixel_nm) / 1000.0)

    def estimated_write_time_min_per_cm2(self) -> float:
        """Estimate die write time (min/cm^2) for a 10x10 mm (1 cm^2) exposure area."""
        if not self.is_maskless:
            # High-NA 26x33 mm reticle scanner scans 10x10 mm in < 0.05 min including overhead
            swath_mm = max(5.0, self.wafer_fov_um * 1e-3)
            passes = max(1, int(round(10.0 / swath_mm)))
            expose_s = passes * (10.0 / max(1.0, self.scan_speed_mm_s)) + 1.5
            return float(expose_s / 60.0)
        fov_mm = max(0.05, self.wafer_fov_um * 1e-3)
        n_swaths = max(1.0, 10.0 / fov_mm)
        passes = float(self.oblique_k if self.enable_os3l else 1) * 0.25 if self.enable_os3l else 1.0
        turnaround_s = 0.25 if self.stage_tracking_1s_nm <= 15.0 else 0.45
        eff_speed = max(0.2, self.scan_speed_mm_s)
        total_s = n_swaths * (10.0 / eff_speed + turnaround_s) * max(1.0, passes / 2.0)
        return float(total_s / 60.0)

    def estimate_bom(self) -> tuple[float, list[BomLineItem]]:
        """Deterministic line-item costed BOM model responsive to all physical sliders."""
        items: list[BomLineItem] = []

        def _add(sub: str, desc: str, unit: float, qty: int = 1) -> None:
            tot = round(float(unit) * int(qty), 2)
            items.append(BomLineItem(subsystem=sub, description=desc, unit_cost_usd=round(float(unit), 2), qty=qty, total_usd=tot))

        is_fab = self.wafer_size_mm >= 250.0 or (not self.is_maskless and self.na_image >= 0.78)

        # 1. Light Source & Homogenizer
        if is_fab and self.wavelength_nm <= 255.0:
            _add("1. Illumination Source", f"{self.source_type} + Beam Delivery", 1_450_000.0)
        elif self.wavelength_nm <= 290.0:
            src_cost = 21_000.0 + (3_000.0 if self.has_remote_laser else 1_200.0)
            src_cost += 0.0 if self.bandwidth_nm <= 0.1 else -4_000.0
            _add("1. Illumination Source", self.source_type, src_cost)
        elif self.wavelength_nm <= 385.0:
            src_cost = 6_500.0 + (3_000.0 if self.bandwidth_nm <= 3.0 else 0.0)
            _add("1. Illumination Source", self.source_type, src_cost)
        else:
            _add("1. Illumination Source", self.source_type, 180.0)

        # 2. Projection Optics
        if is_fab:
            _add("2. Projection Optics", f"High-NA {self.na_image:.2f} Multi-Element Lens Column", 1_950_000.0)
        elif self.optics_architecture == "catadioptric_fused_silica_mirror" or (self.wavelength_nm <= 295.0 and self.na_image >= 0.52):
            na_scale = (self.na_image / 0.65) ** 2
            lenses = 14_500.0 * na_scale
            mirrors = 17_500.0 * na_scale
            _add("2. Projection Optics", "Corning 7980 L1-L4 V-Coat UV Lens Barrel", lenses)
            _add("2. Projection Optics", "MRF Zerodur Off-Axis Mirrors M1-M2 + Kinematic Mounts", mirrors)
        elif self.na_image >= 0.40 or self.wavelength_nm <= 380.0:
            lens_cost = 16_000.0 * ((self.na_image / 0.45) ** 1.6)
            _add("2. Projection Optics", f"Telecentric NA {self.na_image:.2f} Refractive Lens Group", lens_cost)
        else:
            obj_cost = 420.0 * ((self.na_image / 0.25) ** 1.5)
            _add("2. Projection Optics", f"Achromatic Objective (NA {self.na_image:.2f})", obj_cost)

        # 3. Modulator & Dual-DMD SMO
        if not self.is_maskless:
            _add("3. Pattern Modulator", self.modulator_type, 580_000.0)
        elif self.dmd_pixel_um >= 10.0 and self.wavelength_nm <= 300.0:
            _add("3. Pattern Modulator", f"{self.modulator_type}", 12_000.0)
        elif self.dmd_pixel_um >= 12.0:
            _add("3. Pattern Modulator", f"{self.modulator_type}", 8_500.0)
        else:
            _add("3. Pattern Modulator", f"{self.modulator_type}", 650.0)

        if self.enable_dual_dmd_smo:
            smo_cost = 120_000.0 if is_fab else 4_500.0
            _add("3. Pattern Modulator", "Dual-DMD Programmable Pupil Shaper (SMO)", smo_cost)
        if self.wavelength_nm <= 320.0 and self.bandwidth_nm <= 0.1 and not is_fab:
            _add("3. Pattern Modulator", "Rotating Fused-Silica Speckle Diffuser", 2_000.0)

        # 4. Structural Frame, Stage & Vibration Isolation
        if is_fab:
            _add("4. Stage & Frame", "300 mm Dual-Stage Mag-Lev + Zerodur Metrology Frame", 980_000.0)
        else:
            if self.stage_tracking_1s_nm <= 12.0:
                _add("4. Stage & Frame", "Closed-Loop Linear XY + 3-Axis Piezo Chuck + Low-Abbe Scale", 15_000.0)
            elif self.stage_tracking_1s_nm <= 80.0:
                _add("4. Stage & Frame", "Crossed-Roller Precision XY Stage + Z-Piezo", 12_000.0)
            else:
                _add("4. Stage & Frame", "Stepper Leadscrew XY Stage + Aluminum Platen", 420.0)

            base_cost = {"Granite": 2_800.0, "Invar-36": 6_500.0, "Steel-304": 1_900.0, "Al-6061": 180.0}.get(
                self.base_material, 1_500.0
            )
            bridge_cost = {"Zerodur": 12_000.0, "Invar-36": 5_200.0, "Steel-304": 1_800.0, "Al-6061": 220.0}.get(
                self.bridge_material, 1_800.0
            )
            gantry_cost = {"Invar-36": 5_500.0, "Steel-304": 1_500.0, "Al-6061": 0.0}.get(self.gantry_material, 1_200.0)
            _add("4. Stage & Frame", f"Baseplate ({self.base_material})", base_cost)
            _add("4. Stage & Frame", f"Metrology Bridge ({self.bridge_material})", bridge_cost)
            if gantry_cost > 0:
                _add("4. Stage & Frame", f"Dual-Column Gantry ({self.gantry_material})", gantry_cost)

            if self.has_isolators:
                iso_cost = 3_600.0 if self.isolator_freq_hz <= 2.5 else 1_600.0
                _add("4. Stage & Frame", f"Pneumatic Vibration Isolators ({self.isolator_freq_hz:.1f} Hz)", iso_cost, qty=1)

        # 5. Metrology, Thermal, Cleanliness & FPGA
        if is_fab:
            _add("5. Metrology & Env", "Laser Interferometer, SMIF/FOUP, AMC & Thermal Chiller", 420_000.0)
        else:
            af_cost = {
                "3-Axis (Z, Rx, Ry)": 5_200.0,
                "1-Axis Z-Only": 3_200.0,
                "Fixed Z-Focus (Manual)": 60.0,
            }.get(self.autofocus_mode, 100.0)
            _add("5. Metrology & Env", f"Autofocus Module ({self.autofocus_mode})", af_cost)

            if self.option_c_baseline_mm > 0.0:
                opt_c_cost = 4_500.0 if self.align_centroid_1s_nm <= 10.0 else 2_500.0
                _add("5. Metrology & Env", f"Option-C Off-Axis Alignment Microscope (B={self.option_c_baseline_mm:.0f} mm)", opt_c_cost)

            if self.has_coldplates:
                _add("5. Metrology & Env", "Water-Cooled Coldplate Loop & Chiller", 2_800.0)
            if self.has_ulpa_amc:
                _add("5. Metrology & Env", f"ISO-3 ULPA + AMC Carbon Filtration (NH3={self.amc_nh3_ppb:.1f} ppb)", 3_400.0)

            ctrl_cost = 2_800.0 if (self.enable_os3l and self.dmd_max_rate_khz >= 20.0) else (2_200.0 if self.dmd_max_rate_khz >= 20.0 else 260.0)
            _add("5. Metrology & Env", "FPGA Sync Trigger & Motion Controller", ctrl_cost)

        total = float(round(sum(x.total_usd for x in items), 2))
        return total, items

    def total_bom_usd(self) -> float:
        tot, _ = self.estimate_bom()
        return tot

    def to_yaml_str(self) -> str:
        return yaml.safe_dump(self.model_dump(), sort_keys=False, default_flow_style=False)

    @classmethod
    def from_yaml_str(cls, yaml_text: str) -> MachineProfile:
        raw = yaml.safe_load(yaml_text)
        if not isinstance(raw, dict):
            raise ValueError("Invalid machine profile YAML: expected mapping.")
        return cls(**raw)


def _machines_dir() -> Path:
    return get_project_root() / "configs" / "machines"


def load_machine_preset(preset_id: str) -> MachineProfile:
    path = _machines_dir() / f"{preset_id}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Machine preset YAML not found: {path.name}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return MachineProfile(**data)


def load_all_machine_presets() -> dict[str, MachineProfile]:
    out: dict[str, MachineProfile] = {}
    for pid in PRESET_ORDER:
        p_path = _machines_dir() / f"{pid}.yaml"
        if p_path.exists():
            out[pid] = load_machine_preset(pid)
    # Include any additional YAMLs dropped into configs/machines/
    for p_path in sorted(_machines_dir().glob("*.yaml")):
        pid = p_path.stem
        if pid not in out:
            out[pid] = load_machine_preset(pid)
    return out


def build_custom_profile(base_preset_id: str = "flagship_b2_266", **overrides: Any) -> MachineProfile:
    """Create a custom MachineProfile derived from a preset with updated parameter overrides."""
    base = load_machine_preset(base_preset_id).model_dump()
    base.update(overrides)
    if "preset_id" not in overrides:
        base["preset_id"] = "custom"
    if "display_name" not in overrides:
        base["display_name"] = f"Custom ({base.get('wavelength_nm', 266.0):.0f} nm / NA {base.get('na_image', 0.65):.2f})"
    if "tier" not in overrides:
        base["tier"] = "Custom Configuration"
    return MachineProfile(**base)


# ---------------------------------------------------------------------------
# Shared Streamlit helpers (lazy import so headless Python/pytest stays fast)
# ---------------------------------------------------------------------------

def safe_set_page_config(**kwargs: Any) -> None:
    """Call st.set_page_config only when not already owned by app/app.py st.navigation."""
    import streamlit as st

    if st.session_state.get("_nexacore_nav_active", False):
        return
    try:
        st.set_page_config(**kwargs)
    except Exception:
        pass


def get_active_machine_profile() -> MachineProfile:
    import streamlit as st

    prof = st.session_state.get("active_machine_profile")
    if isinstance(prof, MachineProfile):
        return prof
    if isinstance(prof, dict):
        try:
            loaded = MachineProfile(**prof)
            st.session_state["active_machine_profile"] = loaded
            return loaded
        except Exception:
            pass
    default_prof = load_machine_preset("flagship_b2_266")
    st.session_state["active_machine_profile"] = default_prof
    return default_prof


def set_active_machine_profile(profile: MachineProfile) -> None:
    import streamlit as st

    st.session_state["active_machine_profile"] = profile


def render_active_machine_sidebar_badge(allow_preset_switch: bool = True) -> MachineProfile:
    """Render a compact active-machine badge & optional quick switcher in st.sidebar."""
    import streamlit as st

    prof = get_active_machine_profile()
    bom_usd = prof.total_bom_usd()
    min_cd = prof.min_dense_cd_nm()
    dof_nm = prof.theoretical_dof_nm()

    st.sidebar.markdown(
        f"""
        <div style="border:1px solid #38bdf8;background:rgba(56,189,248,0.08);
                    border-radius:8px;padding:10px 12px;margin-bottom:8px;">
          <div style="font-size:0.72rem;color:#38bdf8;font-weight:700;letter-spacing:0.04em;">
            ACTIVE MACHINE PROFILE
          </div>
          <div style="font-size:0.96rem;color:#f8fafc;font-weight:700;margin:2px 0;">
            {prof.display_name}
          </div>
          <div style="font-size:0.78rem;color:#cbd5e1;">
            {prof.wavelength_nm:.0f} nm · NA {prof.na_image:.2f} · {prof.demagnification:.0f}×
          </div>
          <div style="font-size:0.76rem;color:#94a3b8;margin-top:4px;">
            BOM: <b>${bom_usd:,.0f}</b> · Min CD: <b>{min_cd:.0f} nm</b> · DoF: <b>{dof_nm:.0f} nm</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if allow_preset_switch:
        presets = load_all_machine_presets()
        options = list(presets.keys())
        labels = {k: f"{v.display_name} (${v.total_bom_usd():,.0f})" for k, v in presets.items()}
        if prof.preset_id == "custom":
            options = ["custom"] + options
            labels["custom"] = f"{prof.display_name} (${bom_usd:,.0f})"

        cur_idx = options.index(prof.preset_id) if prof.preset_id in options else 0
        chosen = st.sidebar.selectbox(
            "Quick Switch Machine",
            options,
            index=cur_idx,
            format_func=lambda x: labels[x],
            key="_sidebar_quick_machine_select",
        )
        if chosen != prof.preset_id and chosen in presets:
            set_active_machine_profile(presets[chosen])
            st.rerun()

    return get_active_machine_profile()


def render_lab_machine_context_callout() -> MachineProfile:
    """Display a non-intrusive active Studio machine banner inside Engineering Lab pages."""
    import streamlit as st

    prof = get_active_machine_profile()
    if prof.preset_id != "flagship_b2_266":
        st.info(
            f"Active Studio Machine is **{prof.display_name}** ({prof.wavelength_nm:.0f} nm · NA {prof.na_image:.2f} · "
            f"{prof.bridge_material}). Engineering Lab controls keep Architecture B2 baseline defaults unless adjusted in the sidebar.",
            icon=":material/tune:",
        )
    else:
        st.caption(
            f"Synced with Studio Active Machine: **{prof.display_name}** ({prof.wavelength_nm:.0f} nm · NA {prof.na_image:.2f} · {prof.bridge_material})"
        )
    return prof
