"""Multi-machine parametric 3D CAD assembly generator, exploded view, cutaway, ray-clash check, and STEP/STL/BOM exporters."""

from __future__ import annotations

import csv
import io
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import build123d as bd
import numpy as np
import trimesh

from b2_sim.common.config import get_project_root
from b2_sim.common.machine_profiles import MachineProfile, load_machine_preset
from b2_sim.common.plotting import GateStatus, evaluate_gate_max, evaluate_gate_min
from b2_sim.exp09_cad_assembly.cad_assembly import (
    ClashCheckRow,
    Exp09CadConfig,
    SubAssemblyPart,
    _box_at,
    _cyl_at,
    _make_part,
    _run_ray_to_metal_clash_check,
    _solid_to_trimesh,
    load_exp09_config,
    run_exp09_cad_assembly,
)


@dataclass
class MultiMachineCadResult:
    preset_id: str
    display_name: str
    parts: list[SubAssemblyPart]
    ray_polylines_mm: list[dict[str, Any]]
    clash_rows: list[ClashCheckRow]
    total_clashes: int
    min_ray_margin_mm: float
    total_mass_kg: float
    system_cg_mm: tuple[float, float, float]
    bounding_box_mm: tuple[float, float, float]
    build_time_s: float
    gate_statuses: dict[str, GateStatus] = field(default_factory=dict)
    all_gates_pass: bool = True
    bom_total_usd: float = 0.0
    notes: str = ""


def _hollow_tube_z(r_inner: float, r_outer: float, height: float, cx: float, cy: float, cz: float) -> bd.Solid:
    outer = _cyl_at(r_outer, height, cx, cy, cz)
    inner = _cyl_at(r_inner, height + 2.0, cx, cy, cz)
    return outer - inner


def _hollow_frame_box(
    dx: float,
    dy: float,
    dz: float,
    wall: float,
    cx: float,
    cy: float,
    cz: float,
    open_front: bool = True,
) -> bd.Solid:
    outer = _box_at(dx, dy, dz, cx, cy, cz)
    ix = dx - 2.0 * wall
    iy = dy - (wall if open_front else 2.0 * wall)
    cy_in = cy - (0.5 * wall + 0.5) if open_front else cy
    iz = dz - 2.0 * wall
    inner = _box_at(max(10.0, ix), max(10.0, iy), max(10.0, iz), cx, cy_in, cz)
    return outer - inner


def _make_cone_rays(
    wafer_z: float,
    pupil_z: float,
    top_z: float,
    na_image: float,
    clear_r_pupil: float,
    top_half_w: float,
    dmd_y_offset: float = 0.0,
) -> list[dict[str, Any]]:
    """Build clean multi-field 3D optical ray bundles from wafer -> objective -> modulator."""
    rays: list[dict[str, Any]] = []
    # Trace field points (0, 0) and 4 edges across +/- angles
    tan_theta = min(1.2, na_image / max(0.25, math.sqrt(max(0.05, 1.0 - na_image**2))))
    cone_r = min(clear_r_pupil * 0.78, abs(pupil_z - wafer_z) * tan_theta * 0.85)
    fields = [(0.0, 0.0), (0.04, 0.0), (-0.04, 0.0), (0.0, 0.04), (0.0, -0.04)]
    pupil_angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False) + 0.11
    for fx, fy in fields:
        p0 = np.array([fx, fy, wafer_z + 0.4], dtype=np.float64)
        for ang in pupil_angles:
            p1 = np.array([cone_r * math.cos(ang), cone_r * math.sin(ang), pupil_z], dtype=np.float64)
            p2 = np.array(
                [top_half_w * 0.48 * math.cos(ang), dmd_y_offset + top_half_w * 0.48 * math.sin(ang), top_z],
                dtype=np.float64,
            )
            rays.append(
                {
                    "field_xy": (fx, fy),
                    "points_mm": np.vstack([p0, p1, p2]),
                }
            )
    return rays


def _build_edu_405_cad(profile: MachineProfile, tol: float, include_hood: bool) -> tuple[list[SubAssemblyPart], list[dict[str, Any]]]:
    """Desktop 405 nm UV-LED ~18 kg, 350 x 300 x 420 mm extrusion frame + 4x objective + DLP4500."""
    parts: list[SubAssemblyPart] = []
    # 1. Al-6061 2020/4040 Open-Frame Rails (350 x 300 mm footprint)
    beam_h = 20.0
    # Left/right X rails + front/back Y rails
    for sy in (-135.0, 135.0):
        parts.append(
            _make_part(
                f"Base Rail Y={'+135' if sy > 0 else '-135'}",
                "1. Al-6061 Extrusion Base",
                profile.base_material,
                "#64748b",
                0.92,
                True,
                _box_at(350.0, 28.0, beam_h, 0.0, sy, -105.0),
                tol,
            )
        )
    for sx in (-160.0, 160.0):
        parts.append(
            _make_part(
                f"Side Crossbar X={'+160' if sx > 0 else '-160'}",
                "1. Al-6061 Extrusion Base",
                profile.base_material,
                "#64748b",
                0.92,
                True,
                _box_at(28.0, 240.0, beam_h, sx, 0.0, -105.0),
                tol,
            )
        )

    # 2. Stepper XY Stage + 50 mm Wafer Platen (top at Z=0)
    parts.append(
        _make_part(
            "NEMA-17 Leadscrew XY Stage",
            "2. Budget Stepper Stage",
            "Al-6061",
            "#475569",
            0.90,
            True,
            _box_at(150.0, 150.0, 52.0, 0.0, 0.0, -65.0),
            tol,
        )
    )
    parts.append(
        _make_part(
            "50 mm Aluminum Wafer Platen",
            "2. Budget Stepper Stage",
            "Al-6061",
            "#94a3b8",
            0.92,
            True,
            _cyl_at(36.0, 10.0, 0.0, 0.0, -8.0),
            tol,
        )
    )
    parts.append(
        _make_part(
            "Test Wafer / Glass Slide",
            "2. Budget Stepper Stage",
            "Silicon",
            "#38bdf8",
            0.95,
            False,
            _cyl_at(profile.wafer_size_mm * 0.5, 0.8, 0.0, 0.0, -0.4),
            tol,
        )
    )

    # 3. Twin 4040 Vertical Gantry Columns & Top Head Bridge (total height 420 mm: Z = -115 to +305)
    for sx in (-135.0, 135.0):
        parts.append(
            _make_part(
                f"Gantry Column X={'+135' if sx > 0 else '-135'}",
                "3. Al-6061 Gantry Frame",
                profile.gantry_material,
                "#94a3b8",
                0.90,
                True,
                _box_at(38.0, 38.0, 390.0, sx, 45.0, 100.0),
                tol,
            )
        )
    parts.append(
        _make_part(
            "Top Bridge Bar",
            "3. Al-6061 Gantry Frame",
            profile.bridge_material,
            "#cbd5e1",
            0.92,
            True,
            _box_at(308.0, 56.0, 26.0, 0.0, 45.0, 290.0),
            tol,
        )
    )

    # 4. 4x Achromatic Objective Barrel (hollow cylinder above 18 mm WD) + Optical Elements
    wd = max(12.0, profile.working_distance_mm)
    obj_bot = wd
    obj_h = 85.0
    obj_cz = obj_bot + 0.5 * obj_h
    parts.append(
        _make_part(
            "4x/NA 0.25 Objective Barrel",
            "4. Achromatic Objective",
            "Al-6061",
            "#1e293b",
            0.88,
            True,
            _hollow_tube_z(13.0, 22.0, obj_h, 0.0, 0.0, obj_cz),
            tol,
        )
    )
    parts.append(
        _make_part(
            "Achromatic Doublet Stack",
            "4. Achromatic Objective",
            "Corning-7980",
            "#22d3ee",
            0.65,
            False,
            _cyl_at(12.2, 16.0, 0.0, 0.0, obj_bot + 16.0),
            tol,
        )
    )

    # 5. DLP4500 EVM Modulator + 405 nm UV-LED Heatsink at Z ~ 215 mm
    parts.append(
        _make_part(
            "TI DLP4500 EVM Head",
            "5. DLP4500 & 405 nm LED",
            "Al-6061",
            "#334155",
            0.90,
            True,
            _box_at(95.0, 60.0, 18.0, 0.0, 0.0, 225.0),
            tol,
        )
    )
    parts.append(
        _make_part(
            "405 nm UV-LED Finned Heatsink",
            "5. DLP4500 & 405 nm LED",
            "Al-6061",
            "#f59e0b",
            0.90,
            True,
            _box_at(65.0, 55.0, 42.0, 0.0, 65.0, 225.0),
            tol,
        )
    )

    # 6. Optional Acrylic Safety Enclosure Hood (350 x 300 x 420 mm envelope)
    if include_hood:
        hood = _hollow_frame_box(350.0, 300.0, 410.0, 4.0, 0.0, 0.0, 100.0, open_front=True)
        parts.append(
            _make_part(
                "UV-Amber Acrylic Safety Hood",
                "6. Desktop Safety Hood",
                "Polycarbonate",
                "#f59e0b",
                0.18,
                True,
                hood,
                tol,
            )
        )

    rays = _make_cone_rays(
        wafer_z=0.0,
        pupil_z=obj_bot + 24.0,
        top_z=214.0,
        na_image=profile.na_image,
        clear_r_pupil=10.5,
        top_half_w=6.5,
    )
    return parts, rays


def _build_pro_365_cad(profile: MachineProfile, tol: float, include_hood: bool) -> tuple[list[SubAssemblyPart], list[dict[str, Any]]]:
    """Benchtop 365 nm i-Line ~185 kg, 650 x 550 x 820 mm granite/steel frame + DLP7000UV."""
    parts: list[SubAssemblyPart] = []

    # 1. Granite Benchtop Plinth + 4 Isolators (650 x 550 x 72 mm)
    parts.append(
        _make_part(
            "Granite Benchtop Baseplate",
            "1. Granite Base & Isolators",
            profile.base_material,
            "#334155",
            0.95,
            True,
            _box_at(650.0, 550.0, 72.0, 0.0, 0.0, -155.0),
            tol,
        )
    )
    if profile.has_isolators:
        iso_solids = [_cyl_at(32.0, 48.0, sx * 255.0, sy * 205.0, -215.0) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
        parts.append(
            _make_part(
                f"Elastomeric Isolators (4x, {profile.isolator_freq_hz:.1f} Hz)",
                "1. Granite Base & Isolators",
                "Rubber-Isolator",
                "#1e293b",
                0.95,
                True,
                bd.Compound(children=iso_solids),
                tol,
            )
        )

    # 2. Crossed-Roller 100 mm XY Stage + 1-Axis Z-Piezo Chuck
    parts.append(
        _make_part(
            "Crossed-Roller XY Stage (100 mm)",
            "2. XY Stage & 1-Axis Chuck",
            "Al-6061",
            "#475569",
            0.92,
            True,
            _box_at(260.0, 240.0, 82.0, 0.0, 0.0, -76.0),
            tol,
        )
    )
    parts.append(
        _make_part(
            "1-Axis Z-Piezo Chuck",
            "2. XY Stage & 1-Axis Chuck",
            "Steel-304",
            "#94a3b8",
            0.92,
            True,
            _cyl_at(58.0, 24.0, 0.0, 0.0, -14.0),
            tol,
        )
    )
    parts.append(
        _make_part(
            f"{profile.wafer_size_mm:.0f} mm Wafer",
            "2. XY Stage & 1-Axis Chuck",
            "Silicon",
            "#38bdf8",
            0.95,
            False,
            _cyl_at(profile.wafer_size_mm * 0.5, 0.9, 0.0, 0.0, -0.45),
            tol,
        )
    )

    # 3. Steel-304 Box Gantry & Metrology Bridge
    parts.append(
        _make_part(
            "Twin Gantry Columns (Steel-304)",
            "3. Steel-304 Gantry & Bridge",
            profile.gantry_material,
            "#64748b",
            0.90,
            True,
            bd.Compound(children=[_box_at(68.0, 100.0, 620.0, sx * 215.0, 0.0, 190.0) for sx in (-1.0, 1.0)]),
            tol,
        )
    )
    parts.append(
        _make_part(
            f"Optics Bridge ({profile.bridge_material})",
            "3. Steel-304 Gantry & Bridge",
            profile.bridge_material,
            "#94a3b8",
            0.92,
            True,
            _box_at(500.0, 150.0, 38.0, 0.0, 115.0, 480.0),
            tol,
        )
    )

    # 4. Telecentric i-Line Refractive Lens Barrel (L1-L5)
    wd = max(12.0, profile.working_distance_mm)
    parts.append(
        _make_part(
            "i-Line 365 nm Refractive Barrel",
            "4. Telecentric i-Line Lens",
            "Steel-304",
            "#475569",
            0.85,
            True,
            _hollow_tube_z(24.0, 36.0, 220.0, 0.0, 0.0, wd + 110.0),
            tol,
        )
    )
    parts.append(
        _make_part(
            "i-Line Lens Elements (L1-L5)",
            "4. Telecentric i-Line Lens",
            "Corning-7980",
            "#22d3ee",
            0.65,
            False,
            bd.Compound(children=[_cyl_at(22.0, 18.0, 0.0, 0.0, wd + 25.0 + 42.0 * k) for k in range(4)]),
            tol,
        )
    )

    # 5. Off-Axis Alignment Pod + DLP7000UV Modulator Head
    parts.append(
        _make_part(
            "Off-Axis Alignment Microscope",
            "5. Metrology & DLP7000UV",
            "Al-6061",
            "#10b981",
            0.90,
            True,
            _cyl_at(14.0, 95.0, 0.0, -56.0, 75.0),
            tol,
        )
    )
    parts.append(
        _make_part(
            "DLP7000UV Modulator & 365 nm Homogenizer",
            "5. Metrology & DLP7000UV",
            "Al-6061",
            "#0ea5e9",
            0.90,
            True,
            _box_at(180.0, 140.0, 58.0, 0.0, 0.0, 535.0),
            tol,
        )
    )

    # 6. Benchtop Enclosure (total envelope 650 x 550 x 820 mm)
    if include_hood:
        hood = _hollow_frame_box(650.0, 550.0, 760.0, 6.0, 0.0, 0.0, 195.0, open_front=True)
        parts.append(
            _make_part(
                "Benchtop Sheet-Metal Enclosure",
                "6. Benchtop Enclosure",
                "Al-6061",
                "#334155",
                0.20,
                True,
                hood,
                tol,
            )
        )

    rays = _make_cone_rays(
        wafer_z=0.0,
        pupil_z=wd + 110.0,
        top_z=504.0,
        na_image=profile.na_image,
        clear_r_pupil=20.0,
        top_half_w=10.0,
    )
    return parts, rays


def _build_industrial_248_cad(
    profile: MachineProfile, tol: float, include_hood: bool
) -> tuple[list[SubAssemblyPart], list[dict[str, Any]]]:
    """Fab-scale 248 nm KrF Excimer Scanner ~4,500 kg, 2200 x 1800 x 2400 mm reference tool."""
    parts: list[SubAssemblyPart] = []

    # 1. Massive Vibration-Isolated Granite Plinth (2200 x 1800 x 220 mm -> ~4,500 kg total machine)
    parts.append(
        _make_part(
            "Granite Fab Isolation Plinth (2.2 x 1.8 m)",
            "1. Granite Plinth & Air Mounts",
            profile.base_material,
            "#334155",
            0.95,
            True,
            _box_at(2200.0, 1800.0, 220.0, 0.0, 0.0, -340.0),
            tol,
        )
    )
    air_mounts = [_cyl_at(115.0, 150.0, sx * 860.0, sy * 680.0, -525.0) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    parts.append(
        _make_part(
            "Active Pneumatic Air Mounts (4x, 1.0 Hz)",
            "1. Granite Plinth & Air Mounts",
            "Steel-304",
            "#1e293b",
            0.95,
            True,
            bd.Compound(children=air_mounts),
            tol,
        )
    )

    # 2. 300 mm Dual-Stage Wafer Chuck & Mag-Lev Track
    parts.append(
        _make_part(
            "300 mm Dual-Stage Mag-Lev Carrier",
            "2. 300 mm Dual Wafer Stage",
            "Al-6061",
            "#475569",
            0.90,
            True,
            _box_at(920.0, 740.0, 160.0, 0.0, 0.0, -145.0),
            tol,
        )
    )
    parts.append(
        _make_part(
            "Zerodur 300 mm Wafer Chuck",
            "2. 300 mm Dual Wafer Stage",
            "Zerodur",
            "#94a3b8",
            0.94,
            True,
            _cyl_at(170.0, 48.0, 0.0, 0.0, -26.0),
            tol,
        )
    )
    parts.append(
        _make_part(
            "300 mm Production Silicon Wafer",
            "2. 300 mm Dual Wafer Stage",
            "Silicon",
            "#38bdf8",
            0.95,
            False,
            _cyl_at(150.0, 1.0, 0.0, 0.0, -0.5),
            tol,
        )
    )

    # 3. Mainframe Bridge & Metrology Frame (Invar-36 + Zerodur)
    cols = [_box_at(140.0, 180.0, 1680.0, sx * 620.0, 0.0, 620.0) for sx in (-1.0, 1.0)]
    parts.append(
        _make_part(
            f"Vibration-Isolated Mainframe ({profile.gantry_material})",
            "3. Zerodur / Invar Mainframe",
            profile.gantry_material,
            "#64748b",
            0.88,
            True,
            bd.Compound(children=cols),
            tol,
        )
    )
    parts.append(
        _make_part(
            f"Optics Reference Bridge ({profile.bridge_material})",
            "3. Zerodur / Invar Mainframe",
            profile.bridge_material,
            "#cbd5e1",
            0.92,
            True,
            _box_at(1380.0, 520.0, 110.0, 0.0, 260.0, 1020.0),
            tol,
        )
    )

    # 4. Towering KrF NA 0.85 Multi-Element Projection Column
    wd = max(8.0, profile.working_distance_mm)
    col_h = 840.0
    parts.append(
        _make_part(
            "KrF NA 0.85 Projection Lens Barrel",
            "4. KrF 0.85 NA Lens Column",
            "Invar-36",
            "#334155",
            0.84,
            True,
            _hollow_tube_z(115.0, 165.0, col_h, 0.0, 0.0, wd + 0.5 * col_h),
            tol,
        )
    )
    lens_stack = [_cyl_at(108.0, 42.0, 0.0, 0.0, wd + 55.0 + 95.0 * k) for k in range(8)]
    parts.append(
        _make_part(
            "Fused-Silica / CaF2 Lens Stack (16 Elements)",
            "4. KrF 0.85 NA Lens Column",
            "Corning-7980",
            "#22d3ee",
            0.62,
            False,
            bd.Compound(children=lens_stack),
            tol,
        )
    )

    # 5. 6-Inch Quartz Reticle Stage + KrF Excimer Illuminator Head (top Z ~ 1550 mm)
    parts.append(
        _make_part(
            "6-Inch Quartz Reticle Stage & Pellicle",
            "5. Reticle Stage & Illuminator",
            "Invar-36",
            "#a855f7",
            0.88,
            True,
            _hollow_tube_z(80.0, 195.0, 85.0, 0.0, 0.0, wd + col_h + 75.0),
            tol,
        )
    )
    parts.append(
        _make_part(
            "248 nm Excimer Beam Delivery & QUASAR Illuminator",
            "5. Reticle Stage & Illuminator",
            "Al-6061",
            "#0ea5e9",
            0.88,
            True,
            _box_at(620.0, 480.0, 320.0, 0.0, 0.0, wd + col_h + 330.0),
            tol,
        )
    )

    # 6. Full ISO-1 FOUP / SMIF Cleanroom Enclosure (2200 x 1800 x 2400 mm)
    if include_hood:
        hood = _hollow_frame_box(2200.0, 1800.0, 2320.0, 18.0, 0.0, 0.0, 450.0, open_front=True)
        parts.append(
            _make_part(
                "ISO-1 Cleanroom Enclosure & ULPA Roof",
                "6. Fab SMIF / Clean Enclosure",
                "Al-6061",
                "#1e293b",
                0.15,
                True,
                hood,
                tol,
            )
        )

    rays = _make_cone_rays(
        wafer_z=0.0,
        pupil_z=wd + 0.5 * col_h,
        top_z=wd + col_h + 32.0,
        na_image=profile.na_image,
        clear_r_pupil=95.0,
        top_half_w=60.0,
    )
    return parts, rays


def _infer_tier_key(profile: MachineProfile) -> str:
    pid = profile.preset_id
    if pid in {"edu_405_desktop", "pro_365_iline", "flagship_b2_266", "industrial_krf_248"}:
        return pid
    if profile.wafer_size_mm >= 250.0 or (not profile.is_maskless and profile.na_image >= 0.78):
        return "industrial_krf_248"
    if profile.wavelength_nm <= 300.0 and profile.na_image >= 0.52:
        return "flagship_b2_266"
    if profile.na_image >= 0.36 or profile.wavelength_nm <= 385.0:
        return "pro_365_iline"
    return "edu_405_desktop"


def apply_exploded_offsets(parts: list[SubAssemblyPart], exploded_pct: float) -> dict[int, tuple[float, float, float]]:
    """Compute crisp outward/vertical exploded translation vectors (mm) per part index."""
    frac = float(np.clip(exploded_pct, 0.0, 100.0)) / 100.0
    if frac <= 1e-6:
        return {i: (0.0, 0.0, 0.0) for i in range(len(parts))}

    all_z = [p.cg_mm[2] for p in parts]
    z_mid = float(np.median(all_z)) if all_z else 0.0
    offsets: dict[int, tuple[float, float, float]] = {}
    for i, p in enumerate(parts):
        sub = p.subsystem.lower()
        name = p.name.lower()
        dx, dy, dz = 0.0, 0.0, (p.cg_mm[2] - z_mid) * 0.45
        if "enclosure" in name or "hood" in name or "ulpa" in name or "plenum" in name:
            dy -= 260.0
            dz += 140.0
        elif "base" in sub or "isolator" in sub or "plinth" in name:
            dz -= 160.0
        elif "stage" in sub or "chuck" in sub or "wafer" in name:
            dy -= 110.0
            dz -= 55.0
        elif "option-c" in name or "alignment" in name:
            dy -= 140.0
        elif "lens" in sub or "mirror" in sub or "objective" in sub:
            dx += 95.0 if ("mirror" in name or "m2" in name) else 0.0
            dz += 45.0
        elif "dmd" in name or "modulator" in sub or "reticle" in name or "illuminat" in name:
            dz += 195.0
        offsets[i] = (dx * frac, dy * frac, dz * frac)
    return offsets


def extract_cutaway_mesh(mesh: trimesh.Trimesh, clip_x_positive: bool = False) -> trimesh.Trimesh:
    """Slice a trimesh cleanly to X <= 0 for cutaway visualization without heavy CSG failure."""
    if not clip_x_positive or len(mesh.faces) == 0:
        return mesh
    keep = mesh.triangles_center[:, 0] <= 0.0
    if not np.any(keep):
        return trimesh.Trimesh()
    sub = mesh.submesh([keep], append=True, repair=False)
    return sub if isinstance(sub, trimesh.Trimesh) else mesh


def build_cad_bom_csv(result: MultiMachineCadResult, profile: MachineProfile) -> str:
    """Return downloadable CSV combining CAD physical masses and line-item BOM estimates."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Section", "Item", "Subsystem", "Material", "Mass_kg", "CG_X_mm", "CG_Y_mm", "CG_Z_mm", "Cost_USD"])
    for p in result.parts:
        writer.writerow([
            "CAD Solid",
            p.name,
            p.subsystem,
            p.material_name,
            f"{p.mass_kg:.4f}",
            f"{p.cg_mm[0]:.2f}",
            f"{p.cg_mm[1]:.2f}",
            f"{p.cg_mm[2]:.2f}",
            "",
        ])
    _, bom_items = profile.estimate_bom()
    for b in bom_items:
        writer.writerow([
            "BOM Estimate",
            b.description,
            b.subsystem,
            profile.bridge_material if "Bridge" in b.description else "",
            "",
            "",
            "",
            "",
            f"{b.total_usd:.2f}",
        ])
    writer.writerow(["TOTAL", profile.display_name, "", "", f"{result.total_mass_kg:.2f}", "", "", "", f"{result.bom_total_usd:.2f}"])
    return buf.getvalue()


def export_multi_machine_cad_bytes(result: MultiMachineCadResult) -> tuple[bytes, bytes]:
    """Export any MultiMachineCadResult to valid STEP and STL byte payloads."""
    compound = bd.Compound(children=[p.solid for p in result.parts])
    with tempfile.NamedTemporaryFile(suffix=".step") as f_step, tempfile.NamedTemporaryFile(suffix=".stl") as f_stl:
        bd.export_step(compound, f_step.name)
        bd.export_stl(compound, f_stl.name)
        return Path(f_step.name).read_bytes(), Path(f_stl.name).read_bytes()


def build_machine_cad(
    profile: MachineProfile,
    include_hood: bool = True,
    tessellation_tol_mm: float = 0.8,
    export_to_disk: bool = False,
) -> MultiMachineCadResult:
    """Build parametric 3D CAD assembly for any MachineProfile preset or custom machine."""
    tier = _infer_tier_key(profile)
    bom_total = profile.total_bom_usd()

    # Exact preservation for Flagship B2-266 when using baseline frame materials & size
    if (
        tier == "flagship_b2_266"
        and profile.bridge_material == "Invar-36"
        and profile.gantry_material == "Steel-304"
        and abs(profile.abbe_offset_mm - 6.5) < 0.2
    ):
        cfg = load_exp09_config()
        cfg = cfg.model_copy(update={
            "include_hood": bool(include_hood),
            "tessellation_tolerance_mm": float(tessellation_tol_mm),
            "option_c_offset_mm": float(max(20.0, profile.option_c_baseline_mm)),
        })
        b2_res = run_exp09_cad_assembly(cfg=cfg, export_files=export_to_disk)
        return MultiMachineCadResult(
            preset_id=profile.preset_id,
            display_name=profile.display_name,
            parts=b2_res.parts,
            ray_polylines_mm=b2_res.ray_polylines_mm,
            clash_rows=b2_res.clash_rows,
            total_clashes=b2_res.total_clashes,
            min_ray_margin_mm=b2_res.min_ray_margin_mm,
            total_mass_kg=b2_res.total_mass_kg,
            system_cg_mm=b2_res.system_cg_mm,
            bounding_box_mm=b2_res.bounding_box_mm,
            build_time_s=b2_res.build_time_s,
            gate_statuses=b2_res.gate_statuses,
            all_gates_pass=b2_res.all_gates_pass,
            bom_total_usd=bom_total,
            notes="Verified B2-Catadioptric 19-solid Optiland-linked CAD assembly.",
        )

    t0 = time.perf_counter()
    if tier == "edu_405_desktop":
        parts, rays = _build_edu_405_cad(profile, tol=tessellation_tol_mm, include_hood=include_hood)
    elif tier == "pro_365_iline":
        parts, rays = _build_pro_365_cad(profile, tol=tessellation_tol_mm, include_hood=include_hood)
    elif tier == "industrial_krf_248":
        parts, rays = _build_industrial_248_cad(profile, tol=tessellation_tol_mm, include_hood=include_hood)
    else:
        # Custom B2-class machine with modified bridge/gantry materials
        cfg = load_exp09_config()
        cfg = cfg.model_copy(update={
            "bridge_material": profile.bridge_material if profile.bridge_material in {"Invar-36", "Zerodur", "Steel-304", "Al-6061"} else "Invar-36",
            "gantry_material": profile.gantry_material if profile.gantry_material in {"Steel-304", "Al-6061", "Invar-36"} else "Steel-304",
            "abbe_offset_mm": float(profile.abbe_offset_mm),
            "include_hood": bool(include_hood and profile.has_ulpa_amc),
            "tessellation_tolerance_mm": float(tessellation_tol_mm),
        })
        b2_res = run_exp09_cad_assembly(cfg=cfg, export_files=False)
        return MultiMachineCadResult(
            preset_id=profile.preset_id,
            display_name=profile.display_name,
            parts=b2_res.parts,
            ray_polylines_mm=b2_res.ray_polylines_mm,
            clash_rows=b2_res.clash_rows,
            total_clashes=b2_res.total_clashes,
            min_ray_margin_mm=b2_res.min_ray_margin_mm,
            total_mass_kg=b2_res.total_mass_kg,
            system_cg_mm=b2_res.system_cg_mm,
            bounding_box_mm=b2_res.bounding_box_mm,
            build_time_s=b2_res.build_time_s,
            gate_statuses=b2_res.gate_statuses,
            all_gates_pass=b2_res.all_gates_pass,
            bom_total_usd=bom_total,
            notes="Custom Catadioptric CAD assembly.",
        )

    clash_rows, total_clashes, min_margin = _run_ray_to_metal_clash_check(
        parts=parts,
        ray_polylines=rays,
        min_margin_gate_mm=2.0,
    )
    tot_mass = sum(p.mass_kg for p in parts)
    if tot_mass > 1e-9:
        cg = (
            sum(p.mass_kg * p.cg_mm[0] for p in parts) / tot_mass,
            sum(p.mass_kg * p.cg_mm[1] for p in parts) / tot_mass,
            sum(p.mass_kg * p.cg_mm[2] for p in parts) / tot_mass,
        )
    else:
        cg = (0.0, 0.0, 0.0)

    all_bounds = np.vstack([p.mesh.bounds for p in parts if len(p.mesh.vertices) > 0])
    bbox = tuple(float(v) for v in (np.max(all_bounds, axis=0) - np.min(all_bounds, axis=0)))
    gate_statuses: dict[str, GateStatus] = {
        "ray_clashes": "PASS" if total_clashes == 0 else "FAIL",
        "min_ray_margin": evaluate_gate_min(min_margin, 2.0),
    }

    res = MultiMachineCadResult(
        preset_id=profile.preset_id,
        display_name=profile.display_name,
        parts=parts,
        ray_polylines_mm=rays,
        clash_rows=clash_rows,
        total_clashes=total_clashes,
        min_ray_margin_mm=min_margin,
        total_mass_kg=tot_mass,
        system_cg_mm=cg,
        bounding_box_mm=bbox,
        build_time_s=time.perf_counter() - t0,
        gate_statuses=gate_statuses,
        all_gates_pass=all(s == "PASS" for s in gate_statuses.values()),
        bom_total_usd=bom_total,
        notes=f"Parametric build123d CAD for {profile.display_name}.",
    )

    if export_to_disk:
        cad_dir = get_project_root() / "artifacts" / "cad"
        cad_dir.mkdir(parents=True, exist_ok=True)
        step_b, stl_b = export_multi_machine_cad_bytes(res)
        (cad_dir / f"{profile.preset_id}_machine.step").write_bytes(step_b)
        (cad_dir / f"{profile.preset_id}_machine.stl").write_bytes(stl_b)

    return res
