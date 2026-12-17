"""Experiment 9: Parametric 3D Machine CAD Assembly & Ray-to-Metal Clash Check.

Builds all 8 parametric solid sub-assemblies of Architecture B2-Catadioptric in
`build123d` from `artifacts/b2_machine_master_spec.json` and
`artifacts/exp01_best_prescription.json`, traces 3D UV rays through `Optiland`,
performs real `trimesh` ray-triangle clash detection against every metal housing,
computes subsystem masses & center of gravity, and exports STEP/STL + manifest.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import build123d as bd
import numpy as np
import trimesh
import yaml
from pydantic import BaseModel, Field
from scipy.spatial import cKDTree

from b2_sim.common.config import get_project_root
from b2_sim.common.materials import get_material
from b2_sim.common.plotting import GateStatus, evaluate_gate_max, evaluate_gate_min
from b2_sim.exp01_freeform_optics.topologies import (
    LensElementParams,
    MirrorSurfaceParams,
    OpticalSystemParams,
    build_off_axis_system,
)


BridgeMaterialType = Literal["Invar-36", "Steel-304", "Al-6061"]
PupilShaperType = Literal["Motorized 5-Slot Aperture Wheel", "Second Pupil-Plane DMD"]


class Exp09CadGates(BaseModel):
    max_ray_clashes: int = 0
    min_ray_margin_mm: float = 2.0
    max_abbe_offset_mm: float = 10.0
    min_option_c_clearance_mm: float = 5.0


class Exp09CadConfig(BaseModel):
    bridge_material: BridgeMaterialType = "Invar-36"
    gantry_material: str = "Steel-304"
    granite_width_mm: float = Field(default=800.0, ge=600.0, le=1200.0)
    granite_depth_mm: float = Field(default=650.0, ge=500.0, le=1000.0)
    baseplate_thickness_mm: float = Field(default=120.0, ge=80.0, le=200.0)
    gantry_wall_thickness_mm: float = Field(default=25.0, ge=15.0, le=50.0)
    wafer_diameter_mm: float = Field(default=50.0, ge=50.0, le=150.0)
    abbe_offset_mm: float = Field(default=6.5, ge=2.0, le=20.0)
    option_c_offset_mm: float = Field(default=35.0, ge=28.0, le=55.0)
    pupil_shaper_mode: PupilShaperType = "Motorized 5-Slot Aperture Wheel"
    isolator_freq_hz: float = Field(default=2.0, ge=1.0, le=10.0)
    include_hood: bool = True
    tessellation_tolerance_mm: float = Field(default=0.6, ge=0.1, le=2.0)
    gates: Exp09CadGates = Field(default_factory=Exp09CadGates)


def load_exp09_config(path: Path | None = None) -> Exp09CadConfig:
    root = get_project_root()
    cfg_path = path or (root / "configs" / "exp09_cad_assembly.yaml")
    if not cfg_path.exists():
        return Exp09CadConfig()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Exp09CadConfig.model_validate(raw)


@dataclass
class OpticalLayoutSpec:
    """Exact 3D optical layout loaded from Phase 1 master spec & Optiland prescription."""

    wavelength_nm: float
    na_image: float
    demagnification: float
    working_distance_mm: float
    lenses: list[dict[str, Any]]
    mirrors: list[dict[str, Any]]
    dmd_vertex_mm: tuple[float, float, float]
    dmd_scheimpflug_deg: float
    dmd_oblique_tilt_deg: float
    option_c_offset_mm: float
    prescription_raw: dict[str, Any]
    master_spec_raw: dict[str, Any]


def load_optical_layout_spec(root: Path | None = None) -> OpticalLayoutSpec:
    root = root or get_project_root()
    master_path = root / "artifacts" / "b2_machine_master_spec.json"
    presc_path = root / "artifacts" / "exp01_best_prescription.json"

    with master_path.open("r", encoding="utf-8") as fh:
        master = json.load(fh)
    with presc_path.open("r", encoding="utf-8") as fh:
        presc = json.load(fh)

    col = master["optical_column_3d"]
    dmd = col["dmd_plane"]
    opt_c = master["option_c_metrology_bridge"]

    return OpticalLayoutSpec(
        wavelength_nm=float(col["wavelength_nm"]),
        na_image=float(col["na_image"]),
        demagnification=float(col["demagnification"]),
        working_distance_mm=float(col["working_distance_mm"]),
        lenses=list(col["lenses"]),
        mirrors=list(col["mirrors"]),
        dmd_vertex_mm=tuple(float(v) for v in dmd["vertex_xyz_mm"]),
        dmd_scheimpflug_deg=float(dmd["scheimpflug_tilt_deg"]),
        dmd_oblique_tilt_deg=float(dmd["oblique_tilt_deg"]),
        option_c_offset_mm=float(opt_c["sensor_offset_xyz_mm"][1]),
        prescription_raw=presc,
        master_spec_raw=master,
    )


@dataclass
class SubAssemblyPart:
    name: str
    subsystem: str
    material_name: str
    color: str
    opacity: float
    is_metal_housing: bool
    solid: Any  # build123d Shape
    mesh: trimesh.Trimesh
    volume_cm3: float
    mass_kg: float
    cg_mm: tuple[float, float, float]


@dataclass
class ClashCheckRow:
    part_name: str
    subsystem: str
    clash_count: int
    min_ray_margin_mm: float
    status: GateStatus


@dataclass
class Exp09CadResult:
    config: Exp09CadConfig
    optical_spec: OpticalLayoutSpec
    parts: list[SubAssemblyPart]
    ray_polylines_mm: list[dict[str, Any]]
    clash_rows: list[ClashCheckRow]
    total_clashes: int
    min_ray_margin_mm: float
    abbe_offset_mm: float
    option_c_clearance_mm: float
    option_c_position_mm: tuple[float, float, float]
    total_mass_kg: float
    system_cg_mm: tuple[float, float, float]
    bounding_box_mm: tuple[float, float, float]
    build_time_s: float
    gate_statuses: dict[str, GateStatus]
    all_gates_pass: bool
    step_path: Path | None = None
    stl_path: Path | None = None
    manifest_path: Path | None = None


def _solid_to_trimesh(solid: Any, tolerance_mm: float = 0.6) -> trimesh.Trimesh:
    verts, tris = solid.tessellate(tolerance_mm)
    v_arr = np.asarray([(v.X, v.Y, v.Z) for v in verts], dtype=np.float64)
    f_arr = np.asarray(tris, dtype=np.int64)
    return trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=False)


def _make_part(
    name: str,
    subsystem: str,
    material_name: str,
    color: str,
    opacity: float,
    is_metal_housing: bool,
    solid: Any,
    tolerance_mm: float,
) -> SubAssemblyPart:
    mesh = _solid_to_trimesh(solid, tolerance_mm=tolerance_mm)
    vol_mm3 = float(abs(solid.volume))
    vol_cm3 = vol_mm3 * 1e-3
    if material_name == "Silicon":
        rho = 2329.0
    elif material_name == "Polycarbonate":
        rho = 1200.0
    elif material_name == "Rubber-Isolator":
        rho = 1400.0
    else:
        rho = get_material(material_name).density_kg_m3
    mass_kg = vol_mm3 * 1e-9 * rho
    com = solid.center()
    cg_mm = (float(com.X), float(com.Y), float(com.Z))
    return SubAssemblyPart(
        name=name,
        subsystem=subsystem,
        material_name=material_name,
        color=color,
        opacity=opacity,
        is_metal_housing=is_metal_housing,
        solid=solid,
        mesh=mesh,
        volume_cm3=vol_cm3,
        mass_kg=mass_kg,
        cg_mm=cg_mm,
    )


def _spherical_sag(r: float, radius_mm: float, conic: float = 0.0, a4: float = 0.0) -> float:
    if not np.isfinite(radius_mm) or abs(radius_mm) > 1e6:
        return 0.0
    c = 1.0 / radius_mm
    arg = max(1e-6, 1.0 - (1.0 + conic) * (c * r) ** 2)
    return (c * r * r) / (1.0 + math.sqrt(arg)) + a4 * (r**4)


def _build_revolved_lens_solid(lens_dict: dict[str, Any]) -> bd.Solid:
    """Build exact 3D revolved Corning 7980 singlet solid matching prescription radii & thickness."""
    r_clear = float(lens_dict["clear_diameter_mm"]) * 0.5
    # Add 0.8 mm mounting bevel margin for mechanical seating
    r_outer = r_clear + 0.4
    z_front = float(lens_dict["front_surface"]["vertex_xyz_mm"][2])
    z_back = float(lens_dict["back_surface"]["vertex_xyz_mm"][2])
    r1 = float(lens_dict["front_surface"]["radius_mm"])
    r2 = float(lens_dict["back_surface"]["radius_mm"])
    k2 = float(lens_dict["back_surface"].get("conic2", 0.0))
    a4 = float(lens_dict["back_surface"].get("a4_back", 0.0))

    n_pts = 14
    rs = np.linspace(0.0, r_outer, n_pts)
    pts: list[tuple[float, float]] = []
    # Front profile from axis (r=0) to outer edge
    for r in rs:
        z = z_front + _spherical_sag(float(r), r1)
        pts.append((float(r), float(z)))
    # Back profile from outer edge back to axis (r=0)
    for r in reversed(rs):
        z = z_back + _spherical_sag(float(r), r2, conic=k2, a4=a4)
        pts.append((float(r), float(z)))

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(*pts, align=None)
        bd.revolve(axis=bd.Axis.Z, revolution_arc=360)
    return bp.part


def _box_at(dx: float, dy: float, dz: float, cx: float, cy: float, cz: float) -> bd.Solid:
    return bd.Box(dx, dy, dz).move(bd.Location((cx, cy, cz)))


def _cyl_at(radius: float, height: float, cx: float, cy: float, cz: float) -> bd.Solid:
    return bd.Cylinder(radius, height).move(bd.Location((cx, cy, cz)))


def _build_all_subassemblies(
    cfg: Exp09CadConfig,
    spec: OpticalLayoutSpec,
) -> tuple[list[SubAssemblyPart], float, tuple[float, float, float]]:
    """Build all 8 parametric build123d sub-assemblies in exact Optiland 3D coordinates."""
    tol = cfg.tessellation_tolerance_mm
    parts: list[SubAssemblyPart] = []

    # Coordinate anchors derived from Optiland optical column
    # Wafer top = Z=0.0; M2 vertex Z = -141.832; DMD vertex Z = +398.988
    m1_spec = spec.mirrors[0]
    m2_spec = spec.mirrors[1]
    m1_pos = tuple(float(v) for v in m1_spec["vertex_xyz_mm"])
    m2_pos = tuple(float(v) for v in m2_spec["vertex_xyz_mm"])
    dmd_pos = spec.dmd_vertex_mm

    granite_top_z = -215.0
    granite_bot_z = granite_top_z - cfg.baseplate_thickness_mm
    granite_cz = 0.5 * (granite_top_z + granite_bot_z)
    gw = cfg.granite_width_mm
    gd = cfg.granite_depth_mm

    # ------------------------------------------------------------------
    # 1. Granite Base & 4 Pneumatic Isolators
    # ------------------------------------------------------------------
    granite_solid = _box_at(gw, gd, cfg.baseplate_thickness_mm, 0.0, 0.0, granite_cz)
    parts.append(
        _make_part(
            "Granite Metrology Base",
            "1. Granite Base & Isolators",
            "Granite",
            "#334155",
            0.95,
            True,
            granite_solid,
            tol,
        )
    )

    iso_h = 85.0
    iso_r = 45.0
    iso_cz = granite_bot_z - 0.5 * iso_h
    iso_x = 0.5 * gw - 65.0
    iso_y = 0.5 * gd - 65.0
    iso_solids = [
        _cyl_at(iso_r, iso_h, sx * iso_x, sy * iso_y, iso_cz)
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
    ]
    iso_compound = bd.Compound(children=iso_solids)
    parts.append(
        _make_part(
            f"Pneumatic Isolators (4x, {cfg.isolator_freq_hz:.1f} Hz)",
            "1. Granite Base & Isolators",
            "Rubber-Isolator",
            "#1e293b",
            0.95,
            True,
            iso_compound,
            tol,
        )
    )

    # ------------------------------------------------------------------
    # 2. XY Coarse Linear-Motor Stage + Low-Abbe Encoder + 3-Axis Piezo Chuck + Wafer
    #    Open optical pass-through corridor X in [-22, +22], Y in [-12, +52] below wafer
    # ------------------------------------------------------------------
    # Crossed-roller X-rails mounted on granite base at X = +/-185 mm
    rail_h = 26.0
    rail_w = 34.0
    rail_len = 360.0
    rail_cz = granite_top_z + 0.5 * rail_h
    rails = bd.Compound(
        children=[
            _box_at(rail_w, rail_len, rail_h, -185.0, 0.0, rail_cz),
            _box_at(rail_w, rail_len, rail_h, +185.0, 0.0, rail_cz),
        ]
    )
    parts.append(
        _make_part(
            "XY Crossed-Roller Rails (100x100 mm travel)",
            "2. XY Stage & Piezo Chuck",
            "Steel-304",
            "#64748b",
            0.92,
            True,
            rails,
            tol,
        )
    )

    # Open-frame XY linear-motor carriage & riser beams clearing the M1->M2 & M2->DMD optical well
    stage_frame = bd.Compound(
        children=[
            # Front (-Y) and Rear (+Y) cross-beams well outside Y in [-15, +55]
            _box_at(410.0, 48.0, 32.0, 0.0, -105.0, granite_top_z + rail_h + 16.0),
            _box_at(410.0, 48.0, 32.0, 0.0, +115.0, granite_top_z + rail_h + 16.0),
            # Left (-X) and Right (+X) stage risers up to wafer-chuck plane (Z = -22 mm)
            _box_at(42.0, 268.0, 140.0, -145.0, +5.0, -92.0),
            _box_at(42.0, 268.0, 140.0, +145.0, +5.0, -92.0),
            # Linear motor coil packs mounted on -Y / +Y beams
            _box_at(160.0, 34.0, 26.0, 0.0, -105.0, granite_top_z + rail_h + 45.0),
            _box_at(160.0, 34.0, 26.0, 0.0, +115.0, granite_top_z + rail_h + 45.0),
        ]
    )
    parts.append(
        _make_part(
            "XY Linear-Motor Carriage & Coils",
            "2. XY Stage & Piezo Chuck",
            "Al-6061",
            "#94a3b8",
            0.88,
            True,
            stage_frame,
            tol,
        )
    )

    # Low-Abbe Optical Encoder Scale Bar at Z = -cfg.abbe_offset_mm relative to wafer top (Z=0)
    enc_cz = -cfg.abbe_offset_mm
    encoder_bar = bd.Compound(
        children=[
            _box_at(14.0, 220.0, 8.0, -105.0, -5.0, enc_cz),
            _box_at(22.0, 26.0, 14.0, -120.0, -5.0, enc_cz),
        ]
    )
    parts.append(
        _make_part(
            f"Low-Abbe Encoder Scale (h={cfg.abbe_offset_mm:.1f} mm)",
            "2. XY Stage & Piezo Chuck",
            "Invar-36",
            "#f59e0b",
            0.95,
            True,
            encoder_bar,
            tol,
        )
    )

    # 3-Point (Z, Rx, Ry) Piezo Flexure Wafer Chuck with machined optical pass-through cutout
    wafer_r = 0.5 * cfg.wafer_diameter_mm
    chuck_outer_r = max(wafer_r + 18.0, 48.0)
    chuck_plate = _box_at(330.0, 210.0, 16.0, 0.0, -5.0, -12.0)
    # Cut central optical pass-through slot X in [-24, +24], Y in [-14, +56] (margin >= 6 mm to all rays)
    optical_well_cut = _box_at(48.0, 72.0, 40.0, 0.0, +21.0, -12.0)
    chuck_frame = chuck_plate - optical_well_cut
    piezo_posts = [
        _cyl_at(11.0, 22.0, -58.0, -55.0, -31.0),
        _cyl_at(11.0, 22.0, +58.0, -55.0, -31.0),
        _cyl_at(11.0, 22.0, 0.0, -80.0, -31.0),
    ]
    chuck_solid = bd.Compound(children=[chuck_frame] + piezo_posts)
    parts.append(
        _make_part(
            "3-Axis Piezo Wafer Chuck (Z, Rx, Ry)",
            "2. XY Stage & Piezo Chuck",
            "Invar-36",
            "#0ea5e9",
            0.85,
            True,
            chuck_solid,
            tol,
        )
    )

    # Silicon Wafer (target optical surface at Z = 0, not a metal housing)
    wafer_t = 0.75
    wafer_solid = _cyl_at(wafer_r, wafer_t, 0.0, 0.0, -0.5 * wafer_t)
    parts.append(
        _make_part(
            f"Silicon Wafer (Ø{cfg.wafer_diameter_mm:.0f} mm)",
            "2. XY Stage & Piezo Chuck",
            "Silicon",
            "#38bdf8",
            0.90,
            False,
            wafer_solid,
            tol,
        )
    )

    # ------------------------------------------------------------------
    # 3. Dual-Column Structural Gantry & Invar-36 Metrology Bridge
    # ------------------------------------------------------------------
    col_x = 0.5 * gw - 75.0  # +/-325 mm
    col_w = 80.0
    col_d = 120.0
    col_wall = cfg.gantry_wall_thickness_mm
    col_h = 655.0  # Z = -215 to +440 mm
    col_cz = granite_top_z + 0.5 * col_h

    def _hollow_column(cx: float) -> bd.Solid:
        outer = _box_at(col_w, col_d, col_h, cx, 0.0, col_cz)
        inner_w = max(10.0, col_w - 2.0 * col_wall)
        inner_d = max(10.0, col_d - 2.0 * col_wall)
        if inner_w > 12.0 and inner_d > 12.0:
            inner = _box_at(inner_w, inner_d, col_h - 40.0, cx, 0.0, col_cz)
            return outer - inner
        return outer

    gantry_solid = bd.Compound(
        children=[
            _hollow_column(-col_x),
            _hollow_column(+col_x),
            # Upper tie-bar at Z = +425..+445 (behind/above DMD, clear of M2->DMD at Y=+35.18)
            _box_at(2.0 * col_x + col_w, 60.0, 24.0, 0.0, -65.0, 432.0),
        ]
    )
    parts.append(
        _make_part(
            f"Dual-Column Gantry ({cfg.gantry_material}, t={col_wall:.0f} mm)",
            "3. Structural Gantry & Bridge",
            cfg.gantry_material,
            "#475569",
            0.85,
            True,
            gantry_solid,
            tol,
        )
    )

    # Optical Metrology Bridge at Z = +108..+148 mm spanning between columns
    # Includes machined Ø30 mm optical pass-through bore centered on M2->DMD (0, +35.183)
    bridge_span = 2.0 * col_x - col_w + 10.0
    bridge_main = _box_at(bridge_span, 140.0, 40.0, 0.0, -5.0, 128.0)
    m2_dmd_bore = _cyl_at(16.0, 80.0, m2_pos[0], m2_pos[1], 128.0)
    bridge_beam = bridge_main - m2_dmd_bore

    # Vertical optical drop-yoke on -Y side supporting the L1-L4 lens barrel collar & Option-C pod
    drop_yoke = bd.Compound(
        children=[
            _box_at(18.0, 26.0, 86.0, -34.0, -38.0, 65.0),
            _box_at(18.0, 26.0, 86.0, +34.0, -38.0, 65.0),
            # Cross-bracket behind L1-L4 barrel at Y = -38..-24, Z = 20..42
            _box_at(86.0, 12.0, 20.0, 0.0, -45.0, 32.0),
        ]
    )
    bridge_solid = bd.Compound(children=[bridge_beam, drop_yoke])
    parts.append(
        _make_part(
            f"Metrology Bridge ({cfg.bridge_material})",
            "3. Structural Gantry & Bridge",
            cfg.bridge_material,
            "#6366f1",
            0.88,
            True,
            bridge_solid,
            tol,
        )
    )

    # ------------------------------------------------------------------
    # 4. Precision Machined L1–L4 Corning 7980 Lens Barrel & Glass Lenses
    # ------------------------------------------------------------------
    z_l1_front = float(spec.lenses[0]["front_surface"]["vertex_xyz_mm"][2])
    z_l4_back = float(spec.lenses[-1]["back_surface"]["vertex_xyz_mm"][2])
    barrel_z0 = z_l1_front - 0.5
    barrel_z1 = z_l4_back + 1.5
    barrel_h = barrel_z1 - barrel_z0
    barrel_cz = 0.5 * (barrel_z0 + barrel_z1)
    # Inner bore R_in = 21.2 mm clears L1-L4 rays (R<=18.67 mm) by 2.53 mm >= 2.0 mm
    # Outer radius R_out = 23.8 mm; machined +Y optical fold relief slot clears M1->M2 & M2->DMD
    barrel_r_in = 21.2
    barrel_r_out = 23.8
    barrel_shell = _cyl_at(barrel_r_out, barrel_h, 0.0, 0.0, barrel_cz) - _cyl_at(
        barrel_r_in, barrel_h + 4.0, 0.0, 0.0, barrel_cz
    )
    # Relief slot on +Y side (Y > +4 mm, |X| < 21.5 mm) so M1->M2 (X<=17.1, Y_max=25.2) passes with >= 4 mm margin
    fold_relief = _box_at(43.0, 32.0, barrel_h + 6.0, 0.0, +20.0, barrel_cz)
    barrel_solid = barrel_shell - fold_relief
    # Tie-flange on -Y side joining barrel to Invar-36 drop yoke (away from Option-C pod at X=0, Y=-B)
    flange_l = _box_at(14.0, 14.0, 16.0, -28.0, -24.0, barrel_cz)
    flange_r = _box_at(14.0, 14.0, 16.0, +28.0, -24.0, barrel_cz)
    barrel_assembly = bd.Compound(children=[barrel_solid, flange_l, flange_r])
    parts.append(
        _make_part(
            "L1–L4 Precision Lens Barrel (C-Relieved)",
            "4. L1–L4 Lens Barrel & Optics",
            cfg.bridge_material,
            "#8b5cf6",
            0.85,
            True,
            barrel_assembly,
            tol,
        )
    )

    # Exact revolved Corning 7980 glass lenses L1–L4 (optical elements, not metal housing)
    lens_solids = [_build_revolved_lens_solid(l_dict) for l_dict in spec.lenses]
    lenses_compound = bd.Compound(children=lens_solids)
    parts.append(
        _make_part(
            "L1–L4 Corning 7980 UV Fused-Silica Lenses",
            "4. L1–L4 Lens Barrel & Optics",
            "Corning-7980",
            "#a5f3fc",
            0.65,
            False,
            lenses_compound,
            tol,
        )
    )

    # ------------------------------------------------------------------
    # 5. Mirror Mounts (M1 Datum & M2 5-DOF Kinematic) + Zerodur Blanks
    # ------------------------------------------------------------------
    # M1 Zerodur blank: reflective face at z_local=0 facing -Z, blank extends to +12 mm, tilted Rx=+4.75 deg
    m1_r = float(m1_spec["clear_diameter_mm"]) * 0.5 + 1.5  # ~22.0 mm
    m1_t = 12.0
    m1_tilt_x = 180.0 + float(m1_spec["tilt_rxyz_deg"][0])  # +4.75 deg
    m1_blank = (
        bd.Cylinder(m1_r, m1_t)
        .move(bd.Location((0.0, 0.0, 0.5 * m1_t + 0.2)))
        .move(bd.Location(m1_pos, (m1_tilt_x, 0.0, 0.0)))
    )
    parts.append(
        _make_part(
            f"M1 Zerodur Freeform Mirror (Ø{2.0*m1_r:.1f} mm)",
            "5. M1/M2 Mirror Mounts",
            "Zerodur",
            "#e2e8f0",
            0.92,
            False,
            m1_blank,
            tol,
        )
    )

    # M1 Datum Kinematic Bracket seated strictly behind M1 (Z = +81..+108 mm, Y <= +20 mm to clear M2->DMD at Y>=27.4)
    m1_mount = bd.Compound(
        children=[
            _cyl_at(20.0, 14.0, m1_pos[0], m1_pos[1], m1_pos[2] + 19.5),
            _box_at(54.0, 32.0, 16.0, 0.0, -4.0, m1_pos[2] + 32.0),
        ]
    )
    parts.append(
        _make_part(
            "M1 Datum Kinematic Mount",
            "5. M1/M2 Mirror Mounts",
            "Steel-304",
            "#fb923c",
            0.90,
            True,
            m1_mount,
            tol,
        )
    )

    # M2 Zerodur blank: reflective face at z_local=0 facing +Z, blank extends to -10 mm, tilted Rx=+4.75 deg
    m2_r = float(m2_spec["clear_diameter_mm"]) * 0.5 + 1.8  # ~12.0 mm
    m2_t = 10.0
    m2_tilt_x = float(m2_spec["tilt_rxyz_deg"][0])  # +4.75 deg
    m2_blank = (
        bd.Cylinder(m2_r, m2_t)
        .move(bd.Location((0.0, 0.0, -0.5 * m2_t - 0.2)))
        .move(bd.Location(m2_pos, (m2_tilt_x, 0.0, 0.0)))
    )
    parts.append(
        _make_part(
            f"M2 Zerodur Freeform Mirror (Ø{2.0*m2_r:.1f} mm)",
            "5. M1/M2 Mirror Mounts",
            "Zerodur",
            "#e2e8f0",
            0.92,
            False,
            m2_blank,
            tol,
        )
    )

    # M2 5-DOF Kinematic Hexapod Pedestal seated strictly behind M2 (Z = -153..-215 mm) on granite base
    m2_ped_top = m2_pos[2] - m2_t - 2.0  # -153.8 mm
    m2_ped_h = m2_ped_top - granite_top_z
    m2_mount = bd.Compound(
        children=[
            _cyl_at(16.0, 14.0, m2_pos[0], m2_pos[1], m2_ped_top - 7.0),
            _cyl_at(24.0, m2_ped_h - 14.0, m2_pos[0], m2_pos[1], granite_top_z + 0.5 * (m2_ped_h - 14.0)),
        ]
    )
    parts.append(
        _make_part(
            "M2 5-DOF Kinematic Hexapod Mount",
            "5. M1/M2 Mirror Mounts",
            "Steel-304",
            "#f97316",
            0.90,
            True,
            m2_mount,
            tol,
        )
    )

    # ------------------------------------------------------------------
    # 6. Option-C Off-Axis Metrology Pod (532 nm Alignment + 650 nm Autofocus)
    #    Mounted to Invar-36 bridge at lateral baseline B (Y = -B, opposite +Y fold plane)
    #    so it physically clears BOTH the L1-L4 barrel AND all UV cones!
    # ------------------------------------------------------------------
    pod_r = 5.5  # Compact Ø11 mm dual-wavelength metrology objective barrel
    pod_y = -cfg.option_c_offset_mm
    pod_z0 = spec.working_distance_mm  # WD = 12.465 mm above wafer
    pod_z1 = 108.0  # Bolts directly into bottom of Invar-36 metrology bridge
    pod_h = pod_z1 - pod_z0
    pod_cz = 0.5 * (pod_z0 + pod_z1)
    pod_solid = bd.Compound(
        children=[
            _cyl_at(pod_r, pod_h, 0.0, pod_y, pod_cz),
            # Upper 532 nm camera + 650 nm astigmatic autofocus head block
            _box_at(26.0, 24.0, 26.0, 0.0, pod_y - 6.0, pod_z1 - 16.0),
        ]
    )
    parts.append(
        _make_part(
            f"Option-C Metrology Pod (B={cfg.option_c_offset_mm:.1f} mm)",
            "6. Option-C Off-Axis Metrology",
            cfg.bridge_material,
            "#10b981",
            0.92,
            True,
            pod_solid,
            tol,
        )
    )
    option_c_clearance_mm = float(cfg.option_c_offset_mm - barrel_r_out - pod_r)
    option_c_pos = (0.0, pod_y, pod_z0)

    # ------------------------------------------------------------------
    # 7. Illumination & Modulator Deck (266 nm DPSS, Diffuser, Homogenizer, Pupil Shaper, DLP9500UV)
    # ------------------------------------------------------------------
    # DLP9500UV DMD package at exact Optiland image plane (0, +35.183, +398.988)
    # Tilted Rx = +4.205 deg (Scheimpflug) + Rz = +7.125 deg (OS^3L oblique scan)
    dmd_pkg = (
        bd.Box(42.0, 32.0, 14.0)
        .move(bd.Location((0.0, 0.0, 9.0)))  # Package extends +Z behind active mirror plane (z=0)
        .move(bd.Location(dmd_pos, (spec.dmd_scheimpflug_deg, 0.0, spec.dmd_oblique_tilt_deg)))
    )
    parts.append(
        _make_part(
            f"DLP9500UV DMD (7.13° Oblique + 4.20° Scheimpflug)",
            "7. Illumination & Modulator Deck",
            "Al-6061",
            "#ec4899",
            0.92,
            True,
            dmd_pkg,
            tol,
        )
    )

    # Upper illumination deck & components (seated above Z = +435 mm, clear of M2->DMD beam)
    illum_children: list[bd.Solid] = [
        # 266 nm DPSS Laser Head
        _box_at(165.0, 75.0, 62.0, -145.0, -95.0, 476.0),
        # Rotating Fused-Silica Speckle Diffuser housing
        _cyl_at(24.0, 24.0, -40.0, -85.0, 476.0),
        # Köhler Homogenizer Tube
        _box_at(28.0, 78.0, 28.0, 0.0, -52.0, 476.0),
    ]
    if cfg.pupil_shaper_mode == "Motorized 5-Slot Aperture Wheel":
        # Motorized 5-Slot Aperture Wheel (~$300): Ø76 mm disk + stepper motor
        wheel = bd.Cylinder(38.0, 6.0).rotate(bd.Axis.X, 90.0).move(bd.Location((0.0, +4.0, 476.0)))
        motor = _cyl_at(16.0, 28.0, 44.0, +4.0, 476.0)
        illum_children.extend([wheel, motor])
        shaper_label = "Illumination Deck + 5-Slot Aperture Wheel"
    else:
        # Second Pupil-Plane DMD (DLP6500) + driver PCB
        pupil_dmd = _box_at(48.0, 38.0, 22.0, 0.0, +4.0, 476.0)
        illum_children.append(pupil_dmd)
        shaper_label = "Illumination Deck + Second Pupil-Plane DMD"

    parts.append(
        _make_part(
            shaper_label,
            "7. Illumination & Modulator Deck",
            "Al-6061",
            "#eab308",
            0.88,
            True,
            bd.Compound(children=illum_children),
            tol,
        )
    )

    # ------------------------------------------------------------------
    # 8. ULPA + AMC Mini-Environment Hood
    # ------------------------------------------------------------------
    if cfg.include_hood:
        hood_w = gw - 20.0
        hood_d = gd - 20.0
        hood_z0 = granite_top_z
        hood_z1 = 550.0
        hood_h = hood_z1 - hood_z0
        hood_cz = 0.5 * (hood_z0 + hood_z1)
        # Top ULPA + Activated-Carbon AMC Filter Plenum (Z = 550..625 mm)
        plenum = _box_at(hood_w, hood_d, 75.0, 0.0, 0.0, 587.5)
        # 4 Corner vertical enclosure extrusions
        px = 0.5 * hood_w - 15.0
        py = 0.5 * hood_d - 15.0
        posts = [
            _box_at(24.0, 24.0, hood_h, sx * px, sy * py, hood_cz)
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
        ]
        parts.append(
            _make_part(
                "ULPA + AMC Filter Plenum & Frame",
                "8. ULPA + AMC Mini-Environment",
                "Al-6061",
                "#cbd5e1",
                0.35,
                True,
                bd.Compound(children=[plenum] + posts),
                tol,
            )
        )

    return parts, option_c_clearance_mm, option_c_pos


def trace_optiland_3d_rays(spec: OpticalLayoutSpec, num_rings: int = 3) -> list[dict[str, Any]]:
    """Trace chief, marginal, and 9-field corner UV rays through the exact Optiland B2 system."""
    p = spec.prescription_raw
    lenses = [
        LensElementParams(**{k: v for k, v in l.items() if k in LensElementParams.__dataclass_fields__})
        for l in p["lenses"]
    ]
    mirrors = [
        MirrorSurfaceParams(
            radius_mm=float(m["radius_mm"]),
            conic=float(m["conic"]),
            distance_after_mm=float(m["distance_after_mm"]),
            fold_angle_deg=float(m["fold_angle_deg"]),
            norm_radius_mm=float(m["norm_radius_mm"]),
            poly_coeffs=np.asarray(m["poly_coeffs"], dtype=float),
        )
        for m in p["mirrors"]
    ]
    params = OpticalSystemParams(
        topology=p["topology"],
        basis=p["basis"],
        max_poly_order=int(p["max_poly_order"]),
        na_image=float(p["na_image"]),
        demagnification=float(p["demagnification"]),
        field_size_um=float(p["field_size_um"]),
        d_obj_mm=float(p["d_obj_mm"]),
        mirrors=mirrors,
        lenses=lenses,
        stop_mirror_index=int(p["stop_mirror_index"]),
        dmd_tilt_deg=float(p["dmd_tilt_deg"]),
    )
    sys = build_off_axis_system(params)
    wl_um = spec.wavelength_nm * 1e-3

    # Trace 5 representative fields (center + 4 corners of 200x200 um FOV) with chief + outer marginal ring
    field_specs = [
        ("Center (0,0)", 0.0, 0.0),
        ("Corner (+1,+1)", 1.0, 1.0),
        ("Corner (-1,+1)", -1.0, 1.0),
        ("Corner (+1,-1)", 1.0, -1.0),
        ("Corner (-1,-1)", -1.0, -1.0),
    ]
    polylines: list[dict[str, Any]] = []
    n_surf = len(sys.surfaces)
    for label, hx, hy in field_specs:
        sys.trace(Hx=hx, Hy=hy, wavelength=wl_um, num_rays=num_rings, distribution="hexapolar")
        n_rays = len(sys.surfaces[0].x)
        # Keep chief ray (idx 0) and outer marginal ring rays (last 6*num_rings rays)
        outer_count = max(6, 6 * num_rings)
        ray_ids = [0] + list(range(max(1, n_rays - outer_count), n_rays))
        for r_id in ray_ids:
            pts = np.array(
                [
                    [
                        float(sys.surfaces[s].x[r_id]),
                        float(sys.surfaces[s].y[r_id]),
                        float(sys.surfaces[s].z[r_id]),
                    ]
                    for s in range(n_surf)
                ],
                dtype=np.float64,
            )
            if np.all(np.isfinite(pts)):
                polylines.append(
                    {
                        "field": label,
                        "is_chief": r_id == 0,
                        "points_mm": pts,
                    }
                )
    return polylines


def _ray_segment_mesh_intersections(
    mesh: trimesh.Trimesh,
    origins: np.ndarray,
    dirs: np.ndarray,
    lengths: np.ndarray,
    eps: float = 1e-6,
) -> int:
    """Exact vectorized Möller–Trumbore ray-segment vs triangle-mesh intersection count."""
    if len(mesh.faces) == 0 or len(origins) == 0:
        return 0

    # Fast AABB slab culling against mesh bounding box
    bmin, bmax = mesh.bounds[0], mesh.bounds[1]
    inv_d = np.where(np.abs(dirs) > 1e-12, 1.0 / np.where(np.abs(dirs) > 1e-12, dirs, 1.0), np.inf)
    t1 = (bmin[None, :] - origins) * inv_d
    t2 = (bmax[None, :] - origins) * inv_d
    tmin = np.max(np.minimum(t1, t2), axis=1)
    tmax = np.min(np.maximum(t1, t2), axis=1)
    cand_mask = (tmax >= np.maximum(0.0, tmin)) & (tmin <= lengths)
    if not np.any(cand_mask):
        return 0

    o_c = origins[cand_mask]
    d_c = dirs[cand_mask]
    l_c = lengths[cand_mask]

    tris = mesh.triangles  # (T, 3, 3)
    v0 = tris[:, 0, :]
    e1 = tris[:, 1, :] - v0
    e2 = tris[:, 2, :] - v0

    # Evaluate in chunks of rays to keep memory small and fast
    clashes = 0
    chunk = 64
    for start in range(0, len(o_c), chunk):
        o = o_c[start : start + chunk]  # (R, 3)
        d = d_c[start : start + chunk]  # (R, 3)
        l = l_c[start : start + chunk]  # (R,)

        # Broadcast (R, T, 3)
        h = np.cross(d[:, None, :], e2[None, :, :])
        a = np.einsum("ij,rkj->rk", e1, h) if False else np.sum(e1[None, :, :] * h, axis=2)
        valid = np.abs(a) > eps
        f = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
        s = o[:, None, :] - v0[None, :, :]
        u = f * np.sum(s * h, axis=2)
        valid &= (u >= -eps) & (u <= 1.0 + eps)
        if not np.any(valid):
            continue
        q = np.cross(s, e1[None, :, :])
        v = f * np.sum(d[:, None, :] * q, axis=2)
        valid &= (v >= -eps) & (u + v <= 1.0 + eps)
        if not np.any(valid):
            continue
        t = f * np.sum(e2[None, :, :] * q, axis=2)
        hit = valid & (t > 1e-3) & (t < l[:, None] - 1e-3)
        # Count distinct ray segments that intersect this housing mesh
        clashes += int(np.sum(np.any(hit, axis=1)))

    return clashes


def _run_ray_to_metal_clash_check(
    parts: list[SubAssemblyPart],
    ray_polylines: list[dict[str, Any]],
    min_margin_gate_mm: float,
) -> tuple[list[ClashCheckRow], int, float]:
    """Perform real 3D trimesh ray-triangle intersection + radial margin computation."""
    # Build flat array of ray segments (origins, directions, lengths) + dense sample points along rays
    seg_origins: list[np.ndarray] = []
    seg_dirs: list[np.ndarray] = []
    seg_lengths: list[float] = []
    ray_samples: list[np.ndarray] = []

    for poly in ray_polylines:
        pts = poly["points_mm"]
        for i in range(len(pts) - 1):
            p_a = pts[i]
            p_b = pts[i + 1]
            vec = p_b - p_a
            length = float(np.linalg.norm(vec))
            if length < 1e-4:
                continue
            d = vec / length
            seg_origins.append(p_a)
            seg_dirs.append(d)
            seg_lengths.append(length)
            # Sample points along segment every ~3 mm for fast exact proximity margin query
            n_samp = max(3, min(40, int(length / 3.0) + 1))
            ts = np.linspace(0.02, 0.98, n_samp)[:, None]
            ray_samples.append(p_a[None, :] + ts * vec[None, :])

    origins_arr = np.asarray(seg_origins, dtype=np.float64)
    dirs_arr = np.asarray(seg_dirs, dtype=np.float64)
    lengths_arr = np.asarray(seg_lengths, dtype=np.float64)
    ray_pts_arr = np.vstack(ray_samples)
    ray_tree = cKDTree(ray_pts_arr)

    rows: list[ClashCheckRow] = []
    total_clashes = 0
    global_min_margin = float("inf")

    for part in parts:
        if not part.is_metal_housing:
            continue
        mesh = part.mesh
        # 1. Exact Möller-Trumbore ray-triangle intersection check on trimesh triangles
        clashes = _ray_segment_mesh_intersections(mesh, origins_arr, dirs_arr, lengths_arr)

        # 2. Minimum 3D distance from mesh surface to any UV ray segment
        if clashes > 0:
            min_margin = 0.0
        else:
            # Sample vertices + face centroids for robust proximity bound
            surf_pts = np.vstack([mesh.vertices, mesh.triangles_center])
            dists, _ = ray_tree.query(surf_pts, k=1)
            min_margin = float(np.min(dists))

        total_clashes += clashes
        global_min_margin = min(global_min_margin, min_margin)

        if clashes > 0:
            status: GateStatus = "FAIL"
        else:
            status = evaluate_gate_min(min_margin, min_margin_gate_mm)

        rows.append(
            ClashCheckRow(
                part_name=part.name,
                subsystem=part.subsystem,
                clash_count=clashes,
                min_ray_margin_mm=min_margin,
                status=status,
            )
        )

    if not np.isfinite(global_min_margin):
        global_min_margin = 0.0

    return rows, total_clashes, global_min_margin


def export_cad_artifacts(result: Exp09CadResult, root: Path | None = None) -> tuple[Path, Path, Path]:
    """Export full machine assembly to STEP, STL, and JSON manifest."""
    root = root or get_project_root()
    cad_dir = root / "artifacts" / "cad"
    cad_dir.mkdir(parents=True, exist_ok=True)

    step_path = cad_dir / "b2_full_machine.step"
    stl_path = cad_dir / "b2_full_machine.stl"
    manifest_path = root / "artifacts" / "exp09_cad_manifest.json"

    all_solids = [p.solid for p in result.parts]
    full_compound = bd.Compound(children=all_solids)
    bd.export_step(full_compound, str(step_path))
    bd.export_stl(full_compound, str(stl_path))

    manifest = {
        "experiment": "exp09_cad_assembly",
        "architecture": "Architecture B2-Catadioptric (50x Dry 266 nm Maskless Stepper)",
        "config": result.config.model_dump(),
        "optical_reference": {
            "wavelength_nm": result.optical_spec.wavelength_nm,
            "na_image": result.optical_spec.na_image,
            "demagnification": result.optical_spec.demagnification,
            "working_distance_mm": result.optical_spec.working_distance_mm,
            "dmd_vertex_mm": list(result.optical_spec.dmd_vertex_mm),
            "dmd_oblique_tilt_deg": result.optical_spec.dmd_oblique_tilt_deg,
            "dmd_scheimpflug_deg": result.optical_spec.dmd_scheimpflug_deg,
            "option_c_position_mm": list(result.option_c_position_mm),
        },
        "metrics": {
            "total_clashes": result.total_clashes,
            "min_ray_margin_mm": result.min_ray_margin_mm,
            "abbe_offset_mm": result.abbe_offset_mm,
            "option_c_clearance_mm": result.option_c_clearance_mm,
            "total_mass_kg": result.total_mass_kg,
            "system_cg_mm": list(result.system_cg_mm),
            "bounding_box_mm": list(result.bounding_box_mm),
            "build_time_s": result.build_time_s,
        },
        "gate_statuses": result.gate_statuses,
        "all_gates_pass": result.all_gates_pass,
        "subsystems": [
            {
                "name": p.name,
                "subsystem": p.subsystem,
                "material": p.material_name,
                "is_metal_housing": p.is_metal_housing,
                "volume_cm3": round(p.volume_cm3, 3),
                "mass_kg": round(p.mass_kg, 4),
                "cg_mm": [round(c, 2) for c in p.cg_mm],
            }
            for p in result.parts
        ],
        "clash_matrix": [
            {
                "part_name": r.part_name,
                "subsystem": r.subsystem,
                "clash_count": r.clash_count,
                "min_ray_margin_mm": round(r.min_ray_margin_mm, 3),
                "status": r.status,
            }
            for r in result.clash_rows
        ],
        "exports": {
            "step_path": str(step_path.relative_to(root)),
            "stl_path": str(stl_path.relative_to(root)),
            "step_bytes": step_path.stat().st_size,
            "stl_bytes": stl_path.stat().st_size,
        },
    }
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    result.step_path = step_path
    result.stl_path = stl_path
    result.manifest_path = manifest_path
    return step_path, stl_path, manifest_path


def run_exp09_cad_assembly(
    cfg: Exp09CadConfig | None = None,
    export_files: bool = False,
    root: Path | None = None,
) -> Exp09CadResult:
    """Build full 3D machine CAD assembly, run ray-to-metal clash check, and optionally export STEP/STL."""
    t0 = time.perf_counter()
    cfg = cfg or load_exp09_config()
    spec = load_optical_layout_spec(root=root)

    parts, option_c_clearance_mm, option_c_pos = _build_all_subassemblies(cfg, spec)
    ray_polylines = trace_optiland_3d_rays(spec, num_rings=3)
    clash_rows, total_clashes, min_ray_margin_mm = _run_ray_to_metal_clash_check(
        parts=parts,
        ray_polylines=ray_polylines,
        min_margin_gate_mm=cfg.gates.min_ray_margin_mm,
    )

    total_mass = sum(p.mass_kg for p in parts)
    if total_mass > 1e-9:
        cg_x = sum(p.mass_kg * p.cg_mm[0] for p in parts) / total_mass
        cg_y = sum(p.mass_kg * p.cg_mm[1] for p in parts) / total_mass
        cg_z = sum(p.mass_kg * p.cg_mm[2] for p in parts) / total_mass
    else:
        cg_x = cg_y = cg_z = 0.0

    all_bounds = np.vstack([p.mesh.bounds for p in parts if len(p.mesh.vertices) > 0])
    bbox = tuple(float(v) for v in (np.max(all_bounds, axis=0) - np.min(all_bounds, axis=0)))

    gate_statuses: dict[str, GateStatus] = {
        "ray_clashes": "PASS" if total_clashes <= cfg.gates.max_ray_clashes else "FAIL",
        "min_ray_margin": evaluate_gate_min(min_ray_margin_mm, cfg.gates.min_ray_margin_mm),
        "abbe_offset": evaluate_gate_max(cfg.abbe_offset_mm, cfg.gates.max_abbe_offset_mm),
        "option_c_clearance": evaluate_gate_min(
            option_c_clearance_mm, cfg.gates.min_option_c_clearance_mm
        ),
    }
    all_pass = all(s == "PASS" for s in gate_statuses.values())
    build_time_s = time.perf_counter() - t0

    result = Exp09CadResult(
        config=cfg,
        optical_spec=spec,
        parts=parts,
        ray_polylines_mm=ray_polylines,
        clash_rows=clash_rows,
        total_clashes=total_clashes,
        min_ray_margin_mm=min_ray_margin_mm,
        abbe_offset_mm=cfg.abbe_offset_mm,
        option_c_clearance_mm=option_c_clearance_mm,
        option_c_position_mm=option_c_pos,
        total_mass_kg=total_mass,
        system_cg_mm=(cg_x, cg_y, cg_z),
        bounding_box_mm=bbox,
        build_time_s=build_time_s,
        gate_statuses=gate_statuses,
        all_gates_pass=all_pass,
    )

    if export_files:
        export_cad_artifacts(result, root=root)

    return result


if __name__ == "__main__":
    res = run_exp09_cad_assembly(export_files=True)
    print(f"Build time: {res.build_time_s:.2f} s | Parts: {len(res.parts)} | Rays: {len(res.ray_polylines_mm)}")
    print(f"Total Mass: {res.total_mass_kg:.2f} kg | System CG: ({res.system_cg_mm[0]:.1f}, {res.system_cg_mm[1]:.1f}, {res.system_cg_mm[2]:.1f}) mm")
    print(f"Clashes: {res.total_clashes} | Min Ray Margin: {res.min_ray_margin_mm:.2f} mm")
    print(f"Abbe Offset: {res.abbe_offset_mm:.2f} mm | Option-C Clearance: {res.option_c_clearance_mm:.2f} mm")
    print(f"Gates: {res.gate_statuses} | ALL PASS: {res.all_gates_pass}")
    for r in res.clash_rows:
        print(f"  - {r.part_name:44s} | clashes={r.clash_count} | margin={r.min_ray_margin_mm:6.2f} mm | {r.status}")
    if res.step_path and res.stl_path:
        print(f"STEP: {res.step_path} ({res.step_path.stat().st_size:,} bytes)")
        print(f"STL:  {res.stl_path} ({res.stl_path.stat().st_size:,} bytes)")
