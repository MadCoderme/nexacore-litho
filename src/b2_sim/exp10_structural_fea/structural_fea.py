"""Experiment 10: 3D Structural Gravity, Modal & Random Vibration FEA (scikit-fem).

Implements:
1. Analytical 3D cantilever beam benchmark (scikit-fem vs. Euler-Bernoulli static & modal).
2. Parametric multi-region 3D hexahedral FEM of the B2-Catadioptric machine frame
   (Granite Base, Gantry Columns, Optical Bridge, Lens Barrel, Option-C Cantilever,
   M2 Mount Pedestal, Wafer Stage Chuck, and Upper DMD Tower), anchored dynamically
   to artifacts/b2_machine_master_spec.json.
3. Static 1g gravity sag with 4 corner pneumatic isolator springs and exact 6-DOF
   rigid-body deflection extraction at all 6 optical stations.
4. Generalized 3D modal eigenvalue analysis (K phi = omega^2 M phi) separating
   ~2 Hz isolator rigid-body modes from elastic structural resonances (f1 > 120 Hz).
5. Random vibration PSD propagation (VC-C / VC-A / Noisy floor + 2nd-order isolator
   transmissibility + ULPA fan acoustic force PSD) to relative Wafer-to-Optics RMS
   displacement (< 10.0 nm gate).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.sparse as sp
from pydantic import BaseModel, Field
from scipy.sparse.linalg import eigsh, spsolve
import skfem as fem
from skfem.helpers import ddot, dot, sym_grad, trace

from b2_sim.common.config import get_project_root, load_yaml_config
from b2_sim.common.materials import get_material
from b2_sim.common.plotting import GateStatus, evaluate_gate_max, evaluate_gate_min

G_ACCEL = 9.80665  # m/s^2

STATION_NAMES = (
    "L1_L4_Barrel",
    "M1",
    "M2",
    "DMD",
    "Wafer",
    "OptionC_Pod",
)

REGION_NAMES = {
    0: "Granite_Base",
    1: "Gantry_Columns",
    2: "Optical_Bridge",
    3: "Lens_Barrel",
    4: "OptionC_Cantilever",
    5: "M2_Mount_Arm",
    6: "Wafer_Stage_Chuck",
    7: "DMD_Tower",
}

# Lumped non-structural optical/mechatronic masses (kg) attached at each station
STATION_LUMPED_MASS_KG = {
    "L1_L4_Barrel": 1.2,
    "M1": 0.8,
    "M2": 0.9,
    "DMD": 4.5,
    "Wafer": 3.5,
    "OptionC_Pod": 0.8,
}

# Floor vibration criteria: 1/3-octave band RMS velocity (m/s)
FLOOR_VC_VELOCITY_MPS = {
    "Quiet Lab VC-C": 12.5e-6,
    "Standard Lab VC-A": 50.0e-6,
    "Noisy Industrial": 200.0e-6,
}


class Exp10StructuralConfig(BaseModel):
    mesh_fidelity: Literal["Fast Interactive", "Fine Verification"] = "Fast Interactive"
    gantry_material: Literal["Invar-36", "Steel-304", "Al-6061"] = "Invar-36"
    column_thickness_mm: float = Field(default=40.0, ge=15.0, le=60.0)
    bridge_thickness_mm: float = Field(default=40.0, ge=20.0, le=60.0)
    base_thickness_mm: float = Field(default=120.0, ge=80.0, le=200.0)
    isolator_cutoff_hz: float = Field(default=2.0, ge=1.0, le=10.0)
    isolator_damping: float = Field(default=0.15, ge=0.05, le=0.50)
    bypass_isolators: bool = False
    floor_class: Literal["Quiet Lab VC-C", "Standard Lab VC-A", "Noisy Industrial"] = "Standard Lab VC-A"
    ulpa_fan_on: bool = True
    ulpa_fan_force_rms_n: float = Field(default=0.15, ge=0.0, le=1.0)
    structural_damping: float = Field(default=0.015, ge=0.005, le=0.05)
    num_modes: int = Field(default=12, ge=8, le=18)
    selected_mode_idx: int = Field(default=1, ge=1, le=6)
    deform_exaggeration: float = Field(default=5000.0, ge=100.0, le=500000.0)


def load_exp10_config(path: Path | None = None) -> Exp10StructuralConfig:
    cfg_path = path or (get_project_root() / "configs" / "exp10_structural_fea.yaml")
    if cfg_path.exists():
        return Exp10StructuralConfig(**load_yaml_config(cfg_path))
    return Exp10StructuralConfig()


def load_optical_stations_m(spec_path: Path | None = None) -> dict[str, np.ndarray]:
    """Load exact 3D optical station coordinates (meters) from b2_machine_master_spec.json."""
    path = spec_path or (get_project_root() / "artifacts" / "b2_machine_master_spec.json")
    with path.open("r", encoding="utf-8") as f:
        spec = json.load(f)

    opt = spec["optical_column_3d"]
    wafer_mm = np.array(opt["wafer_plane"]["vertex_xyz_mm"], dtype=float)

    lenses = opt["lenses"]
    l1_front_mm = np.array(lenses[0]["front_surface"]["vertex_xyz_mm"], dtype=float)
    l4_back_mm = np.array(lenses[-1]["back_surface"]["vertex_xyz_mm"], dtype=float)
    barrel_mm = 0.5 * (l1_front_mm + l4_back_mm)

    mirrors = {m["name"]: np.array(m["vertex_xyz_mm"], dtype=float) for m in opt["mirrors"]}
    dmd_mm = np.array(opt["dmd_plane"]["vertex_xyz_mm"], dtype=float)
    optc_mm = np.array(spec["option_c_metrology_bridge"]["sensor_offset_xyz_mm"], dtype=float)

    return {
        "L1_L4_Barrel": barrel_mm * 1e-3,
        "M1": mirrors["M1"] * 1e-3,
        "M2": mirrors["M2"] * 1e-3,
        "DMD": dmd_mm * 1e-3,
        "Wafer": wafer_mm * 1e-3,
        "OptionC_Pod": optc_mm * 1e-3,
    }


@dataclass
class CantileverBenchmarkResult:
    length_m: float
    width_m: float
    height_m: float
    tip_load_n: float
    dof_count: int
    tip_deflection_fem_um: float
    tip_deflection_analytical_um: float
    tip_deflection_err_pct: float
    f1_fem_hz: float
    f1_analytical_hz: float
    f1_err_pct: float
    passed: bool
    solve_time_s: float


def run_cantilever_beam_benchmark(
    length_m: float = 0.30,
    width_m: float = 0.025,
    height_m: float = 0.025,
    tip_load_n: float = -100.0,
    material_name: str = "Steel-304",
) -> CantileverBenchmarkResult:
    """Analytical 3D FEM verification: cantilevered Steel-304 beam vs. Euler-Bernoulli."""
    t0 = time.perf_counter()
    mat = get_material(material_name)
    lam = mat.lame_lambda_pa
    mu = mat.lame_mu_pa
    rho = mat.density_kg_m3
    E = mat.youngs_modulus_pa

    mesh = fem.MeshHex.init_tensor(
        np.linspace(0.0, length_m, 9),
        np.linspace(0.0, width_m, 2),
        np.linspace(0.0, height_m, 2),
    )
    elem = fem.ElementVector(fem.ElementHex2())
    basis = fem.Basis(mesh, elem)

    @fem.BilinearForm
    def stiffness_form(u, v, w):
        eu, ev = sym_grad(u), sym_grad(v)
        return lam * trace(eu) * trace(ev) + 2.0 * mu * ddot(eu, ev)

    @fem.BilinearForm
    def mass_form(u, v, w):
        return rho * dot(u, v)

    K = fem.asm(stiffness_form, basis)
    M = fem.asm(mass_form, basis)

    fixed_dofs = basis.get_dofs(lambda x: x[0] < 1e-9).flatten()
    free_dofs = basis.complement_dofs(fixed_dofs)

    # Apply uniform shear traction over x = L end face
    area = width_m * height_m
    traction_z = tip_load_n / area
    tip_facets = mesh.facets_satisfying(lambda x: x[0] > length_m - 1e-9)
    fbasis = fem.FacetBasis(mesh, elem, facets=tip_facets)

    @fem.LinearForm
    def tip_load_form(v, w):
        return traction_z * v[2]

    f = fem.asm(tip_load_form, fbasis)

    u = np.zeros(basis.N)
    u[free_dofs] = spsolve(K[free_dofs][:, free_dofs], f[free_dofs])
    tip_z_dofs = basis.get_dofs(lambda x: x[0] > length_m - 1e-9).nodal["u^3"]
    delta_fem = float(np.mean(u[tip_z_dofs]))

    # Euler-Bernoulli analytical static deflection
    I_area = width_m * (height_m**3) / 12.0
    delta_eb = tip_load_n * (length_m**3) / (3.0 * E * I_area)

    # 1st bending eigenfrequency
    eigvals, _ = eigsh(K[free_dofs][:, free_dofs], k=4, M=M[free_dofs][:, free_dofs], sigma=0.0, which="LM")
    f1_fem = float(np.sqrt(max(float(eigvals[0]), 0.0)) / (2.0 * np.pi))
    f1_eb = float((1.8751040687**2) / (2.0 * np.pi * (length_m**2)) * np.sqrt(E * I_area / (rho * area)))

    disp_err_pct = abs(delta_fem - delta_eb) / abs(delta_eb) * 100.0
    freq_err_pct = abs(f1_fem - f1_eb) / f1_eb * 100.0

    return CantileverBenchmarkResult(
        length_m=length_m,
        width_m=width_m,
        height_m=height_m,
        tip_load_n=tip_load_n,
        dof_count=int(basis.N),
        tip_deflection_fem_um=delta_fem * 1e6,
        tip_deflection_analytical_um=delta_eb * 1e6,
        tip_deflection_err_pct=disp_err_pct,
        f1_fem_hz=f1_fem,
        f1_analytical_hz=f1_eb,
        f1_err_pct=freq_err_pct,
        passed=(disp_err_pct < 5.0 and freq_err_pct < 5.0),
        solve_time_s=time.perf_counter() - t0,
    )


@dataclass
class StructuralMeshData:
    mesh: fem.MeshHex
    region_ids: np.ndarray  # (n_elem,) int region code
    boundary_triangles: np.ndarray  # (n_tri, 3) int vertex indices into mesh.p.T
    stations_m: dict[str, np.ndarray]
    station_nodes: dict[str, np.ndarray]
    base_bottom_corner_nodes: np.ndarray
    base_nodes: np.ndarray
    ulpa_nodes: np.ndarray


def _unique_sorted(vals: list[float], tol: float = 1e-4) -> np.ndarray:
    arr = np.sort(np.array(vals, dtype=float))
    out = [arr[0]]
    for v in arr[1:]:
        if v - out[-1] > tol:
            out.append(v)
    return np.array(out, dtype=float)


def _refine_grid(coords: np.ndarray, max_step: float) -> np.ndarray:
    pts = [coords[0]]
    for a, b in zip(coords[:-1], coords[1:]):
        span = b - a
        n_sub = max(1, int(np.ceil(span / max_step)))
        pts.extend(np.linspace(a, b, n_sub + 1)[1:].tolist())
    return np.array(pts, dtype=float)


def build_b2_structural_mesh(
    cfg: Exp10StructuralConfig,
    stations_m: dict[str, np.ndarray],
) -> StructuralMeshData:
    """Build a conforming multi-region 3D hexahedral mesh of the B2 structural frame."""
    col_t = cfg.column_thickness_mm * 1e-3
    bridge_t = cfg.bridge_thickness_mm * 1e-3
    base_t = cfg.base_thickness_mm * 1e-3

    # Key physical coordinates anchored to master spec
    z_base_top = -0.200
    z_base_bot = z_base_top - base_t
    z_wafer = float(stations_m["Wafer"][2])  # 0.000 m
    z_barrel_bot = 0.0125  # WD = 12.46 mm
    z_bridge_bot = 0.060  # below M1 (68.41 mm)
    z_bridge_top = z_bridge_bot + bridge_t
    z_dmd = float(stations_m["DMD"][2])  # ~0.399 m
    z_dmd_bot = z_dmd - 0.020
    z_dmd_top = z_dmd + 0.020
    z_m2_top = float(stations_m["M2"][2]) + 0.012  # ~-0.130 m

    y_m2 = float(stations_m["M2"][1])  # +0.0352 m
    y_optc = float(stations_m["OptionC_Pod"][1])  # +0.0350 m

    # X breakpoints (symmetry about X = 0)
    x_col_in = 0.200
    x_col_out = x_col_in + col_t
    x_tower_in = 0.120
    x_tower_out = x_tower_in + col_t
    xs_raw = [
        -0.400, -x_col_out, -x_col_in, -x_tower_out, -x_tower_in,
        -0.080, -0.030, 0.030, 0.080,
        x_tower_in, x_tower_out, x_col_in, x_col_out, 0.400,
    ]
    ys_raw = [
        -0.325, -0.100, -0.030, 0.018, 0.030, 0.075, 0.120, 0.325,
    ]
    zs_raw = [
        z_base_bot, z_base_top, z_m2_top, -0.040, z_wafer,
        z_barrel_bot, z_bridge_bot, z_bridge_top, z_dmd_bot, z_dmd_top,
    ]

    xs = _unique_sorted(xs_raw)
    ys = _unique_sorted(ys_raw)
    zs = _unique_sorted(zs_raw)

    if cfg.mesh_fidelity == "Fine Verification":
        xs = _refine_grid(xs, 0.065)
        ys = _refine_grid(ys, 0.065)
        zs = _refine_grid(zs, 0.055)
    else:
        xs = _refine_grid(xs, 0.130)
        ys = _refine_grid(ys, 0.120)
        zs = _refine_grid(zs, 0.105)

    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])
    zc = 0.5 * (zs[:-1] + zs[1:])

    # Evaluate region membership for each voxel (i, j, k)
    X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")
    reg = np.full((nx, ny, nz), -1, dtype=np.int32)

    # 0: Granite Base (full 800 x 650 x base_t)
    mask_base = (Z >= z_base_bot) & (Z <= z_base_top)
    reg[mask_base] = 0

    # 6: Wafer Stage & Piezo Chuck pedestal (sits on granite base up to z_wafer)
    mask_stage_lower = (
        (np.abs(X) <= 0.080) & (Y >= -0.100) & (Y <= 0.018)
        & (Z >= z_base_top) & (Z <= z_wafer)
    )
    mask_stage_platen = (
        (np.abs(X) <= 0.080) & (Y >= -0.100) & (Y <= 0.030)
        & (Z >= -0.040) & (Z <= z_wafer)
    )
    reg[mask_stage_lower | mask_stage_platen] = 6

    # 5: M2 Mount Pedestal Arm (sits on granite base behind wafer stage up to M2)
    mask_m2 = (
        (np.abs(X) <= 0.030) & (Y >= 0.030) & (Y <= 0.120)
        & (Z >= z_base_top) & (Z <= z_m2_top)
    )
    reg[mask_m2] = 5

    # 1: Left & Right Gantry Columns (from granite base top to bridge top)
    mask_cols = (
        (((X >= -x_col_out) & (X <= -x_col_in)) | ((X >= x_col_in) & (X <= x_col_out)))
        & (Y >= -0.100) & (Y <= 0.120)
        & (Z >= z_base_top) & (Z <= z_bridge_top)
    )
    reg[mask_cols] = 1

    # 2: Optical Metrology Bridge (spans left to right columns, hosts M1)
    mask_bridge = (
        (X >= -x_col_out) & (X <= x_col_out)
        & (Y >= -0.100) & (Y <= 0.120)
        & (Z >= z_bridge_bot) & (Z <= z_bridge_top)
    )
    reg[mask_bridge] = 2

    # 3: L1-L4 Lens Barrel Housing (hangs below Optical Bridge down to WD = 12.5 mm)
    mask_barrel = (
        (np.abs(X) <= 0.030) & (Y >= -0.030) & (Y <= 0.030)
        & (Z >= z_barrel_bot) & (Z <= z_bridge_bot)
    )
    reg[mask_barrel] = 3

    # 4: Option-C Off-Axis Metrology Pod Cantilever (hangs from bridge at Y = +35..75 mm)
    mask_optc = (
        (np.abs(X) <= 0.030) & (Y >= 0.030) & (Y <= 0.075)
        & (Z >= z_barrel_bot) & (Z <= z_bridge_bot)
    )
    # Keep tiny air gap? In conforming mesh, barrel is Y<=0.030 and Option-C is Y>=0.030.
    # To avoid rigid sticking if desired, Option-C starts at Y=0.030 (adjacent face) or
    # stays strictly cantilevered from the bridge; here Y in [0.030, 0.075] directly hosts y_optc=0.035m.
    reg[mask_optc] = 4

    # 7: Upper DMD Illumination Tower (two stiff columns + top DMD deck bridge)
    mask_tower_cols = (
        (((X >= -x_tower_out) & (X <= -x_tower_in)) | ((X >= x_tower_in) & (X <= x_tower_out)))
        & (Y >= 0.018) & (Y <= 0.120)
        & (Z >= z_bridge_top) & (Z <= z_dmd_top)
    )
    mask_tower_deck = (
        (X >= -x_tower_out) & (X <= x_tower_out)
        & (Y >= 0.018) & (Y <= 0.120)
        & (Z >= z_dmd_bot) & (Z <= z_dmd_top)
    )
    reg[mask_tower_cols | mask_tower_deck] = 7

    # Build compact node & hex connectivity arrays for active cells
    active_ijk = np.argwhere(reg >= 0)
    region_ids = reg[active_ijk[:, 0], active_ijk[:, 1], active_ijk[:, 2]]

    n_px, n_py, n_pz = len(xs), len(ys), len(zs)
    # Node global index in full grid: (i * n_py + j) * n_pz + k
    def gidx(i, j, k):
        return (i * n_py + j) * n_pz + k

    ai, aj, ak = active_ijk[:, 0], active_ijk[:, 1], active_ijk[:, 2]
    # scikit-fem MeshHex node ordering:
    # 0:(0,0,0), 1:(1,0,0), 2:(0,1,0), 3:(0,0,1), 4:(1,1,0), 5:(1,0,1), 6:(0,1,1), 7:(1,1,1)
    # Verify via MeshHex.init_tensor convention!
    t_full = np.vstack([
        gidx(ai,     aj,     ak),
        gidx(ai + 1, aj,     ak),
        gidx(ai,     aj + 1, ak),
        gidx(ai,     aj,     ak + 1),
        gidx(ai + 1, aj + 1, ak),
        gidx(ai + 1, aj,     ak + 1),
        gidx(ai,     aj + 1, ak + 1),
        gidx(ai + 1, aj + 1, ak + 1),
    ])  # shape (8, n_elem)

    used_nodes, inv = np.unique(t_full, return_inverse=True)
    t_compact = inv.reshape(8, -1)

    uk = used_nodes % n_pz
    uj = (used_nodes // n_pz) % n_py
    ui = used_nodes // (n_py * n_pz)
    p_compact = np.vstack([xs[ui], ys[uj], zs[uk]])  # shape (3, n_nodes)

    mesh = fem.MeshHex(p_compact, t_compact)

    # Extract exterior boundary quads -> triangles for 3D Plotly Mesh3d
    bfacets = mesh.boundary_facets()
    quads = mesh.facets[:, bfacets]  # shape (4, n_bfacets)
    # Each quad has vertices in cyclic order in skfem MeshHex facets: (0,1,2,3) -> (0,1,2) & (0,2,3)
    tri1 = quads[[0, 1, 2], :].T
    tri2 = quads[[0, 2, 3], :].T
    boundary_triangles = np.vstack([tri1, tri2]).astype(np.int32)

    # Map each optical station to its local patch of nodes within its host region
    station_region_map = {
        "L1_L4_Barrel": 3,
        "M1": 2,
        "M2": 5,
        "DMD": 7,
        "Wafer": 6,
        "OptionC_Pod": 4,
    }
    pts = p_compact.T  # (n_nodes, 3)
    station_nodes: dict[str, np.ndarray] = {}
    for sname, s_xyz in stations_m.items():
        r_id = station_region_map[sname]
        reg_elems = np.where(region_ids == r_id)[0]
        cand_nodes = np.unique(t_compact[:, reg_elems])
        dists = np.linalg.norm(pts[cand_nodes] - s_xyz[None, :], axis=1)
        # Take nodes within 55 mm or at least nearest 8 nodes in that region
        near = cand_nodes[dists <= 0.055]
        if len(near) < 8:
            order = np.argsort(dists)
            near = cand_nodes[order[: min(12, len(cand_nodes))]]
        station_nodes[sname] = near

    # Identify 4 corner isolator support patches on bottom of Granite Base
    bot_mask = pts[:, 2] <= (z_base_bot + 1e-4)
    corner_mask = bot_mask & (np.abs(pts[:, 0]) >= 0.25) & (np.abs(pts[:, 1]) >= 0.18)
    base_bottom_corner_nodes = np.where(corner_mask)[0]
    if len(base_bottom_corner_nodes) < 4:
        base_bottom_corner_nodes = np.where(bot_mask)[0]

    base_elems = np.where(region_ids == 0)[0]
    base_nodes = np.unique(t_compact[:, base_elems])

    # ULPA fan acoustic excitation nodes on upper DMD tower & optical bridge
    ulpa_elems = np.where((region_ids == 2) | (region_ids == 7))[0]
    ulpa_nodes = np.unique(t_compact[:, ulpa_elems])

    return StructuralMeshData(
        mesh=mesh,
        region_ids=region_ids,
        boundary_triangles=boundary_triangles,
        stations_m=stations_m,
        station_nodes=station_nodes,
        base_bottom_corner_nodes=base_bottom_corner_nodes,
        base_nodes=base_nodes,
        ulpa_nodes=ulpa_nodes,
    )


def _extract_6dof_patch(
    coords: np.ndarray,
    disp_xyz: np.ndarray,
    center_xyz: np.ndarray,
) -> dict[str, float]:
    """Fit linearized 6-DOF rigid-body motion u_i = t + theta x (r_i - r_0) via least squares."""
    dr = coords - center_xyz[None, :]  # (N, 3)
    n = len(coords)
    # Build 3N x 6 design matrix A for [tx, ty, tz, rx, ry, rz]
    # theta x dr = [ry*dz - rz*dy, rz*dx - rx*dz, rx*dy - ry*dx]
    A = np.zeros((3 * n, 6), dtype=float)
    b = disp_xyz.reshape(-1)
    # X rows
    A[0::3, 0] = 1.0
    A[0::3, 4] = dr[:, 2]
    A[0::3, 5] = -dr[:, 1]
    # Y rows
    A[1::3, 1] = 1.0
    A[1::3, 3] = -dr[:, 2]
    A[1::3, 5] = dr[:, 0]
    # Z rows
    A[2::3, 2] = 1.0
    A[2::3, 3] = dr[:, 1]
    A[2::3, 4] = -dr[:, 0]

    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return {
        "dx_nm": float(sol[0] * 1e9),
        "dy_nm": float(sol[1] * 1e9),
        "dz_nm": float(sol[2] * 1e9),
        "rx_urad": float(sol[3] * 1e6),
        "ry_urad": float(sol[4] * 1e6),
        "rz_urad": float(sol[5] * 1e6),
    }


@dataclass
class ModeInfo:
    mode_number: int
    frequency_hz: float
    is_elastic: bool
    elastic_index: int  # 0 for rigid-body, 1..N for elastic modes
    modal_disp_xyz: np.ndarray  # (n_nodes, 3) normalized for visualization


@dataclass
class Exp10StructuralResult:
    cfg: Exp10StructuralConfig
    node_coords_m: np.ndarray  # (n_nodes, 3)
    boundary_triangles: np.ndarray  # (n_tri, 3)
    dof_count: int
    element_count: int
    total_mass_kg: float
    structural_mass_kg: float
    lumped_mass_kg: float
    isolator_static_sag_mm: float
    gravity_disp_xyz_m: np.ndarray  # (n_nodes, 3) elastic sag relative to base datum
    gravity_6dof: dict[str, dict[str, float]]
    max_gravity_tilt_urad: float
    modes: list[ModeInfo]
    f1_elastic_hz: float
    freq_hz: np.ndarray
    floor_psd_nm2_hz: np.ndarray
    isolator_tf_mag: np.ndarray
    output_psd_nm2_hz: np.ndarray
    floor_contrib_psd_nm2_hz: np.ndarray
    fan_contrib_psd_nm2_hz: np.ndarray
    cumulative_rms_nm: np.ndarray
    rms_vibration_nm: float
    rms_floor_nm: float
    rms_fan_nm: float
    gate_statuses: dict[str, GateStatus]
    all_gates_pass: bool
    solve_time_s: float
    stations_m: dict[str, np.ndarray] = field(default_factory=dict)


def run_structural_fea(
    cfg: Exp10StructuralConfig | None = None,
    spec_path: Path | None = None,
) -> Exp10StructuralResult:
    """Run full 3D gravity sag, modal eigenanalysis, and random vibration PSD FEA."""
    t0 = time.perf_counter()
    cfg = cfg or load_exp10_config()
    stations_m = load_optical_stations_m(spec_path)
    mdata = build_b2_structural_mesh(cfg, stations_m)
    mesh = mdata.mesh
    n_nodes = mesh.p.shape[1]
    n_elem = mesh.t.shape[1]

    # Assign region-by-region materials from common/materials.py
    mat_granite = get_material("Granite")
    mat_gantry = get_material(cfg.gantry_material)
    mat_invar = get_material("Invar-36")
    mat_steel = get_material("Steel-304")

    region_mat_map = {
        0: mat_granite,  # Granite_Base
        1: mat_gantry,   # Gantry_Columns
        2: mat_gantry,   # Optical_Bridge
        3: mat_invar,    # Lens_Barrel
        4: mat_invar,    # OptionC_Cantilever
        5: mat_invar,    # M2_Mount_Arm
        6: mat_steel,    # Wafer_Stage_Chuck
        7: mat_gantry,   # DMD_Tower
    }

    lam_e = np.empty(n_elem, dtype=float)
    mu_e = np.empty(n_elem, dtype=float)
    rho_e = np.empty(n_elem, dtype=float)
    for rid, mat in region_mat_map.items():
        mask = mdata.region_ids == rid
        lam_e[mask] = mat.lame_lambda_pa
        mu_e[mask] = mat.lame_mu_pa
        rho_e[mask] = mat.density_kg_m3

    elem = fem.ElementVector(fem.ElementHex1())
    basis = fem.Basis(mesh, elem)
    basis0 = basis.with_element(fem.ElementHex0())

    lam_field = basis0.interpolate(lam_e)
    mu_field = basis0.interpolate(mu_e)
    rho_field = basis0.interpolate(rho_e)

    @fem.BilinearForm
    def stiffness_form(u, v, w):
        eu, ev = sym_grad(u), sym_grad(v)
        return w["lam"] * trace(eu) * trace(ev) + 2.0 * w["mu"] * ddot(eu, ev)

    @fem.BilinearForm
    def mass_form(u, v, w):
        return w["rho"] * dot(u, v)

    @fem.LinearForm
    def gravity_form(v, w):
        return -w["rho"] * G_ACCEL * v[2]

    K = fem.asm(stiffness_form, basis, lam=lam_field, mu=mu_field).tocsc()
    M = fem.asm(mass_form, basis, rho=rho_field).tocsc()
    f_grav = fem.asm(gravity_form, basis, rho=rho_field)

    # Compute structural mass from consistent mass matrix M (rigid-body Z translation)
    z_dofs_all = basis.nodal_dofs[2, :]
    x_dofs_all = basis.nodal_dofs[0, :]
    y_dofs_all = basis.nodal_dofs[1, :]
    rz_unit = np.zeros(basis.N, dtype=float)
    rz_unit[z_dofs_all] = 1.0
    structural_mass_kg = float(rz_unit @ (M @ rz_unit))

    # Add lumped masses & gravity forces at all 6 optical stations
    lumped_diag = np.zeros(basis.N, dtype=float)
    lumped_mass_total = 0.0
    for sname, m_kg in STATION_LUMPED_MASS_KG.items():
        nodes = mdata.station_nodes[sname]
        m_per_node = m_kg / len(nodes)
        lumped_mass_total += m_kg
        for axis in range(3):
            dofs = basis.nodal_dofs[axis, nodes]
            lumped_diag[dofs] += m_per_node
        f_grav[basis.nodal_dofs[2, nodes]] -= m_per_node * G_ACCEL

    M = (M + sp.diags(lumped_diag, format="csc")).tocsc()
    total_mass_kg = structural_mass_kg + lumped_mass_total

    # Apply 4 corner pneumatic-isolator springs (or rigid floor bolts if bypassed)
    c_nodes = mdata.base_bottom_corner_nodes
    n_c = len(c_nodes)
    k_diag = np.zeros(basis.N, dtype=float)
    if cfg.bypass_isolators:
        # Rigidly bolted to floor: high spring stiffness (effectively clamped)
        k_z_tot = 1e11
        k_xy_tot = 1e11
    else:
        omega_iso = 2.0 * np.pi * cfg.isolator_cutoff_hz
        k_z_tot = total_mass_kg * (omega_iso**2)
        k_xy_tot = 0.5 * k_z_tot

    k_diag[basis.nodal_dofs[0, c_nodes]] += k_xy_tot / n_c
    k_diag[basis.nodal_dofs[1, c_nodes]] += k_xy_tot / n_c
    k_diag[basis.nodal_dofs[2, c_nodes]] += k_z_tot / n_c
    K_sys = (K + sp.diags(k_diag, format="csc")).tocsc()

    # 1. Static 1g Gravity Sag Solve
    u_grav = spsolve(K_sys, f_grav)
    u_grav_xyz = np.column_stack([
        u_grav[x_dofs_all],
        u_grav[y_dofs_all],
        u_grav[z_dofs_all],
    ])

    # Pneumatic isolator static compression (rigid-body sink of Granite Base)
    pts = mesh.p.T  # (n_nodes, 3)
    base_center = np.mean(pts[mdata.base_nodes], axis=0)
    base_z_sink_m = float(np.mean(u_grav_xyz[mdata.base_nodes, 2]))
    isolator_static_sag_mm = abs(base_z_sink_m) * 1e3

    # Subtract granite-base 6-DOF rigid-body motion (self-leveling pneumatic air valves)
    base_6dof = _extract_6dof_patch(pts[mdata.base_nodes], u_grav_xyz[mdata.base_nodes], base_center)
    t_base = np.array([base_6dof["dx_nm"], base_6dof["dy_nm"], base_6dof["dz_nm"]]) * 1e-9
    theta_base = np.array([base_6dof["rx_urad"], base_6dof["ry_urad"], base_6dof["rz_urad"]]) * 1e-6
    dr_all = pts - base_center[None, :]
    u_base_rb = t_base[None, :] + np.cross(theta_base[None, :], dr_all)
    u_grav_elastic_xyz = u_grav_xyz - u_base_rb

    gravity_6dof: dict[str, dict[str, float]] = {}
    for sname in STATION_NAMES:
        snodes = mdata.station_nodes[sname]
        gravity_6dof[sname] = _extract_6dof_patch(
            pts[snodes],
            u_grav_elastic_xyz[snodes],
            stations_m[sname],
        )

    max_gravity_tilt_urad = max(
        float(np.hypot(d["rx_urad"], d["ry_urad"]))
        for d in gravity_6dof.values()
    )

    # 2. 3D Modal Eigenvalue Analysis: K_sys phi = omega^2 M phi
    k_modes = min(cfg.num_modes, basis.N - 2)
    eigvals, eigvecs = eigsh(K_sys, k=k_modes, M=M, sigma=1.0, which="LM")
    order = np.argsort(eigvals)
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    freqs_hz = np.sqrt(eigvals) / (2.0 * np.pi)

    # Mass-normalize eigenvectors: phi^T M phi = 1
    for i in range(k_modes):
        mnorm = float(np.sqrt(max(eigvecs[:, i] @ (M @ eigvecs[:, i]), 1e-30)))
        eigvecs[:, i] /= mnorm

    # Classify rigid-body isolator modes vs elastic structural modes
    freq_cutoff = 15.0 if cfg.bypass_isolators else max(25.0, 4.5 * cfg.isolator_cutoff_hz)
    modes: list[ModeInfo] = []
    elastic_indices: list[int] = []
    e_counter = 0
    for i in range(k_modes):
        phi_xyz = np.column_stack([
            eigvecs[x_dofs_all, i],
            eigvecs[y_dofs_all, i],
            eigvecs[z_dofs_all, i],
        ])
        is_elastic = bool(freqs_hz[i] > freq_cutoff)
        if is_elastic:
            e_counter += 1
            elastic_indices.append(i)
        max_amp = float(np.max(np.linalg.norm(phi_xyz, axis=1)))
        norm_xyz = phi_xyz / max(max_amp, 1e-12)
        modes.append(
            ModeInfo(
                mode_number=i + 1,
                frequency_hz=float(freqs_hz[i]),
                is_elastic=is_elastic,
                elastic_index=e_counter if is_elastic else 0,
                modal_disp_xyz=norm_xyz,
            )
        )

    f1_elastic_hz = float(freqs_hz[elastic_indices[0]]) if elastic_indices else float(freqs_hz[-1])

    # 3. Random Vibration PSD Propagation (1 - 500 Hz)
    freq_hz = np.geomspace(1.0, 500.0, 500)
    omega_grid = 2.0 * np.pi * freq_hz

    v_rms = FLOOR_VC_VELOCITY_MPS[cfg.floor_class]
    # 1/3-octave band velocity PSD -> acceleration PSD with realistic lab roll-off
    # High-freq roll-off above 100 Hz, low-freq roll-off below 4 Hz
    shape_env = (1.0 / (1.0 + (4.0 / freq_hz) ** 2)) * (1.0 / (1.0 + (freq_hz / 120.0) ** 2))
    S_v_floor = (v_rms**2) / (0.2316 * freq_hz) * shape_env  # (m/s)^2 / Hz
    S_u_floor_m2_hz = S_v_floor / (omega_grid**2)
    S_a_floor = (omega_grid**2) * S_v_floor  # (m/s^2)^2 / Hz

    # 2nd-order pneumatic isolator transmissibility
    if cfg.bypass_isolators:
        T_iso_sq = np.ones_like(freq_hz)
    else:
        r = freq_hz / cfg.isolator_cutoff_hz
        z_iso = cfg.isolator_damping
        T_iso_sq = (1.0 + (2.0 * z_iso * r) ** 2) / ((1.0 - r**2) ** 2 + (2.0 * z_iso * r) ** 2)
    S_a_base = T_iso_sq * S_a_floor

    # Rigid-body influence vectors for X, Y, Z base acceleration
    r_vecs = []
    for axis_dofs in (x_dofs_all, y_dofs_all, z_dofs_all):
        rv = np.zeros(basis.N, dtype=float)
        rv[axis_dofs] = 1.0
        r_vecs.append(rv)

    # ULPA fan force distribution vector (applied to upper bridge + DMD tower in Y/Z)
    e_fan = np.zeros(basis.N, dtype=float)
    n_ulpa = len(mdata.ulpa_nodes)
    e_fan[basis.nodal_dofs[1, mdata.ulpa_nodes]] = 0.7 / n_ulpa
    e_fan[basis.nodal_dofs[2, mdata.ulpa_nodes]] = 0.7 / n_ulpa

    # ULPA fan force PSD (50 - 180 Hz broadband + 60 Hz & 120 Hz blade-pass tones)
    if cfg.ulpa_fan_on and cfg.ulpa_fan_force_rms_n > 0.0:
        band_mask = ((freq_hz >= 50.0) & (freq_hz <= 180.0)).astype(float)
        tone1 = np.exp(-0.5 * ((freq_hz - 60.0) / 3.5) ** 2)
        tone2 = 0.6 * np.exp(-0.5 * ((freq_hz - 120.0) / 5.0) ** 2)
        raw_fan = 0.35 * band_mask + tone1 + tone2
        norm_fan = float(np.trapezoid(raw_fan, freq_hz))
        S_F_fan = raw_fan * ((cfg.ulpa_fan_force_rms_n**2) / max(norm_fan, 1e-12))
    else:
        S_F_fan = np.zeros_like(freq_hz)

    # Relative modal displacement between Optics (Barrel/M1/M2/DMD) and Wafer
    wafer_nodes = mdata.station_nodes["Wafer"]
    optics_weights = {
        "L1_L4_Barrel": 0.45,
        "M1": 0.25,
        "M2": 0.20,
        "DMD": 0.10,
    }

    H_base_rel = np.zeros((3, 3, len(freq_hz)), dtype=complex)  # (out_axis, base_axis, freq)
    H_fan_rel = np.zeros((3, len(freq_hz)), dtype=complex)

    zeta = cfg.structural_damping
    for idx in elastic_indices:
        phi = eigvecs[:, idx]
        wk = 2.0 * np.pi * freqs_hz[idx]
        denom = (wk**2 - omega_grid**2) + 1j * (2.0 * zeta * wk * omega_grid)

        phi_xyz = np.column_stack([phi[x_dofs_all], phi[y_dofs_all], phi[z_dofs_all]])
        u_wafer_k = np.mean(phi_xyz[wafer_nodes], axis=0)
        u_optics_k = np.zeros(3, dtype=float)
        for sname, w_s in optics_weights.items():
            u_optics_k += w_s * np.mean(phi_xyz[mdata.station_nodes[sname]], axis=0)
        delta_phi_k = u_optics_k - u_wafer_k  # (3,)

        for d in range(3):
            gamma_kd = float(phi @ (M @ r_vecs[d]))
            H_base_rel[:, d, :] += np.outer(delta_phi_k * gamma_kd, 1.0 / denom)

        p_fan_k = float(phi @ e_fan)
        H_fan_rel += np.outer(delta_phi_k * p_fan_k, 1.0 / denom)

    # Output relative displacement PSD (m^2 / Hz -> nm^2 / Hz)
    S_rel_floor_m2 = np.sum(np.abs(H_base_rel) ** 2, axis=(0, 1)) * S_a_base
    S_rel_fan_m2 = np.sum(np.abs(H_fan_rel) ** 2, axis=0) * S_F_fan
    S_rel_tot_m2 = S_rel_floor_m2 + S_rel_fan_m2

    S_rel_floor_nm2 = S_rel_floor_m2 * 1e18
    S_rel_fan_nm2 = S_rel_fan_m2 * 1e18
    S_rel_tot_nm2 = S_rel_tot_m2 * 1e18
    S_floor_disp_nm2 = S_u_floor_m2_hz * 1e18

    # Cumulative RMS integral
    df = np.diff(freq_hz)
    mid_psd = 0.5 * (S_rel_tot_nm2[:-1] + S_rel_tot_nm2[1:])
    cum_var = np.concatenate([[0.0], np.cumsum(mid_psd * df)])
    cumulative_rms_nm = np.sqrt(np.maximum(cum_var, 0.0))

    rms_vibration_nm = float(cumulative_rms_nm[-1])
    rms_floor_nm = float(np.sqrt(max(float(np.trapezoid(S_rel_floor_nm2, freq_hz)), 0.0)))
    rms_fan_nm = float(np.sqrt(max(float(np.trapezoid(S_rel_fan_nm2, freq_hz)), 0.0)))

    gate_statuses: dict[str, GateStatus] = {
        "f1_elastic": evaluate_gate_min(f1_elastic_hz, 120.0),
        "rms_vibration": evaluate_gate_max(rms_vibration_nm, 10.0),
        "gravity_tilt": evaluate_gate_max(max_gravity_tilt_urad, 200.0),
    }
    all_gates_pass = all(v == "PASS" for v in gate_statuses.values())

    return Exp10StructuralResult(
        cfg=cfg,
        node_coords_m=pts,
        boundary_triangles=mdata.boundary_triangles,
        dof_count=int(basis.N),
        element_count=int(n_elem),
        total_mass_kg=total_mass_kg,
        structural_mass_kg=structural_mass_kg,
        lumped_mass_kg=lumped_mass_total,
        isolator_static_sag_mm=isolator_static_sag_mm,
        gravity_disp_xyz_m=u_grav_elastic_xyz,
        gravity_6dof=gravity_6dof,
        max_gravity_tilt_urad=max_gravity_tilt_urad,
        modes=modes,
        f1_elastic_hz=f1_elastic_hz,
        freq_hz=freq_hz,
        floor_psd_nm2_hz=S_floor_disp_nm2,
        isolator_tf_mag=np.sqrt(T_iso_sq),
        output_psd_nm2_hz=S_rel_tot_nm2,
        floor_contrib_psd_nm2_hz=S_rel_floor_nm2,
        fan_contrib_psd_nm2_hz=S_rel_fan_nm2,
        cumulative_rms_nm=cumulative_rms_nm,
        rms_vibration_nm=rms_vibration_nm,
        rms_floor_nm=rms_floor_nm,
        rms_fan_nm=rms_fan_nm,
        gate_statuses=gate_statuses,
        all_gates_pass=all_gates_pass,
        solve_time_s=time.perf_counter() - t0,
        stations_m=stations_m,
    )


def save_exp10_artifact(
    res: Exp10StructuralResult,
    out_path: Path | None = None,
) -> Path:
    """Export Exp 10 structural 6-DOF gravity, modal, and vibration summary JSON."""
    path = out_path or (get_project_root() / "artifacts" / "exp10_structural_6dof.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0.0",
        "config": res.cfg.model_dump(),
        "dof_count": res.dof_count,
        "element_count": res.element_count,
        "total_mass_kg": res.total_mass_kg,
        "structural_mass_kg": res.structural_mass_kg,
        "lumped_mass_kg": res.lumped_mass_kg,
        "isolator_static_sag_mm": res.isolator_static_sag_mm,
        "f1_elastic_hz": res.f1_elastic_hz,
        "rms_vibration_nm": res.rms_vibration_nm,
        "rms_floor_nm": res.rms_floor_nm,
        "rms_fan_nm": res.rms_fan_nm,
        "max_gravity_tilt_urad": res.max_gravity_tilt_urad,
        "modes_hz": [
            {
                "mode": m.mode_number,
                "frequency_hz": m.frequency_hz,
                "is_elastic": m.is_elastic,
                "elastic_index": m.elastic_index,
            }
            for m in res.modes
        ],
        "gravity_6dof": res.gravity_6dof,
        "gate_statuses": res.gate_statuses,
        "all_gates_pass": res.all_gates_pass,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path
