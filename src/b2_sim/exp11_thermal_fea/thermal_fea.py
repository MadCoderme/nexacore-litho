"""Experiment 11: 3D Steady-State & 4-Hour Transient Thermal Soak FEA (scikit-fem).

Solves coupled 3D transient heat conduction + ULPA laminar forced convection +
active water-cooled coldplates + 3D thermo-elastic expansion + Corning 7980 dn/dT
on the Architecture B2-Catadioptric machine frame.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import yaml
from pydantic import BaseModel, Field
from skfem import (
    Basis,
    BilinearForm,
    ElementHex0,
    ElementHex1,
    ElementVector,
    FacetBasis,
    LinearForm,
    MeshHex,
    enforce,
    solve,
)
from skfem.helpers import ddot, div, dot, grad, sym_grad, trace

from b2_sim.common.config import get_project_root
from b2_sim.common.materials import get_material
from b2_sim.common.plotting import GateStatus, evaluate_gate_max

STATION_NAMES: tuple[str, ...] = (
    "L1_L4_Barrel",
    "M1",
    "M2",
    "DMD",
    "Wafer",
    "OptionC_Pod",
)

# Domain IDs for the carved 3D hexahedral B2 machine mesh
DOM_GRANITE = 0
DOM_MOTOR_STAGE = 1
DOM_WAFER_CHUCK = 12
DOM_GANTRY_COL = 2
DOM_BRIDGE = 3
DOM_LENS_GLASS = 4
DOM_M1_MIRROR = 5
DOM_OPTION_C = 6
DOM_M2_ARM = 7
DOM_M2_MIRROR = 8
DOM_DMD_TOWER = 9
DOM_LASER_DECK = 10
DOM_PIEZO_AMP = 11


class Exp11ThermalConfig(BaseModel):
    bridge_material: Literal["Invar-36", "Steel-304", "Al-6061"] = "Invar-36"
    mesh_mode: Literal["Fast Interactive", "Fine Verification"] = "Fast Interactive"
    soak_time_hr: float = Field(default=4.0, ge=0.0, le=8.0)
    n_time_steps: int = Field(default=16, ge=4, le=64)
    ambient_temp_c: float = Field(default=20.0, ge=15.0, le=30.0)

    # Active thermal management
    coldplates_enabled: bool = True
    remote_chilled_laser: bool = True
    ulpa_h_conv_w_m2k: float = Field(default=15.0, ge=5.0, le=30.0)
    coldplate_h_w_m2k: float = Field(default=2500.0, ge=100.0, le=10000.0)
    base_sink_h_w_m2k: float = Field(default=25.0, ge=5.0, le=200.0)

    # Internal heat sources (Watts)
    xy_motor_power_w: float = Field(default=15.0, ge=0.0, le=50.0)
    piezo_amp_power_w: float = Field(default=8.0, ge=0.0, le=30.0)
    laser_head_power_w: float = Field(default=25.0, ge=0.0, le=60.0)
    remote_laser_power_w: float = Field(default=2.0, ge=0.0, le=15.0)
    dmd_fpga_power_w: float = Field(default=10.0, ge=0.0, le=30.0)
    uv_absorption_power_w: float = Field(default=0.5, ge=0.0, le=5.0)

    # Pass/Fail Gates
    gate_lens_dt_max_k: float = 0.30
    gate_option_c_drift_max_nm: float = 10.0
    gate_focus_drift_max_nm: float = 200.0


def load_exp11_config(path: Path | None = None) -> Exp11ThermalConfig:
    cfg_path = path or (get_project_root() / "configs" / "exp11_thermal_fea.yaml")
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return Exp11ThermalConfig(**raw)
    return Exp11ThermalConfig()


@dataclass(frozen=True)
class OpticalStationCoords:
    """Exact optical station coordinates loaded from b2_machine_master_spec.json (mm)."""

    coords_mm: dict[str, tuple[float, float, float]]
    lens_z_front_mm: float
    lens_z_back_mm: float
    total_glass_thickness_mm: float
    option_c_baseline_mm: float
    working_distance_mm: float


def load_optical_stations_from_spec(spec_path: Path | None = None) -> OpticalStationCoords:
    """Load exact optical station coordinates dynamically from b2_machine_master_spec.json."""
    path = spec_path or (get_project_root() / "artifacts" / "b2_machine_master_spec.json")
    with open(path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    opt = spec["optical_column_3d"]
    lenses = opt["lenses"]
    mirrors = {m["name"]: m for m in opt["mirrors"]}

    z_front = float(lenses[0]["front_surface"]["vertex_xyz_mm"][2])
    z_back = float(lenses[-1]["back_surface"]["vertex_xyz_mm"][2])
    total_glass_t = float(sum(float(lens["center_thickness_mm"]) for lens in lenses))

    wafer_xyz = tuple(float(v) for v in opt["wafer_plane"]["vertex_xyz_mm"])
    barrel_xyz = (0.0, 0.0, 0.5 * (z_front + z_back))
    m1_xyz = tuple(float(v) for v in mirrors["M1"]["vertex_xyz_mm"])
    m2_xyz = tuple(float(v) for v in mirrors["M2"]["vertex_xyz_mm"])
    dmd_xyz = tuple(float(v) for v in opt["dmd_plane"]["vertex_xyz_mm"])

    opt_c = spec["option_c_metrology_bridge"]
    opt_c_xyz = tuple(float(v) for v in opt_c["sensor_offset_xyz_mm"])
    baseline_mm = float(np.hypot(opt_c_xyz[0] - barrel_xyz[0], opt_c_xyz[1] - barrel_xyz[1]))

    return OpticalStationCoords(
        coords_mm={
            "L1_L4_Barrel": barrel_xyz,
            "M1": m1_xyz,
            "M2": m2_xyz,
            "DMD": dmd_xyz,
            "Wafer": wafer_xyz,
            "OptionC_Pod": opt_c_xyz,
        },
        lens_z_front_mm=z_front,
        lens_z_back_mm=z_back,
        total_glass_thickness_mm=total_glass_t,
        option_c_baseline_mm=baseline_mm,
        working_distance_mm=float(opt["working_distance_mm"]),
    )


# ---------------------------------------------------------------------------
# scikit-fem Weak Forms (3D Heat Conduction + Convection + Thermo-Elasticity)
# ---------------------------------------------------------------------------


@BilinearForm
def _thermal_stiffness_form(u, v, w):
    return w.k * dot(grad(u), grad(v))


@BilinearForm
def _thermal_mass_form(u, v, w):
    return w.rho_cp * u * v


@BilinearForm
def _robin_convection_form(u, v, w):
    return w.h * u * v


@LinearForm
def _heat_source_form(v, w):
    return w.q * v


@BilinearForm
def _elasticity_stiffness_form(u, v, w):
    eu = sym_grad(u)
    ev = sym_grad(v)
    return w.lam * trace(eu) * trace(ev) + 2.0 * w.mu * ddot(eu, ev)


@LinearForm
def _thermo_elastic_load_form(v, w):
    # sigma_th : eps(v) = (3*lam + 2*mu) * alpha * dT * div(v)
    return w.beta_th * w.dT * div(v)


# ---------------------------------------------------------------------------
# Analytical Benchmark: 3D Invar-36 Bar Uniform Thermal Expansion (Test #2)
# ---------------------------------------------------------------------------


@dataclass
class ThermalBarBenchmarkResult:
    material: str
    length_mm: float
    delta_t_k: float
    cte_ppm_per_k: float
    fem_expansion_nm: float
    analytical_expansion_nm: float
    rel_error_pct: float
    conduction_fem_dt_k: float
    conduction_analytical_dt_k: float
    conduction_rel_error_pct: float
    passed: bool


def run_thermal_bar_benchmark(
    length_m: float = 0.20,
    width_m: float = 0.02,
    delta_t_k: float = 10.0,
    material_name: str = "Invar-36",
) -> ThermalBarBenchmarkResult:
    """Analytical benchmark: 3D Invar-36 bar with uniform dT=10 K + 1D conduction check.

    Verifies tip expansion dL = alpha * L * dT matches analytical within < 1%.
    """
    mat = get_material(material_name)
    mesh = MeshHex.init_tensor(
        np.linspace(0.0, length_m, 9),
        np.linspace(0.0, width_m, 3),
        np.linspace(0.0, width_m, 3),
    )

    # 1) 3D Thermo-Elastic Expansion Benchmark
    basis_u = Basis(mesh, ElementVector(ElementHex1()))
    basis_p0 = basis_u.with_element(ElementHex0())
    basis_t = basis_u.with_element(ElementHex1())

    lam = mat.lame_lambda_pa
    mu = mat.lame_mu_pa
    beta_th = (3.0 * lam + 2.0 * mu) * mat.cte_per_k

    lam_f = basis_p0.interpolate(np.full(mesh.nelements, lam))
    mu_f = basis_p0.interpolate(np.full(mesh.nelements, mu))
    beta_f = basis_p0.interpolate(np.full(mesh.nelements, beta_th))
    dt_f = basis_t.interpolate(np.full(mesh.p.shape[1], delta_t_k))

    k_u = _elasticity_stiffness_form.assemble(basis_u, lam=lam_f, mu=mu_f)
    f_u = _thermo_elastic_load_form.assemble(basis_u, beta_th=beta_f, dT=dt_f)

    # Minimal kinematic BCs allowing free Poisson lateral expansion:
    # ux=0 on x=0, uy=0 on y=0, uz=0 on z=0
    dofs_x0 = basis_u.get_dofs(lambda x: x[0] < 1e-9).nodal["u^1"]
    dofs_y0 = basis_u.get_dofs(lambda x: x[1] < 1e-9).nodal["u^2"]
    dofs_z0 = basis_u.get_dofs(lambda x: x[2] < 1e-9).nodal["u^3"]
    dirichlet = np.unique(np.concatenate([dofs_x0, dofs_y0, dofs_z0]))

    u = solve(*enforce(k_u, f_u, D=dirichlet))
    tip_dofs = basis_u.get_dofs(lambda x: x[0] > length_m - 1e-9).nodal["u^1"]
    fem_dl_m = float(np.mean(u[tip_dofs]))
    ana_dl_m = mat.cte_per_k * length_m * delta_t_k
    rel_err_pct = abs(fem_dl_m - ana_dl_m) / max(abs(ana_dl_m), 1e-18) * 100.0

    # 2) 1D Steady-State Heat Conduction Benchmark: T(0)=0, q''=500 W/m^2 at x=L
    basis_th = Basis(mesh, ElementHex1())
    basis_th_p0 = basis_th.with_element(ElementHex0())
    k_f = basis_th_p0.interpolate(np.full(mesh.nelements, mat.thermal_cond_w_mk))
    k_th = _thermal_stiffness_form.assemble(basis_th, k=k_f)

    q_flux = 500.0  # W/m^2
    tip_facets = mesh.facets_satisfying(lambda x: x[0] > length_m - 1e-9)
    fbasis_tip = FacetBasis(mesh, ElementHex1(), facets=tip_facets)

    @LinearForm
    def _flux_bc(v, _w):
        return q_flux * v

    f_th = _flux_bc.assemble(fbasis_tip)
    dofs_t0 = basis_th.get_dofs(lambda x: x[0] < 1e-9)
    t_sol = solve(*enforce(k_th, f_th, D=dofs_t0))

    tip_t_dofs = basis_th.get_dofs(lambda x: x[0] > length_m - 1e-9)
    fem_dt = float(np.mean(t_sol[tip_t_dofs]))
    ana_dt = q_flux * length_m / mat.thermal_cond_w_mk
    cond_err_pct = abs(fem_dt - ana_dt) / max(abs(ana_dt), 1e-18) * 100.0

    return ThermalBarBenchmarkResult(
        material=mat.name,
        length_mm=length_m * 1e3,
        delta_t_k=delta_t_k,
        cte_ppm_per_k=mat.cte_ppm_per_k,
        fem_expansion_nm=fem_dl_m * 1e9,
        analytical_expansion_nm=ana_dl_m * 1e9,
        rel_error_pct=rel_err_pct,
        conduction_fem_dt_k=fem_dt,
        conduction_analytical_dt_k=ana_dt,
        conduction_rel_error_pct=cond_err_pct,
        passed=(rel_err_pct < 1.0 and cond_err_pct < 1.0),
    )


# ---------------------------------------------------------------------------
# 3D Multi-Domain Hexahedral Mesh Builder for B2-Catadioptric Machine
# ---------------------------------------------------------------------------


@dataclass
class B2ThermalMesh:
    mesh: MeshHex
    element_domains: np.ndarray  # shape (nelements,) int domain ID
    element_volumes_m3: np.ndarray  # shape (nelements,)
    surface_triangles: np.ndarray  # shape (ntri, 3) vertex indices for Plotly Mesh3d


def _compute_hex_volumes(mesh: MeshHex) -> np.ndarray:
    """Exact volumes of axis-aligned hexahedral elements in MeshHex (m^3)."""
    pts = mesh.p[:, mesh.t]  # (3, 8, nelements)
    dx = np.max(pts[0], axis=0) - np.min(pts[0], axis=0)
    dy = np.max(pts[1], axis=0) - np.min(pts[1], axis=0)
    dz = np.max(pts[2], axis=0) - np.min(pts[2], axis=0)
    return dx * dy * dz


def _extract_boundary_triangles(mesh: MeshHex) -> np.ndarray:
    """Convert exterior quad boundary facets of MeshHex into triangles for Plotly Mesh3d."""
    bfacets = mesh.boundary_facets()
    quads = mesh.facets[:, bfacets].T  # (n_bfacets, 4)
    t1 = quads[:, [0, 1, 2]]
    t2 = quads[:, [0, 2, 3]]
    return np.vstack([t1, t2]).astype(np.int32)


def build_b2_thermal_mesh(
    cfg: Exp11ThermalConfig,
    stations: OpticalStationCoords,
) -> B2ThermalMesh:
    """Construct a conformal 3D multi-domain hexahedral FEM mesh of the B2 machine."""
    # Grid breakpoints (in mm) aligned to the exact machine sub-assemblies & optical stations
    m2_y = stations.coords_mm["M2"][1]
    m2_z = stations.coords_mm["M2"][2]
    dmd_z = stations.coords_mm["DMD"][2]
    opt_c_y = stations.coords_mm["OptionC_Pod"][1]

    if cfg.mesh_mode == "Fine Verification":
        xs_mm = np.array(
            [
                -360, -260, -220, -180, -120, -60, -30, 0,
                30, 60, 120, 180, 220, 260, 360,
            ],
            dtype=float,
        )
        ys_mm = np.array(
            [
                -240, -160, -90, -50, -25, 0, 20, opt_c_y,
                55, 90, 150, 220,
            ],
            dtype=float,
        )
        zs_mm = np.array(
            [
                -260, -210, -160, m2_z, -100, -40, 0, 12.5,
                27.0, 42.0, 68.4, 95.0, 160.0, 240.0, 320.0, 380.0, dmd_z + 20.0,
            ],
            dtype=float,
        )
    else:
        # Fast Interactive (~1.0-1.5s total solve)
        xs_mm = np.array(
            [-360, -260, -210, -180, -100, -35, 0, 35, 100, 180, 210, 260, 360],
            dtype=float,
        )
        ys_mm = np.array(
            [-240, -140, -70, -30, 0, 20, opt_c_y, 55, 90, 155, 220],
            dtype=float,
        )
        zs_mm = np.array(
            [-260, -210, -160, m2_z, -80, -40, 0, 12.5, 42.0, 68.4, 95.0, 180.0, 280.0, 360.0, dmd_z + 20.0],
            dtype=float,
        )

    # Ensure strictly sorted unique coordinates in meters
    xs = np.unique(np.round(xs_mm, 3)) * 1e-3
    ys = np.unique(np.round(ys_mm, 3)) * 1e-3
    zs = np.unique(np.round(zs_mm, 3)) * 1e-3

    full_mesh = MeshHex.init_tensor(xs, ys, zs)
    centroids_mm = np.mean(full_mesh.p[:, full_mesh.t], axis=1) * 1e3  # (3, nelems)
    cx, cy, cz = centroids_mm[0], centroids_mm[1], centroids_mm[2]

    domains = np.full(full_mesh.nelements, -1, dtype=np.int32)

    # 0. Granite Baseplate: Z in [-260, -160]
    mask_granite = (cz >= -260.0) & (cz <= -160.0)
    domains[mask_granite] = DOM_GRANITE

    # 1a. XY Coarse Linear-Motor Stage Lower Carriage: Z in [-160, -80], X in [-100, 100], Y in [-140, 20]
    mask_motor_stage = (
        (cx >= -105.0) & (cx <= 105.0)
        & (cy >= -140.0) & (cy <= 20.0)
        & (cz >= -160.0) & (cz <= -80.0)
    )
    domains[mask_motor_stage] = DOM_MOTOR_STAGE

    # 1b. Low-CTE Piezo Wafer Chuck / Metrology Stage Top (Zerodur/Invar): Z in [-80, 0]
    mask_wafer_chuck = (
        (cx >= -105.0) & (cx <= 105.0)
        & (cy >= -140.0) & (cy <= 20.0)
        & (cz > -80.0) & (cz <= 0.0)
    )
    domains[mask_wafer_chuck] = DOM_WAFER_CHUCK

    # 2. Dual Vertical Gantry Columns: Left [-260, -180], Right [180, 260], Y in [-70, 90], Z in [-160, 95]
    mask_cols = (
        (((cx >= -260.0) & (cx <= -180.0)) | ((cx >= 180.0) & (cx <= 260.0)))
        & (cy >= -70.0) & (cy <= 90.0)
        & (cz >= -160.0) & (cz <= 95.0)
    )
    domains[mask_cols] = DOM_GANTRY_COL

    # 3. Upper Metrology Bridge: X in [-260, 260], Y in [-70, 90], Z in [42, 95]
    mask_bridge = (
        (cx >= -260.0) & (cx <= 260.0)
        & (cy >= -70.0) & (cy <= 90.0)
        & (cz >= 42.0) & (cz <= 95.0)
    )
    domains[mask_bridge] = DOM_BRIDGE

    # 4. L1-L4 Corning 7980 Lens Barrel hanging from bridge: X in [-35, 35], Y in [-30, 20], Z in [12.5, 42]
    mask_lens = (
        (cx >= -36.0) & (cx <= 36.0)
        & (cy >= -32.0) & (cy <= 20.5)
        & (cz >= 12.0) & (cz <= 42.5)
    )
    domains[mask_lens] = DOM_LENS_GLASS

    # 5. M1 Zerodur Mirror Datum on top of barrel/bridge: X in [-35, 35], Y in [-30, 20], Z in [65, 95]
    mask_m1 = (
        (cx >= -36.0) & (cx <= 36.0)
        & (cy >= -32.0) & (cy <= 20.5)
        & (cz >= 65.0) & (cz <= 95.5)
    )
    domains[mask_m1] = DOM_M1_MIRROR

    # 6. Option-C Off-Axis Metrology Pod cantilevered from bridge at Y = +35 mm: Z in [12.5, 42]
    mask_opt_c = (
        (cx >= -36.0) & (cx <= 36.0)
        & (cy >= 20.0) & (cy <= opt_c_y + 20.0)
        & (cz >= 12.0) & (cz <= 42.5)
    )
    domains[mask_opt_c] = DOM_OPTION_C

    # 7. M2 Lower Mirror Pedestal/Arm rising from Granite Base to M2 (0, 35.2, -141.8):
    # Connects cleanly to granite base at Z=-160 and holds M2 Zerodur pad
    mask_m2_arm = (
        (cx >= -36.0) & (cx <= 36.0)
        & (cy >= 20.0) & (cy <= 90.0)
        & (cz >= -160.0) & (cz <= -80.0)
    )
    domains[mask_m2_arm] = DOM_M2_ARM

    mask_m2_mirror = (
        (cx >= -36.0) & (cx <= 36.0)
        & (cy >= 20.0) & (cy <= opt_c_y + 20.0)
        & (cz >= -160.0) & (cz <= m2_z + 5.0)
    )
    domains[mask_m2_mirror] = DOM_M2_MIRROR

    # 8. DMD / Illumination Vertical Tower rising from Upper Bridge to DMD (0, 35.2, 399.0)
    mask_dmd_tower = (
        (cx >= -36.0) & (cx <= 36.0)
        & (cy >= 20.0) & (cy <= 90.0)
        & (cz >= 95.0) & (cz <= dmd_z + 20.5)
    )
    domains[mask_dmd_tower] = DOM_DMD_TOWER

    # 9. DPSS Laser Head Side Deck on rear-right granite base: X in [180, 360], Y in [90, 220], Z in [-160, -80]
    mask_laser = (
        (cx >= 180.0) & (cx <= 360.0)
        & (cy >= 90.0) & (cy <= 220.0)
        & (cz >= -160.0) & (cz <= -80.0)
    )
    domains[mask_laser] = DOM_LASER_DECK

    # 10. Stage & Piezo Amplifier Bay on rear-left granite base: X in [-360, -180], Y in [-240, -140], Z in [-160, -80]
    mask_amp = (
        (cx >= -360.0) & (cx <= -180.0)
        & (cy >= -240.0) & (cy <= -140.0)
        & (cz >= -160.0) & (cz <= -80.0)
    )
    domains[mask_amp] = DOM_PIEZO_AMP

    # Keep only active structural elements and compact node indices
    keep_elems = np.where(domains >= 0)[0]
    t_sub = full_mesh.t[:, keep_elems]
    used_nodes, inv = np.unique(t_sub, return_inverse=True)
    p_sub = np.ascontiguousarray(full_mesh.p[:, used_nodes], dtype=float)
    t_new = np.ascontiguousarray(inv.reshape(t_sub.shape), dtype=np.int64)

    carved_mesh = MeshHex(p_sub, t_new)
    elem_domains = domains[keep_elems]
    elem_vols = _compute_hex_volumes(carved_mesh)
    surf_tris = _extract_boundary_triangles(carved_mesh)

    return B2ThermalMesh(
        mesh=carved_mesh,
        element_domains=elem_domains,
        element_volumes_m3=elem_vols,
        surface_triangles=surf_tris,
    )


# ---------------------------------------------------------------------------
# 6-DOF Rigid-Body Extraction at Optical Stations
# ---------------------------------------------------------------------------


@dataclass
class StationThermal6DOF:
    dx_nm: float
    dy_nm: float
    dz_nm: float
    rx_urad: float
    ry_urad: float
    rz_urad: float

    def to_dict(self) -> dict[str, float]:
        return {
            "dx_nm": float(self.dx_nm),
            "dy_nm": float(self.dy_nm),
            "dz_nm": float(self.dz_nm),
            "rx_urad": float(self.rx_urad),
            "ry_urad": float(self.ry_urad),
            "rz_urad": float(self.rz_urad),
        }


def _extract_station_6dof(
    nodes_m: np.ndarray,
    u_vec: np.ndarray,
    station_xyz_mm: tuple[float, float, float],
    radius_mm: float = 48.0,
) -> StationThermal6DOF:
    """Extract rigid-body (dx, dy, dz, rx, ry, rz) at an optical station via least-squares fit.

    Fits u(p_i) = t + omega x (p_i - p_ref) over all mesh nodes near the station.
    """
    pts_m = nodes_m.T  # (N, 3)
    ref_m = np.array(station_xyz_mm, dtype=float) * 1e-3
    dists = np.linalg.norm(pts_m - ref_m[None, :], axis=1)

    idx = np.where(dists <= radius_mm * 1e-3)[0]
    if len(idx) < 4:
        idx = np.argsort(dists)[:8]

    # Nodal displacements (N, 3) from ElementVector(ElementHex1()) interleaved or blocked ordering
    # Note: u_vec is indexed using basis_u.nodal_dofs (3, N) passed in as (N, 3) array
    u_local = u_vec[idx]  # (K, 3) in meters
    r_local = pts_m[idx] - np.mean(pts_m[idx], axis=0, keepdims=True)  # (K, 3) in meters

    # Translation = weighted average displacement (inverse-distance weighted toward exact station)
    w = 1.0 / (dists[idx] + 5e-3)
    w /= np.sum(w)
    t_m = np.sum(w[:, None] * u_local, axis=0)

    # Fit infinitesimal rotation omega = (rx, ry, rz):
    # u_i - t = omega x r_i = [ry*rz_i - rz*ry_i, rz*rx_i - rx*rz_i, rx*ry_i - ry*rx_i]
    k_pts = len(idx)
    a_mat = np.zeros((3 * k_pts, 3), dtype=float)
    b_vec = (u_local - t_m[None, :]).reshape(-1)
    rx_i, ry_i, rz_i = r_local[:, 0], r_local[:, 1], r_local[:, 2]

    # ux =  0*wx + rz_i*wy - ry_i*wz
    a_mat[0::3, 1] = rz_i
    a_mat[0::3, 2] = -ry_i
    # uy = -rz_i*wx + 0*wy + rx_i*wz
    a_mat[1::3, 0] = -rz_i
    a_mat[1::3, 2] = rx_i
    # uz =  ry_i*wx - rx_i*wy + 0*wz
    a_mat[2::3, 0] = ry_i
    a_mat[2::3, 1] = -rx_i

    omega_rad, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    return StationThermal6DOF(
        dx_nm=float(t_m[0] * 1e9),
        dy_nm=float(t_m[1] * 1e9),
        dz_nm=float(t_m[2] * 1e9),
        rx_urad=float(omega_rad[0] * 1e6),
        ry_urad=float(omega_rad[1] * 1e6),
        rz_urad=float(omega_rad[2] * 1e6),
    )


# ---------------------------------------------------------------------------
# Coupled 3D Transient Thermal + Thermo-Elastic Solver
# ---------------------------------------------------------------------------


@dataclass
class Exp11ThermalResult:
    soak_time_hr: float
    bridge_material: str
    mesh_mode: str
    n_nodes: int
    n_elements: int
    solve_time_s: float

    # Key KPI metrics at selected soak_time_hr
    lens_barrel_dt_k: float
    max_temp_rise_k: float
    corning_7980_dn: float
    option_c_drift_nm: float
    mechanical_focus_drift_nm: float
    thermo_optic_focus_drift_nm: float
    uncompensated_focus_drift_nm: float
    effective_laser_power_w: float
    total_internal_power_w: float

    # Pass / Fail Gates
    gate_statuses: dict[str, GateStatus]
    all_gates_pass: bool

    # 6-DOF thermal drifts at all 6 optical stations
    thermal_6dof: dict[str, StationThermal6DOF]
    station_coords_mm: dict[str, tuple[float, float, float]]

    # 4-hour transient time series
    time_min: np.ndarray
    lens_dt_history_k: np.ndarray
    max_dt_history_k: np.ndarray
    option_c_drift_history_nm: np.ndarray
    focus_drift_history_nm: np.ndarray

    # 3D mesh data for interactive Plotly visualization
    nodes_mm: np.ndarray  # (N, 3)
    surface_triangles: np.ndarray  # (M, 3)
    nodal_dt_k: np.ndarray  # (N,) at selected soak_time_hr
    nodal_disp_m: np.ndarray  # (N, 3) at selected soak_time_hr
    station_dt_k: dict[str, float] = field(default_factory=dict)


def _assign_material_arrays(
    elem_domains: np.ndarray,
    bridge_material_name: str,
) -> dict[str, np.ndarray]:
    """Build per-element SI property arrays from src/b2_sim/common/materials.py."""
    m_granite = get_material("Granite")
    m_bridge = get_material(bridge_material_name)
    m_steel = get_material("Steel-304")
    m_zerodur = get_material("Zerodur")
    m_silica = get_material("Corning-7980")

    domain_map = {
        DOM_GRANITE: m_granite,
        DOM_MOTOR_STAGE: m_steel,
        DOM_WAFER_CHUCK: m_bridge,  # Low-CTE metrology wafer chuck matching bridge material
        DOM_GANTRY_COL: m_bridge,
        DOM_BRIDGE: m_bridge,
        DOM_LENS_GLASS: m_silica,
        DOM_M1_MIRROR: m_zerodur,
        DOM_OPTION_C: m_bridge,
        DOM_M2_ARM: m_bridge,
        DOM_M2_MIRROR: m_zerodur,
        DOM_DMD_TOWER: m_bridge,
        DOM_LASER_DECK: m_steel,
        DOM_PIEZO_AMP: m_steel,
    }

    ne = len(elem_domains)
    k = np.zeros(ne)
    rho_cp = np.zeros(ne)
    lam = np.zeros(ne)
    mu = np.zeros(ne)
    alpha = np.zeros(ne)

    for dom_id, mat in domain_map.items():
        mask = elem_domains == dom_id
        if np.any(mask):
            k[mask] = mat.thermal_cond_w_mk
            rho_cp[mask] = mat.density_kg_m3 * mat.specific_heat_j_kgk
            lam[mask] = mat.lame_lambda_pa
            mu[mask] = mat.lame_mu_pa
            alpha[mask] = mat.cte_per_k

    return {
        "k": k,
        "rho_cp": rho_cp,
        "lam": lam,
        "mu": mu,
        "alpha": alpha,
        "beta_th": (3.0 * lam + 2.0 * mu) * alpha,
    }


def _assign_volumetric_heat_sources(
    b2_mesh: B2ThermalMesh,
    cfg: Exp11ThermalConfig,
) -> tuple[np.ndarray, float, float]:
    """Assign exact volumetric heat generation q''' (W/m^3) conserving total Watts per source."""
    mesh = b2_mesh.mesh
    doms = b2_mesh.element_domains
    vols = b2_mesh.element_volumes_m3
    centroids_mm = np.mean(mesh.p[:, mesh.t], axis=1) * 1e3
    cz = centroids_mm[2]

    q_vol = np.zeros(mesh.nelements, dtype=float)

    def _deposit(mask: np.ndarray, watts: float) -> None:
        if watts <= 0.0 or not np.any(mask):
            return
        total_v = float(np.sum(vols[mask]))
        if total_v > 0.0:
            q_vol[mask] += watts / total_v

    # 1. XY Coarse Linear-Motor Coils (lower stage carriage, Z in [-160, -80])
    # Water-cooled linear motor coil jacket extracts ~90% of winding heat directly into chiller loop when ON
    eff_motor_w = 0.12 * cfg.xy_motor_power_w if cfg.coldplates_enabled else cfg.xy_motor_power_w
    _deposit(doms == DOM_MOTOR_STAGE, eff_motor_w)

    # 2. 3-Axis Piezo & Stage Amplifiers (rear-left granite bay)
    eff_amp_w = 0.25 * cfg.piezo_amp_power_w if cfg.coldplates_enabled else cfg.piezo_amp_power_w
    _deposit(doms == DOM_PIEZO_AMP, eff_amp_w)

    # 3. 266 nm DPSS Laser Head (25 W nominal, 2 W when Remote/Water-Chilled ON)
    eff_laser_w = (
        min(cfg.remote_laser_power_w, cfg.laser_head_power_w)
        if cfg.remote_chilled_laser
        else cfg.laser_head_power_w
    )
    _deposit(doms == DOM_LASER_DECK, eff_laser_w)

    # 4. DMD & FPGA Driver Board (top of DMD tower, Z >= 355 mm — aligned with heatsink/coldplate)
    mask_dmd_top = (doms == DOM_DMD_TOWER) & (cz >= 355.0)
    if not np.any(mask_dmd_top):
        mask_dmd_top = (doms == DOM_DMD_TOWER) & (cz >= 300.0)
    if not np.any(mask_dmd_top):
        mask_dmd_top = doms == DOM_DMD_TOWER
    eff_dmd_w = 0.30 * cfg.dmd_fpga_power_w if cfg.coldplates_enabled else cfg.dmd_fpga_power_w
    _deposit(mask_dmd_top, eff_dmd_w)

    # 5. Absorbed 266 nm UV photon heat: Corning 7980 L1-L4 has >99.5% transmission (~10% of UV loss),
    # while Al+MgF2 mirrors M1 & M2 (R=88%, A=12% each) absorb ~45% each
    _deposit(doms == DOM_LENS_GLASS, 0.12 * cfg.uv_absorption_power_w)
    _deposit(doms == DOM_M1_MIRROR, 0.44 * cfg.uv_absorption_power_w)
    _deposit(doms == DOM_M2_MIRROR, 0.44 * cfg.uv_absorption_power_w)

    total_w = (
        cfg.xy_motor_power_w
        + cfg.piezo_amp_power_w
        + eff_laser_w
        + cfg.dmd_fpga_power_w
        + cfg.uv_absorption_power_w
    )
    return q_vol, eff_laser_w, total_w


def run_thermal_soak_fea(
    cfg: Exp11ThermalConfig | None = None,
    spec_path: Path | None = None,
) -> Exp11ThermalResult:
    """Run coupled 3D transient thermal soak (0->4 hr) + thermo-elastic 6-DOF FEA."""
    t_start = time.perf_counter()
    cfg = cfg or load_exp11_config()
    stations = load_optical_stations_from_spec(spec_path)
    b2_mesh = build_b2_thermal_mesh(cfg, stations)
    mesh = b2_mesh.mesh
    props = _assign_material_arrays(b2_mesh.element_domains, cfg.bridge_material)
    q_vol, eff_laser_w, total_w = _assign_volumetric_heat_sources(b2_mesh, cfg)

    # --- 1. Assemble 3D Thermal Matrices (ElementHex1) ---
    basis_th = Basis(mesh, ElementHex1())
    basis_th_p0 = basis_th.with_element(ElementHex0())

    k_th = _thermal_stiffness_form.assemble(basis_th, k=basis_th_p0.interpolate(props["k"]))
    c_th = _thermal_mass_form.assemble(basis_th, rho_cp=basis_th_p0.interpolate(props["rho_cp"]))
    f_th = _heat_source_form.assemble(basis_th, q=basis_th_p0.interpolate(q_vol))

    # Classify exterior boundary facets: base sink, active coldplates, ULPA convection
    bfacets = mesh.boundary_facets()
    f_centroids_mm = np.mean(mesh.p[:, mesh.facets[:, bfacets]], axis=1) * 1e3
    fx, fy, fz = f_centroids_mm[0], f_centroids_mm[1], f_centroids_mm[2]

    is_base_bottom = fz <= -259.0
    # Coldplates mounted on linear-motor coil block, laser head baseplate,
    # and chilled electronics heatsinks (DMD/FPGA top & piezo amp bay) when ON
    is_motor_cp = (
        (fx >= -106.0) & (fx <= 106.0)
        & (fy >= -141.0) & (fy <= 21.0)
        & (fz >= -160.5) & (fz <= -79.0)
    )
    is_laser_cp = (
        (fx >= 179.0) & (fx <= 361.0)
        & (fy >= 89.0) & (fy <= 221.0)
        & (fz >= -160.5) & (fz <= -79.0)
    )
    is_amp_cp = (
        (fx >= -361.0) & (fx <= -179.0)
        & (fy >= -241.0) & (fy <= -139.0)
        & (fz >= -160.5) & (fz <= -79.0)
    )
    is_dmd_cp = (
        (fx >= -37.0) & (fx <= 37.0)
        & (fy >= 19.0) & (fy <= 91.0)
        & (fz >= 355.0)
    )
    is_coldplate = (
        (is_motor_cp | is_laser_cp | is_amp_cp | is_dmd_cp) & (~is_base_bottom)
        if cfg.coldplates_enabled
        else np.zeros_like(is_base_bottom)
    )
    is_ulpa = (~is_base_bottom) & (~is_coldplate)

    # Assemble Robin convection matrices on each boundary group
    if np.any(is_ulpa):
        fb_ulpa = FacetBasis(mesh, ElementHex1(), facets=bfacets[is_ulpa])
        k_th = k_th + _robin_convection_form.assemble(fb_ulpa, h=cfg.ulpa_h_conv_w_m2k)
    if np.any(is_base_bottom):
        fb_base = FacetBasis(mesh, ElementHex1(), facets=bfacets[is_base_bottom])
        k_th = k_th + _robin_convection_form.assemble(fb_base, h=cfg.base_sink_h_w_m2k)
    if np.any(is_coldplate):
        fb_cp = FacetBasis(mesh, ElementHex1(), facets=bfacets[is_coldplate])
        k_th = k_th + _robin_convection_form.assemble(fb_cp, h=cfg.coldplate_h_w_m2k)

    # --- 2. Transient 0 -> 4 hr Backward-Euler Time Integration ---
    t_max_hr = max(4.0, cfg.soak_time_hr)
    n_steps = cfg.n_time_steps
    dt_s = (t_max_hr * 3600.0) / n_steps
    time_hr = np.linspace(0.0, t_max_hr, n_steps + 1)
    time_min = time_hr * 60.0

    # Pre-factorize (C + dt * K_th) once for ultra-fast stepping
    lhs_th = (c_th + dt_s * k_th).tocsc()
    lu_th = spla.splu(lhs_th)

    n_nodes = mesh.p.shape[1]
    dt_history = np.zeros((n_steps + 1, n_nodes), dtype=float)
    t_curr = np.zeros(n_nodes, dtype=float)
    for step in range(1, n_steps + 1):
        rhs = c_th @ t_curr + dt_s * f_th
        t_curr = lu_th.solve(rhs)
        dt_history[step] = t_curr

    # --- 3. Assemble & Pre-Factorize 3D Elasticity Matrix K_u Once ---
    basis_u = Basis(mesh, ElementVector(ElementHex1()))
    basis_u_p0 = basis_u.with_element(ElementHex0())
    basis_u_t = basis_u.with_element(ElementHex1())

    k_u = _elasticity_stiffness_form.assemble(
        basis_u,
        lam=basis_u_p0.interpolate(props["lam"]),
        mu=basis_u_p0.interpolate(props["mu"]),
    )
    beta_field = basis_u_p0.interpolate(props["beta_th"])

    # Kinematic mounting at 4 corner pneumatic isolator pads on bottom of Granite Base
    # Fix Z on all 4 corners + prevent X/Y rigid-body drift at base center (allows free granite expansion)
    z_min_m = float(np.min(mesh.p[2]))
    dofs_bot_z = basis_u.get_dofs(lambda x: x[2] < z_min_m + 1e-4).nodal["u^3"]
    dofs_sym_x = basis_u.get_dofs(lambda x: (x[2] < z_min_m + 1e-4) & (np.abs(x[0]) < 1e-3)).nodal["u^1"]
    dofs_sym_y = basis_u.get_dofs(lambda x: (x[2] < z_min_m + 1e-4) & (np.abs(x[1]) < 1e-3)).nodal["u^2"]
    dirichlet_u = np.unique(np.concatenate([dofs_bot_z, dofs_sym_x, dofs_sym_y]))

    # Enforce homogeneous Dirichlet BCs on K_u once and factorize with SuperLU
    k_u_bc, _ = enforce(k_u, np.zeros(basis_u.N), D=dirichlet_u)
    lu_u = spla.splu(k_u_bc.tocsc())

    # Mapping from nodal_dofs (3, n_nodes) to (n_nodes, 3)
    nodal_dofs = basis_u.nodal_dofs  # shape (3, n_nodes)

    # Nodes belonging to L1-L4 Corning 7980 lens barrel for exact barrel dT
    lens_elems = np.where(b2_mesh.element_domains == DOM_LENS_GLASS)[0]
    lens_nodes = np.unique(mesh.t[:, lens_elems])

    corning = get_material("Corning-7980")
    # Paraxial thermo-optic focus shift for Corning 7980 front group (L1-L4):
    # Optical path length OPL = n * t_glass -> d(focus)/dn ~ -t_glass * (1 - 1/n^2) ~ -0.556 * t_glass
    # (negative sign: higher index bends rays more strongly, shortening BFL toward L1)
    n_266 = 1.4996834
    thermo_optic_focus_sens_nm_per_dn = -stations.total_glass_thickness_mm * 1e6 * (1.0 - 1.0 / (n_266**2))

    def _solve_elastic_and_kpis(dt_nodal: np.ndarray) -> tuple[np.ndarray, dict[str, StationThermal6DOF], float, float, float, float, float]:
        f_u = _thermo_elastic_load_form.assemble(
            basis_u,
            beta_th=beta_field,
            dT=basis_u_t.interpolate(dt_nodal),
        )
        f_u[dirichlet_u] = 0.0
        u_sol = lu_u.solve(f_u)
        u_nodal = np.column_stack([u_sol[nodal_dofs[0]], u_sol[nodal_dofs[1]], u_sol[nodal_dofs[2]]])

        s6: dict[str, StationThermal6DOF] = {}
        for name in STATION_NAMES:
            s6[name] = _extract_station_6dof(mesh.p, u_nodal, stations.coords_mm[name])

        lens_dt = float(np.mean(dt_nodal[lens_nodes]))
        dn = corning.dn_dt_per_k * lens_dt

        # Option-C lateral thermal drift = relative Y shift between OptionC_Pod and L1_L4_Barrel
        opt_c_drift = abs(s6["OptionC_Pod"].dy_nm - s6["L1_L4_Barrel"].dy_nm)

        # Uncompensated focus drift = mechanical (dz_barrel - dz_wafer) + thermo-optic dn/dT focus shift
        mech_focus = s6["L1_L4_Barrel"].dz_nm - s6["Wafer"].dz_nm
        to_focus = thermo_optic_focus_sens_nm_per_dn * dn
        total_focus = mech_focus + to_focus
        return u_nodal, s6, lens_dt, dn, opt_c_drift, mech_focus, to_focus, total_focus

    # Evaluate full 0 -> 4 hr transient curves using the pre-factorized 3D elasticity solver!
    lens_dt_hist = np.zeros(n_steps + 1)
    max_dt_hist = np.zeros(n_steps + 1)
    opt_c_hist = np.zeros(n_steps + 1)
    focus_hist = np.zeros(n_steps + 1)

    for step in range(n_steps + 1):
        dt_step = dt_history[step]
        max_dt_hist[step] = float(np.max(dt_step))
        if step == 0:
            continue
        _, _, l_dt, _, oc_d, _, _, tot_f = _solve_elastic_and_kpis(dt_step)
        lens_dt_hist[step] = l_dt
        opt_c_hist[step] = oc_d
        focus_hist[step] = tot_f

    # Interpolate nodal dT at exact requested cfg.soak_time_hr
    idx_hi = int(np.searchsorted(time_hr, cfg.soak_time_hr))
    idx_hi = min(max(idx_hi, 1), n_steps)
    idx_lo = idx_hi - 1
    frac = (cfg.soak_time_hr - time_hr[idx_lo]) / max(time_hr[idx_hi] - time_hr[idx_lo], 1e-12)
    frac = float(np.clip(frac, 0.0, 1.0))
    dt_selected = (1.0 - frac) * dt_history[idx_lo] + frac * dt_history[idx_hi]

    u_sel, s6_sel, lens_dt_sel, dn_sel, opt_c_sel, mech_f_sel, to_f_sel, tot_f_sel = _solve_elastic_and_kpis(
        dt_selected
    )

    # Station local temperatures
    station_dt: dict[str, float] = {}
    pts_mm = mesh.p.T * 1e3
    for name in STATION_NAMES:
        ref = np.array(stations.coords_mm[name], dtype=float)
        d = np.linalg.norm(pts_mm - ref[None, :], axis=1)
        nearest = np.argsort(d)[:6]
        station_dt[name] = float(np.mean(dt_selected[nearest]))

    # Evaluate the 3 mandatory Phase 2 gates
    gate_statuses: dict[str, GateStatus] = {
        "lens_barrel_dt": evaluate_gate_max(lens_dt_sel, cfg.gate_lens_dt_max_k),
        "option_c_drift": evaluate_gate_max(opt_c_sel, cfg.gate_option_c_drift_max_nm),
        "uncompensated_focus_drift": evaluate_gate_max(abs(tot_f_sel), cfg.gate_focus_drift_max_nm),
    }
    all_pass = all(v == "PASS" for v in gate_statuses.values())

    return Exp11ThermalResult(
        soak_time_hr=cfg.soak_time_hr,
        bridge_material=cfg.bridge_material,
        mesh_mode=cfg.mesh_mode,
        n_nodes=n_nodes,
        n_elements=mesh.nelements,
        solve_time_s=time.perf_counter() - t_start,
        lens_barrel_dt_k=lens_dt_sel,
        max_temp_rise_k=float(np.max(dt_selected)),
        corning_7980_dn=dn_sel,
        option_c_drift_nm=opt_c_sel,
        mechanical_focus_drift_nm=mech_f_sel,
        thermo_optic_focus_drift_nm=to_f_sel,
        uncompensated_focus_drift_nm=tot_f_sel,
        effective_laser_power_w=eff_laser_w,
        total_internal_power_w=total_w,
        gate_statuses=gate_statuses,
        all_gates_pass=all_pass,
        thermal_6dof=s6_sel,
        station_coords_mm=stations.coords_mm,
        time_min=time_min,
        lens_dt_history_k=lens_dt_hist,
        max_dt_history_k=max_dt_hist,
        option_c_drift_history_nm=opt_c_hist,
        focus_drift_history_nm=focus_hist,
        nodes_mm=pts_mm,
        surface_triangles=b2_mesh.surface_triangles,
        nodal_dt_k=dt_selected,
        nodal_disp_m=u_sel,
        station_dt_k=station_dt,
    )


def save_exp11_artifact(
    result: Exp11ThermalResult,
    cfg: Exp11ThermalConfig,
    output_path: Path | None = None,
) -> Path:
    """Export artifacts/exp11_thermal_6dof.json matching the Phase 2 STOP schema."""
    out = output_path or (get_project_root() / "artifacts" / "exp11_thermal_6dof.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "soak_time_hr": float(result.soak_time_hr),
        "lens_barrel_dt_k": float(result.lens_barrel_dt_k),
        "corning_7980_dn": float(result.corning_7980_dn),
        "option_c_drift_nm": float(result.option_c_drift_nm),
        "uncompensated_focus_drift_nm": float(result.uncompensated_focus_drift_nm),
        "mechanical_focus_drift_nm": float(result.mechanical_focus_drift_nm),
        "thermo_optic_focus_drift_nm": float(result.thermo_optic_focus_drift_nm),
        "max_temp_rise_k": float(result.max_temp_rise_k),
        "bridge_material": result.bridge_material,
        "mesh_mode": result.mesh_mode,
        "coldplates_enabled": bool(cfg.coldplates_enabled),
        "remote_chilled_laser": bool(cfg.remote_chilled_laser),
        "ulpa_h_conv_w_m2k": float(cfg.ulpa_h_conv_w_m2k),
        "total_internal_power_w": float(result.total_internal_power_w),
        "gate_statuses": dict(result.gate_statuses),
        "all_gates_pass": bool(result.all_gates_pass),
        "thermal_6dof": {name: result.thermal_6dof[name].to_dict() for name in STATION_NAMES},
        "station_dt_k": {name: float(result.station_dt_k[name]) for name in STATION_NAMES},
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out
