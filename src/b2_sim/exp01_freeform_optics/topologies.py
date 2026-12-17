"""Parametric 2M, 3M, and 4M off-axis reflective builders (Reverse Trace: Wafer -> DMD)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from optiland import optic
from optiland.materials import BaseMaterial
from optiland.paraxial_path import ParaxialDomainWarning

warnings.filterwarnings("ignore", category=ParaxialDomainWarning)

TopologyType = Literal["Catadioptric", "2-Mirror", "3-Mirror", "4-Mirror", "5-Mirror"]
BasisType = Literal["Conic", "Zernike", "Chebyshev"]
OapRoleType = Literal["none", "collimator", "focuser"]

# 0-based Fringe Zernike indices that are strictly symmetric in X (x -> -x), excluding piston/tip/tilt (0,1,2)
X_EVEN_FRINGE_INDICES: tuple[int, ...] = (
    3, 4, 7, 8, 10, 11, 14, 15, 16, 19, 20, 23, 24, 26, 27, 30, 31, 34, 35, 36
)


def corning_7980_n(wavelength_um: float) -> float:
    """Exact 3-term Sellmeier refractive index of Corning 7980 UV Fused Silica (wavelength in um)."""
    l2 = float(wavelength_um) ** 2
    n2_m1 = (
        0.6961663 * l2 / (l2 - 0.0684043**2)
        + 0.4079426 * l2 / (l2 - 0.1162414**2)
        + 0.8974794 * l2 / (l2 - 9.896161**2)
    )
    return float(np.sqrt(1.0 + n2_m1))


class Corning7980Material(BaseMaterial):
    """Optiland BaseMaterial for Corning 7980 UV Fused Silica (exact 3-term Sellmeier)."""

    def _calculate_n(self, wavelength):
        l2 = wavelength**2
        return np.sqrt(
            1.0
            + 0.6961663 * l2 / (l2 - 0.0684043**2)
            + 0.4079426 * l2 / (l2 - 0.1162414**2)
            + 0.8974794 * l2 / (l2 - 9.896161**2)
        )

    def _calculate_k(self, wavelength):
        return 0.0


@dataclass
class LensElementParams:
    """Coaxial (0 deg tilt) spherical fused-silica singlet element (optional even-asphere on back surface)."""

    r1_mm: float
    r2_mm: float
    thickness_mm: float
    air_after_mm: float
    material_name: str = "Corning_7980_UV_Fused_Silica"
    conic2: float = 0.0
    a4_back: float = 0.0
    a6_back: float = 0.0
    a8_back: float = 0.0
    enable_back_asphere: bool = False


@dataclass
class MirrorSurfaceParams:
    radius_mm: float
    conic: float = 0.0
    distance_after_mm: float = 150.0
    fold_angle_deg: float = 24.0  # Beam deflection angle in y-z plane (signed)
    norm_radius_mm: float = 65.0
    poly_coeffs: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    oap_role: OapRoleType = "none"  # "collimator" or "focuser" for exact decentered OAP


@dataclass
class OpticalSystemParams:
    topology: TopologyType
    basis: BasisType
    max_poly_order: int
    na_image: float          # Wafer-side NA (objectNA in reverse trace)
    demagnification: float   # Target magnification M (DMD / Wafer)
    field_size_um: float     # Wafer FOV size in um
    d_obj_mm: float          # Working distance: Wafer (surface 0) -> first optical surface
    mirrors: list[MirrorSurfaceParams]
    lenses: list[LensElementParams] = field(default_factory=list)  # Coaxial spherical lenses before M1
    stop_mirror_index: int = 2  # 1-based mirror number (1=M1, 2=M2, ...)
    dmd_tilt_deg: float = 0.0   # Scheimpflug DMD plane tilt (deg) in Y-Z plane
    use_oap_m1: bool = False    # True: M1 is an exact decentered Off-Axis Paraboloid (OAP)
    intermediate_dummy_after_mirror: int = 0  # 1-based mirror index after which to insert an intermediate-image dummy surface


def lens_surface_indices(params: OpticalSystemParams) -> list[tuple[int, int]]:
    """Return list of (front_surf_idx, back_surf_idx) for coaxial lens elements L1..LK."""
    offset = 2 if params.use_oap_m1 else 1
    return [(offset + 2 * i, offset + 2 * i + 1) for i in range(len(params.lenses))]


def mirror_surface_indices(params: OpticalSystemParams) -> list[int]:
    """Return Optiland surface indices for mirrors M1..MN (accounts for lenses, entry, and intermediate dummies)."""
    offset = (2 if params.use_oap_m1 else 1) + 2 * len(params.lenses)
    indices: list[int] = []
    cur = offset
    for m_num in range(1, len(params.mirrors) + 1):
        indices.append(cur)
        cur += 1
        if params.intermediate_dummy_after_mirror == m_num:
            cur += 1
    return indices


def num_poly_coeffs(basis: BasisType, max_order: int) -> int:
    """Return total coefficient array size per mirror for a given basis and order."""
    if basis == "Conic" or max_order <= 0:
        return 0
    if basis == "Zernike":
        return 37
    if basis == "Chebyshev":
        side = min(9, max(3, max_order + 1))
        return side * side
    return 0


def get_x_even_indices(basis: BasisType, max_order: int) -> list[int]:
    """Return strictly X-even (x -> -x) optimizable coefficient indices up to max_order."""
    if basis == "Conic" or max_order <= 0:
        return []
    if basis == "Zernike":
        if max_order <= 4:
            cutoff = 16
        elif max_order <= 6:
            cutoff = 25
        else:
            cutoff = 37
        return [i for i in X_EVEN_FRINGE_INDICES if i < cutoff]
    if basis == "Chebyshev":
        side = min(9, max(3, max_order + 1))
        indices: list[int] = []
        for i_x in range(0, side, 2):  # Even powers of x only
            for j_y in range(side):
                if i_x == 0 and j_y == 0:
                    continue
                if i_x + j_y <= max_order:
                    indices.append(i_x * side + j_y)
        return indices
    return []


def _solve_paraxial_focus(params: OpticalSystemParams) -> None:
    """Adjust final mirror-to-DMD distance to exact paraxial marginal-ray focus at tilt=0."""
    if params.use_oap_m1:
        return
    p0 = OpticalSystemParams(
        topology=params.topology,
        basis="Conic",
        max_poly_order=0,
        na_image=params.na_image,
        demagnification=params.demagnification,
        field_size_um=params.field_size_um,
        d_obj_mm=params.d_obj_mm,
        mirrors=[
            MirrorSurfaceParams(
                radius_mm=m.radius_mm,
                conic=m.conic,
                distance_after_mm=m.distance_after_mm,
                fold_angle_deg=0.0,
                norm_radius_mm=m.norm_radius_mm,
            )
            for m in params.mirrors
        ],
        stop_mirror_index=params.stop_mirror_index,
        use_oap_m1=False,
    )
    sys0 = build_off_axis_system(p0)
    try:
        y_p, u_p = sys0.paraxial.marginal_ray()
        d_foc = -float(y_p[-2, 0]) / float(u_p[-2, 0])
        if np.isfinite(d_foc) and 20.0 < d_foc < 5000.0:
            params.mirrors[-1].distance_after_mm = d_foc
    except Exception:
        pass


def get_default_params(
    topology: TopologyType = "3-Mirror",
    basis: BasisType = "Zernike",
    max_poly_order: int = 8,
    na_image: float = 0.65,
    demagnification: float = 50.0,
    field_size_um: float = 200.0,
    off_axis_tilt_deg: float = 12.0,
) -> OpticalSystemParams:
    """Create analytical Step-0 prescriptions:
    - 2-Mirror: Concentric Schwarzschild (demonstrates 2M clearance limit at NA=0.65).
    - 3-Mirror: Exact Decentered OAP M1 (0 nm axial OPD) + Convex M2 (Stop) + Concave M3 Telephoto Relay.
    - 4-Mirror: Exact Decentered OAP M1 + Convex M2 (Stop) + Concave M3 + Concave M4 Relay.
    """
    n_c = num_poly_coeffs(basis, max_poly_order)
    t = float(off_axis_tilt_deg)

    if topology == "Catadioptric":
        # Architecture B2-Catadioptric:
        # 4 coaxial (0 deg tilt) Corning 7980 UV Fused-Silica lenses (L1-L3 pure spheres; L4 rear mild even-asphere k+A4+A6)
        # + Gentle-Fold Unobscured 2-Mirror Telephoto Relay (M1 Concave Stop + M2 Convex, +-12 deg fold, Throughput=75.9%!)
        lenses = [
            LensElementParams(r1_mm=-13.2350, r2_mm=-12.1950, thickness_mm=6.7739, air_after_mm=1.2252),
            LensElementParams(r1_mm=-34.2547, r2_mm=-21.7960, thickness_mm=6.8614, air_after_mm=1.0435),
            LensElementParams(r1_mm=-93.9852, r2_mm=-38.3333, thickness_mm=5.9421, air_after_mm=1.0002),
            LensElementParams(
                r1_mm=365.9941,
                r2_mm=-76.4123,
                thickness_mm=6.0753,
                air_after_mm=30.2322,
                conic2=0.0,
                a4_back=0.0,
                a6_back=0.0,
                enable_back_asphere=True,
            ),
        ]
        mirrors = [
            MirrorSurfaceParams(
                radius_mm=700.0,
                conic=-6.65,
                distance_after_mm=210.0,
                fold_angle_deg=9.5,
                norm_radius_mm=25.0,
                poly_coeffs=np.zeros(n_c, dtype=float),
                oap_role="none",
            ),
            MirrorSurfaceParams(
                radius_mm=-220.0,
                conic=6.78,
                distance_after_mm=360.0,
                fold_angle_deg=-9.5,
                norm_radius_mm=12.0,
                poly_coeffs=np.zeros(n_c, dtype=float),
                oap_role="none",
            ),
        ]
        return OpticalSystemParams(
            topology=topology,
            basis=basis,
            max_poly_order=max_poly_order,
            na_image=na_image,
            demagnification=demagnification,
            field_size_um=field_size_um,
            d_obj_mm=12.4434,
            mirrors=mirrors,
            lenses=lenses,
            stop_mirror_index=1,
            dmd_tilt_deg=5.031,
            use_oap_m1=False,
            intermediate_dummy_after_mirror=0,
        )

    if topology == "2-Mirror":
        f_sch = 14.0
        r_small = float((np.sqrt(5.0) - 1.0) * f_sch)
        r_large = float((np.sqrt(5.0) + 1.0) * f_sch)
        d12_sch = 2.0 * f_sch
        d_obj = r_large + f_sch + f_sch / demagnification
        d_img = demagnification * f_sch + r_small
        mirrors = [
            MirrorSurfaceParams(
                radius_mm=r_large,
                conic=0.0,
                distance_after_mm=d12_sch,
                fold_angle_deg=2.0 * t,
                norm_radius_mm=65.0,
                poly_coeffs=np.zeros(n_c, dtype=float),
            ),
            MirrorSurfaceParams(
                radius_mm=-r_small,
                conic=0.0,
                distance_after_mm=d_img,
                fold_angle_deg=-2.0 * t,
                norm_radius_mm=75.0,
                poly_coeffs=np.zeros(n_c, dtype=float),
            ),
        ]
        p = OpticalSystemParams(
            topology=topology,
            basis=basis,
            max_poly_order=max_poly_order,
            na_image=na_image,
            demagnification=demagnification,
            field_size_um=field_size_um,
            d_obj_mm=d_obj,
            mirrors=mirrors,
            stop_mirror_index=2,
            use_oap_m1=False,
        )
        _solve_paraxial_focus(p)
        return p

    # Helper: parent radius R = 2*f_p for an OAP with effective focal length d_eff and deflection angle th_deg
    def _oap_radius(d_eff_val: float, th_deg: float) -> float:
        return float(d_eff_val * (1.0 + np.cos(np.radians(abs(th_deg)))))

    if topology == "3-Mirror":
        # Matched OAP Front Group (M1 Collimating OAP + M2 Focusing OAP) -> real 6x int image -> M3 Concave relay:
        theta1_deg = 56.0
        d_eff1 = 38.0  # Working distance 38 mm -> Tel < 0.49 deg
        m_front = 6.0
        d_eff2 = m_front * d_eff1  # 228 mm
        theta2_deg = -56.0
        m_rear = max(2.0, demagnification / m_front)  # 8.33x
        s3_obj = 24.0
        s3_img = s3_obj * m_rear  # 200 mm
        f3 = 1.0 / (1.0 / s3_obj + 1.0 / s3_img)
        mirrors = [
            MirrorSurfaceParams(
                radius_mm=_oap_radius(d_eff1, theta1_deg),
                conic=-1.0,
                distance_after_mm=105.0,
                fold_angle_deg=theta1_deg,
                norm_radius_mm=90.0,
                poly_coeffs=np.zeros(n_c, dtype=float),
                oap_role="collimator",
            ),
            MirrorSurfaceParams(
                radius_mm=_oap_radius(d_eff2, theta2_deg),
                conic=-1.0,
                distance_after_mm=d_eff2 + s3_obj,  # 240 mm (dummy int image at d_eff2 = 216 mm)
                fold_angle_deg=theta2_deg,
                norm_radius_mm=180.0,
                poly_coeffs=np.zeros(n_c, dtype=float),
                oap_role="focuser",
            ),
            MirrorSurfaceParams(
                radius_mm=2.0 * f3,  # Concave M3 near intermediate image -> >20% field separation
                conic=-1.0,
                distance_after_mm=s3_img,  # 200 mm
                fold_angle_deg=24.0,
                norm_radius_mm=45.0,
                poly_coeffs=np.zeros(n_c, dtype=float),
                oap_role="none",
            ),
        ]
        return OpticalSystemParams(
            topology=topology,
            basis=basis,
            max_poly_order=max_poly_order,
            na_image=na_image,
            demagnification=demagnification,
            field_size_um=field_size_um,
            d_obj_mm=d_eff1,
            mirrors=mirrors,
            stop_mirror_index=2,
            use_oap_m1=True,
            intermediate_dummy_after_mirror=0,
        )

    if topology == "4-Mirror":
        # Compact Intermediate-Image 4-Mirror Relay (< 400 mm bounding box, tight beam-centered Zernike disks):
        # M1 (Collimating OAP, +56 deg) + M2 (Concave stop, -32 deg) -> real 6x int image F2
        # M3 (Concave field relay 22 mm past F2 -> 27% field sep) + M4 (Concave relay -> 45% field sep, M=50x)
        theta1_deg = 56.0
        d_eff1 = 38.0  # Working distance 38 mm
        m_front = 6.0
        d_eff2 = m_front * d_eff1  # 228 mm
        d12 = 120.0
        d_eff3 = 28.0  # Near intermediate image F2 -> >20% field footprint separation & >12 mm clearance!
        m_rear = max(2.0, demagnification / m_front)  # 8.333x
        d_eff4 = d_eff3 * m_rear  # 233.33 mm
        d34 = 95.0
        mirrors = [
            MirrorSurfaceParams(
                radius_mm=_oap_radius(d_eff1, theta1_deg),
                conic=-1.0,
                distance_after_mm=d12,
                fold_angle_deg=theta1_deg,
                norm_radius_mm=90.0,
                poly_coeffs=np.zeros(n_c, dtype=float),
                oap_role="collimator",
            ),
            MirrorSurfaceParams(
                radius_mm=2.0 * d_eff2,
                conic=-1.0,
                distance_after_mm=d_eff2 + d_eff3,  # M2 -> F2 (d_eff2) -> M3 (d_eff3)
                fold_angle_deg=-38.0,
                norm_radius_mm=50.0,
                poly_coeffs=np.zeros(n_c, dtype=float),
                oap_role="none",
            ),
            MirrorSurfaceParams(
                radius_mm=2.0 * d_eff3,
                conic=-1.0,
                distance_after_mm=d34,
                fold_angle_deg=34.0,
                norm_radius_mm=12.0,
                poly_coeffs=np.zeros(n_c, dtype=float),
                oap_role="none",
            ),
            MirrorSurfaceParams(
                radius_mm=2.0 * d_eff4,
                conic=-1.0,
                distance_after_mm=d_eff4,
                fold_angle_deg=-24.0,
                norm_radius_mm=20.0,
                poly_coeffs=np.zeros(n_c, dtype=float),
                oap_role="none",
            ),
        ]
        return OpticalSystemParams(
            topology=topology,
            basis=basis,
            max_poly_order=max_poly_order,
            na_image=na_image,
            demagnification=demagnification,
            field_size_um=field_size_um,
            d_obj_mm=d_eff1,
            mirrors=mirrors,
            stop_mirror_index=2,
            use_oap_m1=True,
            intermediate_dummy_after_mirror=0,
        )

    # 5-Mirror Unobscured Freeform Relay (beam-centered M2-M5 with field corrector M3 near intermediate image F2):
    theta1_deg = 56.0
    d_eff1 = 38.0
    m_front = 6.0
    d_eff2 = m_front * d_eff1  # 228 mm
    d12 = 120.0
    d_f2_m3 = 20.0
    d_m3_m4 = 38.0
    d_eff4_col = d_f2_m3 + d_m3_m4  # 58 mm effective distance from F2
    m_rear = max(2.0, demagnification / m_front)
    d_eff5 = d_eff4_col * m_rear * 0.55  # Compact ~265 mm rear leg
    f4_col = d_eff4_col * 0.9
    mirrors = [
        MirrorSurfaceParams(
            radius_mm=_oap_radius(d_eff1, theta1_deg),
            conic=-1.0,
            distance_after_mm=d12,
            fold_angle_deg=theta1_deg,
            norm_radius_mm=90.0,
            poly_coeffs=np.zeros(n_c, dtype=float),
            oap_role="collimator",
        ),
        MirrorSurfaceParams(
            radius_mm=2.0 * d_eff2,
            conic=-1.0,
            distance_after_mm=d_eff2 + d_f2_m3,
            fold_angle_deg=-32.0,
            norm_radius_mm=50.0,
            poly_coeffs=np.zeros(n_c, dtype=float),
            oap_role="none",
        ),
        MirrorSurfaceParams(
            radius_mm=-600.0,  # Weak convex field corrector near F2 -> high field separation!
            conic=0.0,
            distance_after_mm=d_m3_m4,
            fold_angle_deg=34.0,
            norm_radius_mm=12.0,
            poly_coeffs=np.zeros(n_c, dtype=float),
            oap_role="none",
        ),
        MirrorSurfaceParams(
            radius_mm=2.0 * f4_col,
            conic=-1.0,
            distance_after_mm=90.0,
            fold_angle_deg=-32.0,
            norm_radius_mm=20.0,
            poly_coeffs=np.zeros(n_c, dtype=float),
            oap_role="none",
        ),
        MirrorSurfaceParams(
            radius_mm=2.0 * d_eff5,
            conic=-1.0,
            distance_after_mm=d_eff5,
            fold_angle_deg=26.0,
            norm_radius_mm=25.0,
            poly_coeffs=np.zeros(n_c, dtype=float),
            oap_role="none",
        ),
    ]
    return OpticalSystemParams(
        topology=topology,
        basis=basis,
        max_poly_order=max_poly_order,
        na_image=na_image,
        demagnification=demagnification,
        field_size_um=field_size_um,
        d_obj_mm=d_eff1,
        mirrors=mirrors,
        stop_mirror_index=2,
        use_oap_m1=True,
        intermediate_dummy_after_mirror=2,
    )


def _rot_yz(v: np.ndarray, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    out = np.array([0.0, v[1] * c - v[2] * s, v[1] * s + v[2] * c], dtype=float)
    return out / np.linalg.norm(out)


def _compute_chief_ray_chain(params: OpticalSystemParams) -> list[dict]:
    """Compute global (x, y, z, rx_rad) for Wafer -> [Entry] -> [L1..LK] -> Mirrors (1..N) -> DMD."""
    if not params.use_oap_m1:
        pos = np.array([0.0, 0.0, 0.0], dtype=float)
        chain = [{"x": 0.0, "y": 0.0, "z": 0.0, "rx": 0.0, "kind": "wafer"}]
        u_in = np.array([0.0, 0.0, 1.0], dtype=float)
        pos = pos + params.d_obj_mm * u_in

        # Coaxial spherical fused-silica lenses (0 deg tilt, 0 decenter along +z)
        for lens in params.lenses:
            chain.append({"x": 0.0, "y": 0.0, "z": float(pos[2]), "rx": 0.0, "kind": "lens_front"})
            pos = pos + lens.thickness_mm * u_in
            chain.append({"x": 0.0, "y": 0.0, "z": float(pos[2]), "rx": 0.0, "kind": "lens_back"})
            pos = pos + lens.air_after_mm * u_in

        for m in params.mirrors:
            u_rev = -u_in
            u_out = _rot_yz(u_rev, m.fold_angle_deg)
            n_vec = u_rev + u_out
            if np.linalg.norm(n_vec) < 1e-9:
                n_vec = np.array([0.0, 0.0, 1.0])
            n_vec /= np.linalg.norm(n_vec)
            rx_rad = float(np.arctan2(-n_vec[1], n_vec[2]))
            chain.append({"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]), "rx": rx_rad, "kind": "mirror"})
            pos = pos + m.distance_after_mm * u_out
            u_in = u_out

        rx_dmd = float(np.arctan2(-u_in[1], u_in[2])) + float(np.radians(params.dmd_tilt_deg))
        chain.append({"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]), "rx": rx_dmd, "kind": "dmd"})
        return chain

    # Exact Decentered OAP chain (supports matched Collimator/Focuser OAP pairs + intermediate-image dummy):
    # Surface 0: Wafer (0,0,0), Surface 1: Entry dummy (0,0,1.0)
    chain: list[dict] = [
        {"x": 0.0, "y": 0.0, "z": 0.0, "rx": 0.0, "kind": "wafer"},
        {"x": 0.0, "y": 0.0, "z": 1.0, "rx": 0.0, "kind": "dummy"},
    ]
    u_in = np.array([0.0, 0.0, 1.0], dtype=float)
    pos = params.d_obj_mm * u_in  # Chief reflection point P1 on M1

    for m_num, m in enumerate(params.mirrors, start=1):
        u_rev = -u_in
        u_out = _rot_yz(u_rev, m.fold_angle_deg)
        th_rad = np.radians(abs(m.fold_angle_deg))
        f_p = 0.5 * abs(m.radius_mm)
        d_eff = float(2.0 * f_p / max(1e-6, 1.0 + np.cos(th_rad)))

        if m.oap_role == "collimator":
            # Focus sits d_eff upstream of P along -u_in; parent axis a = +u_out
            f_pt = pos - d_eff * u_in
            a_vec = u_out
            v_pt = f_pt - f_p * a_vec
            rx_rad = float(np.arctan2(-a_vec[1], a_vec[2]))
            chain.append({"x": float(v_pt[0]), "y": float(v_pt[1]), "z": float(v_pt[2]), "rx": rx_rad, "kind": "mirror"})
        elif m.oap_role == "focuser":
            # Focus sits d_eff downstream of P along +u_out; parent axis a = -u_in
            f_pt = pos + d_eff * u_out
            a_vec = -u_in
            v_pt = f_pt - f_p * a_vec
            rx_rad = float(np.arctan2(-a_vec[1], a_vec[2]))
            chain.append({"x": float(v_pt[0]), "y": float(v_pt[1]), "z": float(v_pt[2]), "rx": rx_rad, "kind": "mirror"})
        else:
            n_vec = u_rev + u_out
            if np.linalg.norm(n_vec) < 1e-9:
                n_vec = np.array([0.0, 0.0, 1.0])
            n_vec /= np.linalg.norm(n_vec)
            rx_rad = float(np.arctan2(-n_vec[1], n_vec[2]))
            chain.append({"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]), "rx": rx_rad, "kind": "mirror"})

        if params.intermediate_dummy_after_mirror == m_num:
            # Place dummy air surface at the real intermediate image F = P + d_eff * u_out (clamped safely inside leg)
            d_dum = min(d_eff, max(1.0, m.distance_after_mm - 2.0))
            dum_pt = pos + d_dum * u_out
            rx_dum = float(np.arctan2(-u_out[1], u_out[2]))
            chain.append({"x": float(dum_pt[0]), "y": float(dum_pt[1]), "z": float(dum_pt[2]), "rx": rx_dum, "kind": "dummy"})

        pos = pos + m.distance_after_mm * u_out
        u_in = u_out

    rx_dmd = float(np.arctan2(-u_in[1], u_in[2])) + float(np.radians(params.dmd_tilt_deg))
    chain.append({"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]), "rx": rx_dmd, "kind": "dmd"})
    return chain


def build_off_axis_system(
    params: OpticalSystemParams,
    wavelength_nm: float = 266.0,
    extra_wavelengths_nm: tuple[float, ...] = (),
) -> optic.Optic:
    """Build a reverse-traced Optiland Optic instance (Wafer -> [Lenses] -> Mirrors -> DMD)."""
    sys = optic.Optic()
    chain = _compute_chief_ray_chain(params)
    m_indices = mirror_surface_indices(params)
    l_pairs = lens_surface_indices(params)
    mirror_by_surf = {surf_idx: (m_num, m) for m_num, (surf_idx, m) in enumerate(zip(m_indices, params.mirrors), start=1)}
    lens_by_surf: dict[int, tuple[int, str, LensElementParams]] = {}
    for l_num, ((s_f, s_b), lens) in enumerate(zip(l_pairs, params.lenses), start=1):
        lens_by_surf[s_f] = (l_num, "front", lens)
        lens_by_surf[s_b] = (l_num, "back", lens)
    glass_mat = Corning7980Material() if params.lenses else None

    for surf_idx, cs in enumerate(chain):
        if surf_idx == 0:
            sys.surfaces.add(
                index=0,
                x=cs["x"],
                y=cs["y"],
                z=cs["z"],
                rx=cs["rx"],
                comment="Wafer (Object)",
            )
        elif surf_idx == len(chain) - 1:
            sys.surfaces.add(
                index=surf_idx,
                x=cs["x"],
                y=cs["y"],
                z=cs["z"],
                rx=cs["rx"],
                comment="DMD (Image)",
            )
        elif surf_idx in lens_by_surf:
            l_num, side, lens_obj = lens_by_surf[surf_idx]
            r_val = float(lens_obj.r1_mm) if side == "front" else float(lens_obj.r2_mm)
            mat = glass_mat if side == "front" else "air"
            if side == "back" and lens_obj.enable_back_asphere:
                sys.surfaces.add(
                    index=surf_idx,
                    surface_type="even_asphere",
                    x=cs["x"],
                    y=cs["y"],
                    z=cs["z"],
                    rx=cs["rx"],
                    radius=r_val,
                    conic=float(lens_obj.conic2),
                    coefficients=[0.0, float(lens_obj.a4_back), float(lens_obj.a6_back), float(lens_obj.a8_back)],
                    material=mat,
                    comment=f"L{l_num}_back_asphere",
                )
            else:
                sys.surfaces.add(
                    index=surf_idx,
                    surface_type="standard",
                    x=cs["x"],
                    y=cs["y"],
                    z=cs["z"],
                    rx=cs["rx"],
                    radius=r_val,
                    conic=0.0,
                    material=mat,
                    comment=f"L{l_num}_{side}",
                )
        elif surf_idx in mirror_by_surf:
            m_num, m = mirror_by_surf[surf_idx]
            is_stop = m_num == params.stop_mirror_index
            common_kwargs = dict(
                index=surf_idx,
                x=cs["x"],
                y=cs["y"],
                z=cs["z"],
                rx=cs["rx"],
                radius=float(m.radius_mm),
                conic=float(m.conic),
                material="mirror",
                is_stop=is_stop,
                comment=f"M{m_num}",
            )
            has_nonzero_poly = bool(np.any(np.abs(m.poly_coeffs) > 0.0))
            norm_val = float(m.norm_radius_mm) if has_nonzero_poly else max(400.0, float(m.norm_radius_mm))
            if params.basis == "Conic" or params.max_poly_order <= 0 or m.poly_coeffs.size == 0:
                sys.surfaces.add(surface_type="standard", **common_kwargs)
            elif params.basis == "Zernike":
                sys.surfaces.add(
                    surface_type="zernike",
                    zernike_type="fringe",
                    norm_radius=norm_val,
                    coefficients=np.asarray(m.poly_coeffs, dtype=float),
                    **common_kwargs,
                )
            elif params.basis == "Chebyshev":
                side = int(round(np.sqrt(m.poly_coeffs.size)))
                coeffs_2d = np.asarray(m.poly_coeffs, dtype=float).reshape(side, side)
                sys.surfaces.add(
                    surface_type="chebyshev",
                    norm_x=norm_val,
                    norm_y=norm_val,
                    coefficients=coeffs_2d,
                    **common_kwargs,
                )
        else:
            comment = "Entry (+z)" if surf_idx == 1 else "Intermediate Image"
            sys.surfaces.add(
                index=surf_idx,
                x=cs["x"],
                y=cs["y"],
                z=cs["z"],
                rx=cs["rx"],
                comment=comment,
            )

    sys.set_aperture(aperture_type="objectNA", value=float(params.na_image))
    sys.fields.set_type(field_type="object_height")

    half_wafer_mm = (params.field_size_um * 1e-3) / 2.0
    sys.fields.add(x=0.0, y=0.0)
    sys.fields.add(x=half_wafer_mm, y=half_wafer_mm)

    sys.wavelengths.add(value=wavelength_nm * 1e-3, is_primary=True)
    for wl_nm in extra_wavelengths_nm:
        sys.wavelengths.add(value=wl_nm * 1e-3, is_primary=False)

    return sys
