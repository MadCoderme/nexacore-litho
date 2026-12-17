"""PyTorch-accelerated Vector Abbe partially coherent imaging engine for dry 266 nm NA=0.65 lithography."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from b2_sim.common.config import get_project_root

SourceMode = Literal["Conventional", "Annular", "Quasar", "Cross-Quad", "X-Dipole", "Y-Dipole"]
PolarizationMode = Literal["Unpolarized", "TE", "TM", "X-Pol", "Y-Pol"]
ImagingModel = Literal["Vector", "Scalar"]


def get_torch_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def target_spec_b2_zernike_waves(wavelength_nm: float = 266.0, target_rms_nm: float = 10.5) -> np.ndarray:
    """Return a realistic 37-term Fringe Zernike spectrum meeting B2's <13.3 nm (lambda/20) target spec."""
    # Low-order residual astigmatism (Z5, Z6), coma (Z7, Z8), spherical (Z9), trefoil (Z10, Z11)
    raw = np.zeros(37, dtype=np.float64)
    raw[4] = 0.024   # Z5 (0 deg Astig)
    raw[5] = -0.012  # Z6 (45 deg Astig)
    raw[6] = 0.016   # Z7 (X Coma)
    raw[7] = -0.018  # Z8 (Y Coma)
    raw[8] = 0.020   # Z9 (Primary Spherical)
    raw[9] = 0.008   # Z10 (Trefoil)
    raw[10] = -0.007 # Z11
    raw[11] = 0.006  # Z12 (Secondary Astig)
    # Normalize to exact target_rms_nm using analytical Fringe Zernike RMS norms
    norms = np.ones(37, dtype=np.float64)
    norms[3] = 1.0 / np.sqrt(3.0)
    norms[4] = norms[5] = 1.0 / np.sqrt(6.0)
    norms[6] = norms[7] = 1.0 / np.sqrt(8.0)
    norms[8] = 1.0 / np.sqrt(5.0)
    norms[9] = norms[10] = 1.0 / np.sqrt(8.0)
    norms[11] = norms[12] = 1.0 / np.sqrt(10.0)
    cur_rms_nm = float(np.sqrt(np.sum((raw * norms) ** 2))) * wavelength_nm
    if cur_rms_nm > 1e-12:
        raw *= target_rms_nm / cur_rms_nm
    return raw


def load_exp01_zernike_pupil(
    field_idx: int = 4,
    npz_path: Path | None = None,
) -> tuple[np.ndarray, float, bool]:
    """Load Fringe Zernike coefficients (waves) exported by Experiment 1."""
    path = npz_path or (get_project_root() / "artifacts" / "exp01_zernike_pupil.npz")
    if not path.exists():
        return np.zeros(37, dtype=np.float64), 0.0, False
    data = np.load(path)
    zc = np.asarray(data["zernike_coeffs_waves"], dtype=np.float64)
    rms_arr = np.asarray(data["rms_wfe_nm"], dtype=np.float64)
    idx = int(np.clip(field_idx, 0, zc.shape[0] - 1))
    coeffs = np.zeros(37, dtype=np.float64)
    n_copy = min(37, zc.shape[1])
    coeffs[:n_copy] = zc[idx, :n_copy]
    coeffs[:3] = 0.0  # Piston/Tip/Tilt removed
    return coeffs, float(rms_arr[idx]), True


def evaluate_fringe_zernike_map(
    rho_x: np.ndarray,
    rho_y: np.ndarray,
    coeffs_waves: np.ndarray,
) -> np.ndarray:
    """Evaluate full 37-term Fringe Zernike wavefront map (Z4-Z37, in waves) over normalized pupil (rho_x, rho_y).

    Uses Optiland's exact ZernikeFringe definition so reconstructed pupil WFE matches Exp 1 bit-for-bit.
    """
    from optiland.zernike import ZernikeFringe

    c = np.asarray(coeffs_waves, dtype=np.float64)
    if c.size == 0 or not np.any(np.abs(c[3:]) > 0.0):
        return np.zeros_like(rho_x, dtype=np.float64)

    c37 = np.zeros(37, dtype=np.float64)
    n_copy = min(37, c.size)
    c37[:n_copy] = c[:n_copy]
    c37[:3] = 0.0  # Piston (Z1), X-Tilt (Z2), Y-Tilt (Z3) removed

    r = np.hypot(rho_x, rho_y)
    inside = r <= 1.0
    w = np.zeros_like(rho_x, dtype=np.float64)
    if not np.any(inside):
        return w

    rm = r[inside]
    th = np.arctan2(rho_y[inside], rho_x[inside])
    zf = ZernikeFringe(coeffs=c37)
    w[inside] = np.asarray(zf.poly(rm, th), dtype=np.float64)
    return w


def compute_pupil_rms_wfe_nm(
    coeffs_waves: np.ndarray,
    wavelength_nm: float = 266.0,
    n_grid: int = 129,
) -> float:
    """Compute exact area-weighted unit-disk RMS WFE (nm) of a 37-term Fringe Zernike pupil map (Z4-Z37)."""
    c = np.asarray(coeffs_waves, dtype=np.float64)
    if c.size <= 3 or not np.any(np.abs(c[3:]) > 0.0):
        return 0.0
    ax = np.linspace(-1.0, 1.0, n_grid)
    rx, ry = np.meshgrid(ax, ax)
    inside = (rx * rx + ry * ry) <= 1.0
    w_map = evaluate_fringe_zernike_map(rx, ry, c)
    w_in = w_map[inside]
    # Remove any residual numerical Piston/Tip/Tilt on the discrete unit disk
    A = np.column_stack([np.ones_like(w_in), rx[inside], ry[inside]])
    ptt, *_ = np.linalg.lstsq(A, w_in, rcond=None)
    w_ptt = w_in - A @ ptt
    return float(np.sqrt(np.mean(w_ptt**2))) * float(wavelength_nm)


def build_source_pupil(
    source_mode: SourceMode = "X-Dipole",
    sigma_in: float = 0.55,
    sigma_out: float = 0.88,
    opening_angle_deg: float = 35.0,
    n_grid: int = 21,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build discrete Dual-DMD programmable pupil source S(sx, sy).

    Returns (sx_pts, sy_pts, weights, source_map_2d) with sum(weights) == 1.0.
    """
    ax = np.linspace(-1.0, 1.0, n_grid)
    sx_g, sy_g = np.meshgrid(ax, ax)
    r_g = np.sqrt(sx_g**2 + sy_g**2)
    th_deg = np.degrees(np.arctan2(sy_g, sx_g)) % 360.0

    s_out = float(np.clip(sigma_out, 0.02, 0.99))
    s_in = float(np.clip(sigma_in, 0.0, s_out - 0.02)) if source_mode != "Conventional" else 0.0
    half_open = float(np.clip(opening_angle_deg, 5.0, 85.0)) / 2.0

    if source_mode == "Conventional":
        mask = r_g <= s_out
    elif source_mode == "Annular":
        mask = (r_g >= s_in) & (r_g <= s_out)
    elif source_mode == "X-Dipole":
        in_ang = (
            (np.abs(((th_deg + 180.0) % 360.0) - 180.0) <= half_open)
            | (np.abs(th_deg - 180.0) <= half_open)
        )
        mask = (r_g >= s_in) & (r_g <= s_out) & in_ang
    elif source_mode == "Y-Dipole":
        in_ang = (np.abs(th_deg - 90.0) <= half_open) | (np.abs(th_deg - 270.0) <= half_open)
        mask = (r_g >= s_in) & (r_g <= s_out) & in_ang
    elif source_mode == "Cross-Quad":
        # 4 poles at 0, 90, 180, 270 deg (ideal for 45-deg diagonal & Manhattan mixed layouts)
        in_ang = np.zeros_like(r_g, dtype=bool)
        for center_deg in (0.0, 90.0, 180.0, 270.0):
            diff = np.abs(((th_deg - center_deg + 180.0) % 360.0) - 180.0)
            in_ang |= diff <= half_open
        mask = (r_g >= s_in) & (r_g <= s_out) & in_ang
    else:  # Quasar (4 poles at 45, 135, 225, 315 deg)
        in_ang = np.zeros_like(r_g, dtype=bool)
        for center_deg in (45.0, 135.0, 225.0, 315.0):
            diff = np.abs(((th_deg - center_deg + 180.0) % 360.0) - 180.0)
            in_ang |= diff <= half_open
        mask = (r_g >= s_in) & (r_g <= s_out) & in_ang

    if not np.any(mask):
        # Coherent on-axis fallback (e.g. sigma_out -> 0)
        sx_pts = np.array([0.0], dtype=np.float64)
        sy_pts = np.array([0.0], dtype=np.float64)
        weights = np.array([1.0], dtype=np.float64)
        s_map = np.zeros_like(r_g, dtype=np.float64)
        s_map[n_grid // 2, n_grid // 2] = 1.0
        return sx_pts, sy_pts, weights, s_map

    sx_pts = sx_g[mask].astype(np.float64)
    sy_pts = sy_g[mask].astype(np.float64)
    weights = np.full(sx_pts.shape, 1.0 / float(sx_pts.size), dtype=np.float64)
    s_map = mask.astype(np.float64)
    return sx_pts, sy_pts, weights, s_map


class VectorAbbeEngine:
    """Reusable, differentiable PyTorch Vector Abbe partially coherent imaging engine."""

    def __init__(
        self,
        wavelength_nm: float = 266.0,
        na_image: float = 0.65,
        pixel_size_nm: float = 2.0,
        grid_size: int = 256,
        device: torch.device | None = None,
    ) -> None:
        self.wavelength_nm = float(wavelength_nm)
        self.na_image = float(na_image)
        self.pixel_size_nm = float(pixel_size_nm)
        self.grid_size = int(grid_size)
        self.device = device or get_torch_device()

        # Spatial frequency grid normalized by NA / lambda
        freqs = np.fft.fftfreq(self.grid_size, d=self.pixel_size_nm)
        fx, fy = np.meshgrid(freqs, freqs)
        scale = self.wavelength_nm / self.na_image
        self.fx_norm_np = (fx * scale).astype(np.float64)
        self.fy_norm_np = (fy * scale).astype(np.float64)
        self.fx_norm = torch.tensor(self.fx_norm_np, dtype=torch.float32, device=self.device)
        self.fy_norm = torch.tensor(self.fy_norm_np, dtype=torch.float32, device=self.device)
        self._pupil_cache: dict[tuple[Any, ...], tuple[Any, ...] | None] = {}

    def _source_pol_states(
        self,
        sx: float,
        sy: float,
        polarization: PolarizationMode,
    ) -> list[tuple[float, float, float]]:
        """Return list of (ex0, ey0, weight) incident polarization basis vectors for a source point."""
        if polarization == "X-Pol":
            return [(1.0, 0.0, 1.0)]
        if polarization == "Y-Pol":
            return [(0.0, 1.0, 1.0)]
        if polarization == "Unpolarized":
            return [(1.0, 0.0, 0.5), (0.0, 1.0, 0.5)]
        phi_s = float(np.arctan2(sy, sx)) if (sx * sx + sy * sy) > 1e-12 else 0.0
        if polarization == "TE":
            # Azimuthal (s-polarized) perpendicular to radial direction
            return [(-float(np.sin(phi_s)), float(np.cos(phi_s)), 1.0)]
        # TM (radial / p-polarized)
        return [(float(np.cos(phi_s)), float(np.sin(phi_s)), 1.0)]

    def compute_aerial_image_torch(
        self,
        mask_t: torch.Tensor,
        sx_pts: np.ndarray,
        sy_pts: np.ndarray,
        weights: np.ndarray,
        defocus_nm: float = 0.0,
        polarization: PolarizationMode = "Unpolarized",
        imaging_model: ImagingModel = "Vector",
        zernike_coeffs_waves: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Differentiable PyTorch Vector Abbe forward model returning 2D aerial intensity (H, W)."""
        mask_fft = torch.fft.fft2(mask_t.to(dtype=torch.complex64, device=self.device))
        aerial = torch.zeros((self.grid_size, self.grid_size), dtype=torch.float32, device=self.device)
        na = self.na_image
        wl = self.wavelength_nm

        has_zernike = zernike_coeffs_waves is not None and bool(np.any(np.abs(zernike_coeffs_waves) > 0.0))
        z_key = (
            np.asarray(zernike_coeffs_waves, dtype=np.float64).round(9).tobytes()
            if has_zernike
            else b""
        )
        dz_key = round(float(defocus_nm), 6)

        for sx, sy, w_s in zip(sx_pts, sy_pts, weights):
            cache_key = (round(float(sx), 7), round(float(sy), 7), dz_key, imaging_model, z_key)
            if cache_key in self._pupil_cache:
                cached = self._pupil_cache[cache_key]
            else:
                px = self.fx_norm + float(sx)
                py = self.fy_norm + float(sy)
                r2 = px * px + py * py
                inside = r2 <= 1.0
                if not bool(torch.any(inside)):
                    self._pupil_cache[cache_key] = None
                    cached = None
                else:
                    r2_safe = torch.where(inside, r2, torch.zeros_like(r2))
                    na2_r2 = torch.clamp((na * na) * r2_safe, max=0.9999)
                    cos_th = torch.sqrt(1.0 - na2_r2)
                    sin_th = torch.sqrt(na2_r2)

                    # High-NA defocus OPD (exact spherical phase) + optional Zernike pupil map
                    phase = (2.0 * np.pi / wl) * float(defocus_nm) * (cos_th - 1.0)
                    if has_zernike:
                        w_z_np = evaluate_fringe_zernike_map(
                            self.fx_norm_np + float(sx),
                            self.fy_norm_np + float(sy),
                            zernike_coeffs_waves,  # type: ignore[arg-type]
                        )
                        phase = phase + (2.0 * np.pi) * torch.tensor(w_z_np, dtype=torch.float32, device=self.device)

                    # Radiometric obliquity factor sqrt(cos(theta_obj)/cos(theta_img)) ~ 1 / sqrt(cos_th)
                    obliq = torch.rsqrt(torch.clamp(cos_th, min=0.25)) if imaging_model == "Vector" else torch.ones_like(cos_th)
                    pupil = torch.where(inside, obliq, torch.zeros_like(obliq)) * torch.exp(1j * phase.to(torch.complex64))

                    if imaging_model == "Scalar":
                        cached = (pupil, None, None, None, None, None)
                    else:
                        # Richards-Wolf vector polarization rotation tensor
                        r_safe = torch.sqrt(torch.clamp(r2_safe, min=1e-12))
                        cos_phi = torch.where(r2_safe > 1e-12, px / r_safe, torch.ones_like(px))
                        sin_phi = torch.where(r2_safe > 1e-12, py / r_safe, torch.zeros_like(py))
                        one_m_cos = 1.0 - cos_th

                        m_xx = 1.0 - one_m_cos * (cos_phi * cos_phi)
                        m_xy = -one_m_cos * (sin_phi * cos_phi)
                        m_yy = 1.0 - one_m_cos * (sin_phi * sin_phi)
                        m_zx = -sin_th * cos_phi
                        m_zy = -sin_th * sin_phi
                        cached = (pupil, m_xx, m_xy, m_yy, m_zx, m_zy)
                    self._pupil_cache[cache_key] = cached

            if cached is None:
                continue
            pupil, m_xx, m_xy, m_yy, m_zx, m_zy = cached
            spec_p = mask_fft * pupil

            if imaging_model == "Scalar":
                e_img = torch.fft.ifft2(spec_p)
                aerial = aerial + float(w_s) * (e_img.real**2 + e_img.imag**2)
                continue

            for ex0, ey0, w_p in self._source_pol_states(float(sx), float(sy), polarization):
                ex_f = spec_p * (ex0 * m_xx + ey0 * m_xy)
                ey_f = spec_p * (ex0 * m_xy + ey0 * m_yy)
                ez_f = spec_p * (ex0 * m_zx + ey0 * m_zy)

                ex_i = torch.fft.ifft2(ex_f)
                ey_i = torch.fft.ifft2(ey_f)
                ez_i = torch.fft.ifft2(ez_f)
                inten = (
                    (ex_i.real**2 + ex_i.imag**2)
                    + (ey_i.real**2 + ey_i.imag**2)
                    + (ez_i.real**2 + ez_i.imag**2)
                )
                aerial = aerial + float(w_s * w_p) * inten

        return aerial

    def compute_aerial_image(
        self,
        mask: np.ndarray,
        source_mode: SourceMode = "X-Dipole",
        sigma_in: float = 0.55,
        sigma_out: float = 0.88,
        opening_angle_deg: float = 35.0,
        defocus_nm: float = 0.0,
        polarization: PolarizationMode = "Unpolarized",
        imaging_model: ImagingModel = "Vector",
        zernike_coeffs_waves: np.ndarray | None = None,
        source_grid_n: int = 15,
    ) -> np.ndarray:
        """Compute 2D aerial image (NumPy float64 array) for the given binary/grayscale mask."""
        sx_pts, sy_pts, weights, _ = build_source_pupil(
            source_mode=source_mode,
            sigma_in=sigma_in,
            sigma_out=sigma_out,
            opening_angle_deg=opening_angle_deg,
            n_grid=source_grid_n,
        )
        with torch.no_grad():
            mask_t = torch.tensor(mask, dtype=torch.float32, device=self.device)
            aerial_t = self.compute_aerial_image_torch(
                mask_t=mask_t,
                sx_pts=sx_pts,
                sy_pts=sy_pts,
                weights=weights,
                defocus_nm=defocus_nm,
                polarization=polarization,
                imaging_model=imaging_model,
                zernike_coeffs_waves=zernike_coeffs_waves,
            )
        return aerial_t.detach().cpu().numpy().astype(np.float64)
