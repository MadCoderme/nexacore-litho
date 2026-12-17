"""Parametric 130-180 nm GDSII test vehicle library using gdstk (plus custom .gds loader)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import gdstk
import numpy as np
from matplotlib.path import Path as MplPath

AVAILABLE_LAYOUTS: tuple[str, ...] = (
    "130 nm 6T SRAM Bitcell",
    "220 nm SOI Photonics Directional Coupler",
    "5G SAW IDT (150 nm half-pitch)",
    "45° Routed Bus / Nested L-Bars",
)


def build_gds_library(layout_name: str, violate_45deg_drc: bool = False) -> gdstk.Library:
    """Create a gdstk.Library with real 130-180 nm IC/photonics polygons (in micrometers)."""
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")

    if layout_name == "130 nm 6T SRAM Bitcell":
        # 130 nm Poly gates + Metal-1 rails on 285 nm dense pitch (142.5 nm half-pitch, 155 nm inner spaces)
        for x0 in (-0.350, -0.065, 0.220):
            cell.add(gdstk.rectangle((x0, -0.44), (x0 + 0.130, 0.44), layer=1))
        # Horizontal Metal-1 interconnect bars (130 nm width, 155 nm vertical spaces)
        cell.add(gdstk.rectangle((-0.44, 0.220), (0.44, 0.350), layer=2))
        cell.add(gdstk.rectangle((-0.44, -0.350), (0.44, -0.220), layer=2))
        cell.add(gdstk.rectangle((-0.44, -0.065), (0.44, 0.065), layer=2))
    elif layout_name == "220 nm SOI Photonics Directional Coupler":
        # Two 450 nm waveguides approaching to a 150 nm coupling gap in the center
        # Upper waveguide (poly strip with gentle S-bend)
        w = 0.24  # 240 nm compact coupler arm (fits cleanly in 1.024 um field with 150 nm gap!)
        gap = 0.150
        y_in = 0.5 * (gap + w)
        xs = np.linspace(-0.48, 0.48, 41)
        bend = 0.10 * np.clip((np.abs(xs) - 0.18) / 0.25, 0.0, 1.0) ** 2
        pts_u_top = [(float(x), float(y_in + bend[i] + w / 2.0)) for i, x in enumerate(xs)]
        pts_u_bot = [(float(x), float(y_in + bend[i] - w / 2.0)) for i, x in reversed(list(enumerate(xs)))]
        cell.add(gdstk.Polygon(pts_u_top + pts_u_bot, layer=1))

        pts_l_top = [(float(x), float(-(y_in + bend[i] - w / 2.0))) for i, x in enumerate(xs)]
        pts_l_bot = [(float(x), float(-(y_in + bend[i] + w / 2.0))) for i, x in reversed(list(enumerate(xs)))]
        cell.add(gdstk.Polygon(pts_l_top + pts_l_bot, layer=1))
    elif layout_name == "5G SAW IDT (150 nm half-pitch)":
        # Interdigitated transducer fingers: 150 nm line, 150 nm space (300 nm pitch) + top/bottom busbars
        cd = 0.150
        pitch = 0.300
        # Top and bottom busbars
        cell.add(gdstk.rectangle((-0.46, 0.34), (0.46, 0.46), layer=1))
        cell.add(gdstk.rectangle((-0.46, -0.46), (0.46, -0.34), layer=1))
        for k, x_c in enumerate(np.arange(-0.375, 0.39, pitch)):
            if k % 2 == 0:
                cell.add(gdstk.rectangle((x_c - cd / 2.0, -0.24), (x_c + cd / 2.0, 0.34), layer=1))
            else:
                cell.add(gdstk.rectangle((x_c - cd / 2.0, -0.34), (x_c + cd / 2.0, 0.24), layer=1))
    else:
        if violate_45deg_drc:
            # Deliberate 45-degree DRC violation: 150 nm CD on 280 nm vertical pitch -> sub-106 nm diagonal gap
            cd = 0.150
            for offset in (-0.28, 0.0, 0.28):
                p = gdstk.FlexPath(
                    [(-0.42, offset - 0.14), (-0.10, offset - 0.14), (0.14, offset + 0.10), (0.42, offset + 0.10)],
                    cd,
                    layer=1,
                )
                for poly in p.to_polygons():
                    cell.add(poly)
        else:
            # Foundry-DRC-clean 45-degree routed bus: 120 nm CD on 370 nm vertical pitch
            # -> 370 / sqrt(2) = 261.6 nm diagonal pitch -> 141.6 nm perpendicular gap (>= 140 nm DRC!)
            cd = 0.120
            for offset in (-0.37, 0.0, 0.37):
                p = gdstk.FlexPath(
                    [(-0.44, offset - 0.07), (-0.07, offset - 0.07), (0.07, offset + 0.07), (0.44, offset + 0.07)],
                    cd,
                    layer=1,
                )
                for poly in p.to_polygons():
                    cell.add(poly)

    return lib


def rasterize_gds_cell(
    cell: gdstk.Cell,
    grid_size: int = 256,
    pixel_size_nm: float = 4.0,
) -> np.ndarray:
    """Rasterize a gdstk.Cell onto a 2D binary wafer mask (1.0 = exposed/bright feature, 0.0 = dark)."""
    polys = cell.get_polygons()
    if not polys:
        return np.zeros((grid_size, grid_size), dtype=np.float64)

    # Center polygons around (0, 0) in um
    bbox = cell.bounding_box()
    cx_um = 0.5 * (bbox[0][0] + bbox[1][0]) if bbox is not None else 0.0
    cy_um = 0.5 * (bbox[0][1] + bbox[1][1]) if bbox is not None else 0.0

    px_um = pixel_size_nm * 1e-3
    coords_um = (np.arange(grid_size, dtype=float) - grid_size / 2.0 + 0.5) * px_um
    xx, yy = np.meshgrid(coords_um, coords_um)
    pts = np.column_stack([xx.ravel(), yy.ravel()])

    mask_flat = np.zeros(pts.shape[0], dtype=bool)
    for poly in polys:
        verts = np.asarray(poly.points, dtype=float)
        verts_c = np.column_stack([verts[:, 0] - cx_um, verts[:, 1] - cy_um])
        # Fast bounding-box pre-filter
        xmin, ymin = np.min(verts_c, axis=0)
        xmax, ymax = np.max(verts_c, axis=0)
        cand = (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
        if np.any(cand):
            inside = MplPath(verts_c).contains_points(pts[cand])
            mask_flat[cand] |= inside

    return mask_flat.reshape((grid_size, grid_size)).astype(np.float64)


def load_layout_mask(
    layout_name: str,
    grid_size: int = 256,
    pixel_size_nm: float = 4.0,
    custom_gds_bytes: bytes | None = None,
    violate_45deg_drc: bool = False,
) -> tuple[np.ndarray, bytes]:
    """Return (binary_mask, gds_file_bytes) for a built-in layout or uploaded custom .gds file."""
    if custom_gds_bytes is not None:
        with tempfile.NamedTemporaryFile(suffix=".gds") as tmp:
            tmp.write(custom_gds_bytes)
            tmp.flush()
            lib = gdstk.read_gds(tmp.name)
            top_cells = lib.top_level()
            cell = top_cells[0] if top_cells else lib.cells[0]
            return rasterize_gds_cell(cell, grid_size=grid_size, pixel_size_nm=pixel_size_nm), custom_gds_bytes

    lib = build_gds_library(layout_name, violate_45deg_drc=violate_45deg_drc)
    cell = lib.top_level()[0]
    mask = rasterize_gds_cell(cell, grid_size=grid_size, pixel_size_nm=pixel_size_nm)
    with tempfile.NamedTemporaryFile(suffix=".gds") as tmp:
        lib.write_gds(tmp.name)
        gds_bytes = Path(tmp.name).read_bytes()
    return mask, gds_bytes
