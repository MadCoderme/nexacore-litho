"""Universal chip design loader (Built-in library, GDSII/OASIS, SVG, PNG/JPG/BMP) with public guardrails."""

from __future__ import annotations

import io
import re
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import gdstk
import numpy as np
from matplotlib.path import Path as MplPath
from PIL import Image, UnidentifiedImageError
from svgpathtools import parse_path

from b2_sim.common.gds_library import build_gds_library

MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB public cap
MAX_ROI_POLYGONS: int = 50_000

BUILTIN_DESIGN_SPECS: dict[str, dict[str, Any]] = {
    "SKY130 / 130 nm 6T SRAM Bitcell": {
        "window_width_um": 1.024,
        "recommended_min_cd_nm": 130.0,
        "recommended_source_mode": "Quasar",
        "notes": "130 nm Poly + Metal-1 crossed lattice (1 fg / 4 inner contact holes, 285 nm pitch).",
    },
    "IHP SG13G2 Metal-1 Inverter": {
        "window_width_um": 1.280,
        "recommended_min_cd_nm": 140.0,
        "recommended_source_mode": "Quasar",
        "notes": "140 nm CMOS standard-cell inverter Metal-1 rails + gate bars.",
    },
    "45° Routed Bus (DRC-Clean 140 nm)": {
        "window_width_um": 1.024,
        "recommended_min_cd_nm": 120.0,
        "recommended_source_mode": "Annular",
        "notes": "Three parallel 45-degree routed buses obeying >=140 nm diagonal DRC spacing.",
    },
    "45° Routed Bus (DRC-Violation 106 nm)": {
        "window_width_um": 1.024,
        "recommended_min_cd_nm": 106.0,
        "recommended_source_mode": "Annular",
        "notes": "Deliberate 45-degree DRC stress test (106 nm perpendicular gap triggers bridging).",
    },
    "5G SAW IDT (150 nm half-pitch)": {
        "window_width_um": 1.024,
        "recommended_min_cd_nm": 150.0,
        "recommended_source_mode": "X-Dipole",
        "notes": "5G surface-acoustic-wave interdigitated transducer (150 nm L/S + busbars).",
    },
    "SOI Photonics Directional Coupler (150 nm gap)": {
        "window_width_um": 1.024,
        "recommended_min_cd_nm": 150.0,
        "recommended_source_mode": "Annular",
        "notes": "220 nm SOI dual-waveguide coupler approaching 150 nm central coupling gap.",
    },
    "2.0 µm Microfluidic T-Junction": {
        "window_width_um": 12.0,
        "recommended_min_cd_nm": 2000.0,
        "recommended_source_mode": "Conventional",
        "notes": "2.0 um microfluidic droplet T-junction with flow chambers (printable on 405 nm Edu).",
    },
    "1.5 µm Biosensor IDT": {
        "window_width_um": 14.0,
        "recommended_min_cd_nm": 1500.0,
        "recommended_source_mode": "Conventional",
        "notes": "1.5 um pitch electrochemical biosensor interdigitated electrodes.",
    },
    "NE555 Timer IC (Comparator + Flip-Flop M1)": {
        "window_width_um": 1.92,
        "recommended_min_cd_nm": 140.0,
        "recommended_source_mode": "Quasar",
        "notes": "555 timer mixed-signal core: 5kΩ resistor ladder, dual diff-pair comparator transistors & SR latch network (140-150 nm CD).",
    },
    "74LS08 Quad 2-Input AND Gate IC": {
        "window_width_um": 1.92,
        "recommended_min_cd_nm": 140.0,
        "recommended_source_mode": "Quasar",
        "notes": "2×2 quad 2-input AND gate transistor array (NAND + inverter PMOS/NMOS gate networks, 140-150 nm CD).",
    },
}

BUILTIN_DESIGN_NAMES: tuple[str, ...] = tuple(BUILTIN_DESIGN_SPECS.keys())


@dataclass
class DesignSpec:
    name: str
    source_kind: Literal["builtin", "gds", "oas", "svg", "raster"]
    target_mask: np.ndarray
    window_width_um: float
    pixel_size_nm: float
    recommended_min_cd_nm: float
    recommended_source_mode: str = "Quasar"
    cell_name: str = "TOP"
    layer_datatype: tuple[int, int] | None = None
    polygon_count: int = 0
    gds_bytes: bytes | None = None
    notes: str = ""


def _validate_upload_bytes(raw_bytes: bytes, filename: str) -> None:
    if not raw_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty (0 bytes).")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        mb = len(raw_bytes) / (1024.0 * 1024.0)
        raise ValueError(
            f"Uploaded file '{filename}' is {mb:.2f} MB, exceeding the 10.0 MB public upload limit."
        )


def mask_to_gds_bytes(
    mask: np.ndarray,
    pixel_size_nm: float,
    cell_name: str = "EXPORT_MASK",
    layer: int = 1,
    threshold: float = 0.5,
) -> bytes:
    """Run-length encode a 2D binary mask into clean GDSII rectangles and return .gds bytes."""
    arr = np.asarray(mask, dtype=np.float64) >= float(threshold)
    h, w = arr.shape
    px_um = float(pixel_size_nm) * 1e-3

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell(cell_name or "EXPORT_MASK")

    for r in range(h):
        row = arr[r]
        if not np.any(row):
            continue
        padded = np.concatenate([[False], row, [False]])
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        y0 = (r - h / 2.0) * px_um
        y1 = (r + 1 - h / 2.0) * px_um
        for c0, c1 in zip(starts, ends):
            x0 = (c0 - w / 2.0) * px_um
            x1 = (c1 - w / 2.0) * px_um
            cell.add(gdstk.rectangle((float(x0), float(y0)), (float(x1), float(y1)), layer=int(layer)))

    with tempfile.NamedTemporaryFile(suffix=".gds") as tmp:
        lib.write_gds(tmp.name)
        return Path(tmp.name).read_bytes()


def rasterize_polygons_roi(
    polygons_xy: list[np.ndarray],
    center_um: tuple[float, float] = (0.0, 0.0),
    window_width_um: float = 2.0,
    grid_size: int = 128,
    invert_polarity: bool = False,
) -> tuple[np.ndarray, int]:
    """Rasterize 2D polygons within [cx +- W/2, cy +- W/2] onto a binary mask."""
    cx, cy = float(center_um[0]), float(center_um[1])
    half_w = 0.5 * float(window_width_um)
    roi_xmin, roi_xmax = cx - half_w, cx + half_w
    roi_ymin, roi_ymax = cy - half_w, cy + half_w

    in_roi: list[np.ndarray] = []
    for verts in polygons_xy:
        v = np.asarray(verts, dtype=np.float64)
        if v.ndim != 2 or v.shape[0] < 3:
            continue
        xmin, ymin = float(np.min(v[:, 0])), float(np.min(v[:, 1]))
        xmax, ymax = float(np.max(v[:, 0])), float(np.max(v[:, 1]))
        if xmax < roi_xmin or xmin > roi_xmax or ymax < roi_ymin or ymin > roi_ymax:
            continue
        in_roi.append(v)

    if len(in_roi) > MAX_ROI_POLYGONS:
        raise ValueError(
            f"Selected ROI contains {len(in_roi):,} polygons (limit: {MAX_ROI_POLYGONS:,}). "
            "Reduce the Physical Window Width or filter to a single GDS layer."
        )

    px_um = float(window_width_um) / float(grid_size)
    ax = (np.arange(grid_size, dtype=np.float64) - grid_size / 2.0 + 0.5) * px_um
    xx, yy = np.meshgrid(ax + cx, ax + cy)
    pts = np.column_stack([xx.ravel(), yy.ravel()])

    mask_flat = np.zeros(pts.shape[0], dtype=bool)
    for v in in_roi:
        xmin, ymin = float(np.min(v[:, 0])), float(np.min(v[:, 1]))
        xmax, ymax = float(np.max(v[:, 0])), float(np.max(v[:, 1]))
        cand = (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
        if np.any(cand):
            mask_flat[cand] |= MplPath(v).contains_points(pts[cand])

    mask = mask_flat.reshape((grid_size, grid_size)).astype(np.float64)
    if invert_polarity:
        mask = 1.0 - mask
    return mask, len(in_roi)


def _estimate_cd_from_mask(mask: np.ndarray, pixel_size_nm: float) -> float:
    """Estimate characteristic minimum bright feature width (nm) via horizontal/vertical run lengths."""
    b = mask >= 0.5
    if not np.any(b) or np.all(b):
        return float(max(pixel_size_nm * 4.0, 50.0))
    runs: list[int] = []
    for axis_arr in (b, b.T):
        for r in range(axis_arr.shape[0]):
            row = axis_arr[r]
            if not np.any(row):
                continue
            p = np.concatenate([[False], row, [False]])
            d = np.diff(p.astype(np.int8))
            s = np.where(d == 1)[0]
            e = np.where(d == -1)[0]
            lengths = e - s
            # Exclude border-touching bus spans covering nearly the full grid
            valid = lengths[(lengths >= 2) & (lengths < int(0.75 * axis_arr.shape[1]))]
            if valid.size > 0:
                runs.append(int(np.min(valid)))
    if not runs:
        return float(max(pixel_size_nm * 8.0, 100.0))
    return float(max(20.0, np.percentile(runs, 10) * pixel_size_nm))


def _build_extended_builtin_library(name: str) -> gdstk.Library:
    """Return gdstk.Library for all 8 built-in open-silicon & microfab test vehicles."""
    if name == "SKY130 / 130 nm 6T SRAM Bitcell":
        return build_gds_library("130 nm 6T SRAM Bitcell")
    if name == "45° Routed Bus (DRC-Clean 140 nm)":
        return build_gds_library("45° Routed Bus / Nested L-Bars", violate_45deg_drc=False)
    if name == "45° Routed Bus (DRC-Violation 106 nm)":
        return build_gds_library("45° Routed Bus / Nested L-Bars", violate_45deg_drc=True)
    if name == "5G SAW IDT (150 nm half-pitch)":
        return build_gds_library("5G SAW IDT (150 nm half-pitch)")
    if name == "SOI Photonics Directional Coupler (150 nm gap)":
        return build_gds_library("220 nm SOI Photonics Directional Coupler")

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")

    if name == "IHP SG13G2 Metal-1 Inverter":
        # Top/bottom VDD & VSS power rails + 2 poly gate stripes + output strap (140 nm CD, >=160 nm spaces)
        cell.add(gdstk.rectangle((-0.54, 0.38), (0.54, 0.54), layer=8))   # VDD
        cell.add(gdstk.rectangle((-0.54, -0.54), (0.54, -0.38), layer=8)) # VSS
        cell.add(gdstk.rectangle((-0.34, -0.22), (-0.18, 0.22), layer=6)) # Poly/M1 gate A
        cell.add(gdstk.rectangle((0.18, -0.22), (0.34, 0.22), layer=6))   # Poly/M1 gate B
        cell.add(gdstk.rectangle((-0.07, -0.38), (0.07, 0.38), layer=8))  # Central inverter output bar
    elif name == "2.0 µm Microfluidic T-Junction":
        # Main horizontal 2.0 um wide channel + 2.0 um side injection branch
        cell.add(gdstk.rectangle((-5.2, -1.0), (5.2, 1.0), layer=1))
        cell.add(gdstk.rectangle((-1.0, 1.0), (1.0, 5.2), layer=1))
    elif name == "1.5 µm Biosensor IDT":
        # Two collector pads + 4 interdigitated 1.5 um fingers (3.0 um pitch)
        cell.add(gdstk.rectangle((-6.0, 4.0), (6.0, 5.8), layer=1))
        cell.add(gdstk.rectangle((-6.0, -5.8), (6.0, -4.0), layer=1))
        for k, xc in enumerate((-4.5, -1.5, 1.5, 4.5)):
            if k % 2 == 0:
                cell.add(gdstk.rectangle((xc - 0.75, -2.2), (xc + 0.75, 4.0), layer=1))
            else:
                cell.add(gdstk.rectangle((xc - 0.75, -4.0), (xc + 0.75, 2.2), layer=1))
    elif name == "NE555 Timer IC (Comparator + Flip-Flop M1)":
        # Outer VCC / GND power rails (160 nm wide)
        cell.add(gdstk.rectangle((-0.88, 0.72), (0.88, 0.88), layer=8))
        cell.add(gdstk.rectangle((-0.88, -0.88), (0.88, -0.72), layer=8))
        # Left: 5kOhm-5kOhm-5kOhm serpentine voltage-divider resistor ladder (150 nm trace, 180 nm pitch/space)
        cell.add(gdstk.rectangle((-0.86, 0.36), (-0.48, 0.51), layer=6))
        cell.add(gdstk.rectangle((-0.86, 0.03), (-0.71, 0.51), layer=6))
        cell.add(gdstk.rectangle((-0.86, 0.03), (-0.48, 0.18), layer=6))
        cell.add(gdstk.rectangle((-0.63, -0.30), (-0.48, 0.18), layer=6))
        cell.add(gdstk.rectangle((-0.86, -0.30), (-0.48, -0.15), layer=6))
        cell.add(gdstk.rectangle((-0.86, -0.54), (-0.71, -0.15), layer=6))
        # Center: Upper & Lower Differential Comparator Transistor Pairs (active + crossed poly gates)
        for y_sign in (1.0, -1.0):
            y_act = 0.34 if y_sign > 0 else -0.49
            cell.add(gdstk.rectangle((-0.28, y_act), (0.28, y_act + 0.15), layer=2))  # Diff-pair active
            cell.add(gdstk.rectangle((-0.18, y_act - 0.10), (-0.04, y_act + 0.25), layer=6))  # Gate +
            cell.add(gdstk.rectangle((0.06, y_act - 0.10), (0.20, y_act + 0.25), layer=6))   # Gate -
        # Central THRES / TRIG reference bus (180 nm clearance from comparators)
        cell.add(gdstk.rectangle((-0.28, -0.075), (0.28, 0.075), layer=8))
        # Right: SR Flip-Flop cross-coupled transistor network + Discharge/Output driver (170 nm space)
        cell.add(gdstk.rectangle((0.36, 0.24), (0.64, 0.39), layer=2))   # Upper latch active
        cell.add(gdstk.rectangle((0.36, -0.39), (0.64, -0.24), layer=2)) # Lower latch active
        cell.add(gdstk.rectangle((0.42, -0.52), (0.56, 0.52), layer=6))  # Coupled latch poly gate
        cell.add(gdstk.rectangle((0.73, -0.52), (0.88, 0.52), layer=8))  # Output driver stage
    elif name == "74LS08 Quad 2-Input AND Gate IC":
        # Shared VCC / GND outer rails + central logic power spine
        cell.add(gdstk.rectangle((-0.88, 0.72), (0.88, 0.88), layer=8))
        cell.add(gdstk.rectangle((-0.88, -0.88), (0.88, -0.72), layer=8))
        cell.add(gdstk.rectangle((-0.88, -0.075), (0.88, 0.075), layer=8))
        # 2x2 Quad 2-input AND Gate Transistor Networks (each = NAND pair + Inverter stage, 150 nm spaces)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                x0 = 0.10 if sx > 0 else -0.88
                y_mid = 0.40 if sy > 0 else -0.40
                # PMOS / NMOS active diffusion bar (150 nm tall)
                cell.add(gdstk.rectangle((x0, y_mid - 0.075), (x0 + 0.78, y_mid + 0.075), layer=2))
                # Input A gate, Input B gate, and Inverter stage gate (140 nm wide, 150 nm gaps)
                cell.add(gdstk.rectangle((x0 + 0.04, y_mid - 0.18), (x0 + 0.18, y_mid + 0.18), layer=6))
                cell.add(gdstk.rectangle((x0 + 0.33, y_mid - 0.18), (x0 + 0.47, y_mid + 0.18), layer=6))
                cell.add(gdstk.rectangle((x0 + 0.62, y_mid - 0.18), (x0 + 0.76, y_mid + 0.18), layer=6))
    else:
        raise ValueError(f"Unknown built-in design '{name}'. Available: {BUILTIN_DESIGN_NAMES}")

    return lib


def load_builtin_design(
    name: str,
    grid_size: int = 128,
    invert_polarity: bool = False,
) -> DesignSpec:
    """Load one of the built-in Open-Silicon / Microfab parametric designs."""
    if name not in BUILTIN_DESIGN_SPECS:
        raise ValueError(f"Unknown built-in design '{name}'. Available: {BUILTIN_DESIGN_NAMES}")
    meta = BUILTIN_DESIGN_SPECS[name]
    w_um = float(meta["window_width_um"])
    px_nm = (w_um * 1000.0) / float(grid_size)

    lib = _build_extended_builtin_library(name)
    cell = lib.top_level()[0]
    polys = [np.asarray(p.points, dtype=np.float64) for p in cell.get_polygons()]
    mask, poly_cnt = rasterize_polygons_roi(
        polys,
        center_um=(0.0, 0.0),
        window_width_um=w_um,
        grid_size=grid_size,
        invert_polarity=invert_polarity,
    )
    with tempfile.NamedTemporaryFile(suffix=".gds") as tmp:
        lib.write_gds(tmp.name)
        gds_bytes = Path(tmp.name).read_bytes()

    return DesignSpec(
        name=name,
        source_kind="builtin",
        target_mask=mask,
        window_width_um=w_um,
        pixel_size_nm=px_nm,
        recommended_min_cd_nm=float(meta["recommended_min_cd_nm"]),
        recommended_source_mode=str(meta["recommended_source_mode"]),
        cell_name=cell.name,
        layer_datatype=None,
        polygon_count=poly_cnt,
        gds_bytes=gds_bytes,
        notes=str(meta["notes"]),
    )


def _read_gdstk_library(raw_bytes: bytes, filename: str) -> gdstk.Library:
    _validate_upload_bytes(raw_bytes, filename)
    ext = Path(filename).suffix.lower()
    if ext not in {".gds", ".gdsii", ".oas", ".oasis"}:
        raise ValueError(f"Unsupported layout extension '{ext}'. Expected .gds, .gdsii, or .oas.")
    suffix = ".oas" if ext in {".oas", ".oasis"} else ".gds"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp.flush()
        try:
            if suffix == ".oas":
                return gdstk.read_oas(tmp.name)
            return gdstk.read_gds(tmp.name)
        except Exception as exc:
            raise ValueError(f"Failed to parse {suffix.upper()} file '{filename}': {exc}") from exc


def inspect_gds_oas_bytes(raw_bytes: bytes, filename: str) -> dict[str, Any]:
    """Inspect cell hierarchy, bounding boxes, and layer/datatype pairs inside a GDSII/OASIS upload."""
    lib = _read_gdstk_library(raw_bytes, filename)
    if not lib.cells:
        raise ValueError(f"File '{filename}' contains zero cells.")

    top_cells = lib.top_level()
    default_cell = top_cells[0].name if top_cells else lib.cells[0].name
    cell_names = [c.name for c in lib.cells]

    layers_by_cell: dict[str, list[tuple[int, int]]] = {}
    bbox_by_cell: dict[str, tuple[float, float, float, float]] = {}
    for cell in lib.cells:
        polys = cell.get_polygons(depth=None)
        lds = sorted({(int(p.layer), int(p.datatype)) for p in polys})
        layers_by_cell[cell.name] = lds
        bb = cell.bounding_box()
        if bb is not None:
            bbox_by_cell[cell.name] = (float(bb[0][0]), float(bb[0][1]), float(bb[1][0]), float(bb[1][1]))
        else:
            bbox_by_cell[cell.name] = (-0.5, -0.5, 0.5, 0.5)

    return {
        "cell_names": cell_names,
        "default_cell": default_cell,
        "layers_by_cell": layers_by_cell,
        "bbox_um_by_cell": bbox_by_cell,
    }


def load_gds_oas_design(
    raw_bytes: bytes,
    filename: str,
    cell_name: str | None = None,
    layer_filter: tuple[int, int] | None = None,
    roi_center_um: tuple[float, float] | None = None,
    window_width_um: float = 2.0,
    grid_size: int = 128,
    invert_polarity: bool = False,
) -> DesignSpec:
    """Parse uploaded .gds/.gdsii/.oas bytes cleanly within ROI and polygon guardrails."""
    lib = _read_gdstk_library(raw_bytes, filename)
    if not lib.cells:
        raise ValueError(f"Layout '{filename}' contains zero cells.")

    cell_map = {c.name: c for c in lib.cells}
    if cell_name and cell_name in cell_map:
        cell = cell_map[cell_name]
    else:
        top = lib.top_level()
        cell = top[0] if top else lib.cells[0]

    all_polys = cell.get_polygons(depth=None)
    if layer_filter is not None:
        lay, dt = int(layer_filter[0]), int(layer_filter[1])
        raw_polys = [p for p in all_polys if int(p.layer) == lay and int(p.datatype) == dt]
    else:
        raw_polys = all_polys

    polys = [np.asarray(p.points, dtype=np.float64) for p in raw_polys]
    if not polys:
        raise ValueError(f"No polygons found in cell '{cell.name}' (layer filter={layer_filter}).")

    if roi_center_um is None:
        bb = cell.bounding_box()
        if bb is not None:
            cx = 0.5 * (float(bb[0][0]) + float(bb[1][0]))
            cy = 0.5 * (float(bb[0][1]) + float(bb[1][1]))
        else:
            cx, cy = 0.0, 0.0
    else:
        cx, cy = float(roi_center_um[0]), float(roi_center_um[1])

    mask, poly_cnt = rasterize_polygons_roi(
        polys,
        center_um=(cx, cy),
        window_width_um=float(window_width_um),
        grid_size=int(grid_size),
        invert_polarity=invert_polarity,
    )
    if poly_cnt == 0:
        raise ValueError(
            f"Zero polygons intersect the selected {window_width_um:.2f} um ROI at ({cx:.2f}, {cy:.2f}) um. "
            "Adjust ROI center or widen Window Width."
        )

    px_nm = (float(window_width_um) * 1000.0) / float(grid_size)
    est_cd = _estimate_cd_from_mask(mask, px_nm)
    kind: Literal["gds", "oas"] = "oas" if Path(filename).suffix.lower() in {".oas", ".oasis"} else "gds"

    return DesignSpec(
        name=Path(filename).stem,
        source_kind=kind,
        target_mask=mask,
        window_width_um=float(window_width_um),
        pixel_size_nm=px_nm,
        recommended_min_cd_nm=est_cd,
        recommended_source_mode="Quasar" if est_cd <= 220.0 else "Annular",
        cell_name=cell.name,
        layer_datatype=layer_filter,
        polygon_count=poly_cnt,
        gds_bytes=mask_to_gds_bytes(mask, px_nm, cell_name=cell.name),
        notes=f"Uploaded {kind.upper()} cell '{cell.name}', ROI ({cx:.2f}, {cy:.2f}) um, {poly_cnt} polygons.",
    )


def _parse_transform_translate_scale(tf_str: str | None) -> tuple[float, float, float, float]:
    """Minimal safe parser for SVG translate(tx, ty) and scale(sx, sy)."""
    tx, ty, sx, sy = 0.0, 0.0, 1.0, 1.0
    if not tf_str:
        return tx, ty, sx, sy
    m_tr = re.search(r"translate\(\s*([^,\s)]+)(?:[,\s]+([^)\s]+))?\s*\)", tf_str)
    if m_tr:
        tx = float(m_tr.group(1))
        ty = float(m_tr.group(2) or 0.0)
    m_sc = re.search(r"scale\(\s*([^,\s)]+)(?:[,\s]+([^)\s]+))?\s*\)", tf_str)
    if m_sc:
        sx = float(m_sc.group(1))
        sy = float(m_sc.group(2) or sx)
    return tx, ty, sx, sy


def _extract_svg_polygons(root: ET.Element) -> list[np.ndarray]:
    """Convert basic SVG vector shapes (<rect>, <circle>, <ellipse>, <polygon>, <path>) to 2D polygons."""
    polys: list[np.ndarray] = []

    def _walk(elem: ET.Element, tx0: float, ty0: float, sx0: float, sy0: float) -> None:
        tag = elem.tag.split("}")[-1].lower()
        dtx, dty, dsx, dsy = _parse_transform_translate_scale(elem.attrib.get("transform"))
        tx, ty = tx0 + sx0 * dtx, ty0 + sy0 * dty
        sx, sy = sx0 * dsx, sy0 * dsy

        def _xform(pts: np.ndarray) -> np.ndarray:
            return np.column_stack([pts[:, 0] * sx + tx, pts[:, 1] * sy + ty])

        if tag == "rect":
            x = float(elem.attrib.get("x", 0.0))
            y = float(elem.attrib.get("y", 0.0))
            w = float(elem.attrib.get("width", 0.0))
            h = float(elem.attrib.get("height", 0.0))
            if w > 0 and h > 0:
                polys.append(_xform(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)))
        elif tag == "circle":
            cx = float(elem.attrib.get("cx", 0.0))
            cy = float(elem.attrib.get("cy", 0.0))
            r = float(elem.attrib.get("r", 0.0))
            if r > 0:
                th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
                polys.append(_xform(np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th)])))
        elif tag == "ellipse":
            cx = float(elem.attrib.get("cx", 0.0))
            cy = float(elem.attrib.get("cy", 0.0))
            rx = float(elem.attrib.get("rx", 0.0))
            ry = float(elem.attrib.get("ry", 0.0))
            if rx > 0 and ry > 0:
                th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
                polys.append(_xform(np.column_stack([cx + rx * np.cos(th), cy + ry * np.sin(th)])))
        elif tag in {"polygon", "polyline"}:
            nums = [float(v) for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", elem.attrib.get("points", ""))]
            if len(nums) >= 6:
                pts = np.asarray(nums[: 2 * (len(nums) // 2)], dtype=np.float64).reshape(-1, 2)
                polys.append(_xform(pts))
        elif tag == "path":
            d_str = elem.attrib.get("d", "").strip()
            if d_str:
                path_obj = parse_path(d_str)
                # Split subpaths cleanly when disconnected
                sub_pts: list[tuple[float, float]] = []
                for seg in path_obj:
                    n_s = 12 if seg.__class__.__name__ != "Line" else 2
                    ts = np.linspace(0.0, 1.0, n_s)
                    if sub_pts:
                        start_pt = seg.start
                        if abs(start_pt.real - sub_pts[-1][0]) + abs(start_pt.imag - sub_pts[-1][1]) > 1e-3:
                            if len(sub_pts) >= 3:
                                polys.append(_xform(np.asarray(sub_pts, dtype=np.float64)))
                            sub_pts = []
                    for t in ts:
                        z = seg.point(float(t))
                        sub_pts.append((float(z.real), float(z.imag)))
                if len(sub_pts) >= 3:
                    polys.append(_xform(np.asarray(sub_pts, dtype=np.float64)))

        for child in elem:
            _walk(child, tx, ty, sx, sy)

    _walk(root, 0.0, 0.0, 1.0, 1.0)
    return polys


def load_svg_design(
    raw_bytes: bytes,
    filename: str = "upload.svg",
    window_width_um: float = 2.0,
    grid_size: int = 128,
    invert_polarity: bool = False,
) -> DesignSpec:
    """Safely parse a vector .svg file in pure Python and map it onto a wafer litho window."""
    _validate_upload_bytes(raw_bytes, filename)
    try:
        root = ET.fromstring(raw_bytes.decode("utf-8", errors="replace"))
    except ET.ParseError as exc:
        raise ValueError(f"Invalid SVG XML in '{filename}': {exc}") from exc

    polys = _extract_svg_polygons(root)
    if not polys:
        raise ValueError(f"No drawable SVG shapes (<rect>, <path>, <polygon>, <circle>) found in '{filename}'.")

    # Normalize SVG shapes into centered [-0.42*W, +0.42*W] um preserving aspect ratio & Y-up orientation
    all_pts = np.vstack(polys)
    xmin, ymin = np.min(all_pts, axis=0)
    xmax, ymax = np.max(all_pts, axis=0)
    span = max(1e-6, float(xmax - xmin), float(ymax - ymin))
    cx_svg = 0.5 * (xmin + xmax)
    cy_svg = 0.5 * (ymin + ymax)
    scale = (0.84 * float(window_width_um)) / span

    scaled_polys: list[np.ndarray] = []
    for p in polys:
        nx = (p[:, 0] - cx_svg) * scale
        ny = -(p[:, 1] - cy_svg) * scale  # flip SVG Y-down to wafer Y-up
        scaled_polys.append(np.column_stack([nx, ny]))

    mask, poly_cnt = rasterize_polygons_roi(
        scaled_polys,
        center_um=(0.0, 0.0),
        window_width_um=float(window_width_um),
        grid_size=int(grid_size),
        invert_polarity=invert_polarity,
    )
    px_nm = (float(window_width_um) * 1000.0) / float(grid_size)
    est_cd = _estimate_cd_from_mask(mask, px_nm)

    return DesignSpec(
        name=Path(filename).stem,
        source_kind="svg",
        target_mask=mask,
        window_width_um=float(window_width_um),
        pixel_size_nm=px_nm,
        recommended_min_cd_nm=est_cd,
        recommended_source_mode="Quasar" if est_cd <= 220.0 else "Conventional",
        cell_name="SVG_TOP",
        polygon_count=poly_cnt,
        gds_bytes=mask_to_gds_bytes(mask, px_nm, cell_name="SVG_TOP"),
        notes=f"Pure-Python SVG vector import ({poly_cnt} shapes) scaled to {window_width_um:.2f} um.",
    )


def load_raster_design(
    raw_bytes: bytes,
    filename: str = "upload.png",
    window_width_um: float = 2.0,
    grid_size: int = 128,
    threshold: float = 0.5,
    invert_polarity: bool = False,
) -> DesignSpec:
    """Safely parse PNG/JPG/BMP raster layout artwork into a binary lithographic target + .gds export."""
    _validate_upload_bytes(raw_bytes, filename)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            gray = img.convert("L")
            resized = gray.resize((int(grid_size), int(grid_size)), resample=Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float64) / 255.0
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Unable to decode raster image '{filename}': {exc}") from exc

    # Flip vertically so image top row sits at +Y wafer orientation
    arr = np.flipud(arr)
    binary = (arr >= float(threshold)).astype(np.float64)
    if invert_polarity:
        binary = 1.0 - binary

    px_nm = (float(window_width_um) * 1000.0) / float(grid_size)
    est_cd = _estimate_cd_from_mask(binary, px_nm)

    return DesignSpec(
        name=Path(filename).stem,
        source_kind="raster",
        target_mask=binary,
        window_width_um=float(window_width_um),
        pixel_size_nm=px_nm,
        recommended_min_cd_nm=est_cd,
        recommended_source_mode="Quasar" if est_cd <= 220.0 else "Conventional",
        cell_name="RASTER_TOP",
        polygon_count=int(np.sum(binary > 0.5)),
        gds_bytes=mask_to_gds_bytes(binary, px_nm, cell_name="RASTER_TOP"),
        notes=f"Raster import ({Path(filename).suffix.lower()}) mapped to {window_width_um:.2f} um.",
    )
