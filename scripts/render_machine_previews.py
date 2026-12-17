"""Render high-contrast studio-lit isometric 3D PNG previews from real build123d CAD for all machine presets."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from b2_sim.common.config import get_project_root
from b2_sim.common.machine_profiles import PRESET_ORDER, load_machine_preset
from b2_sim.exp09_cad_assembly.multi_machine_cad import build_machine_cad, extract_cutaway_mesh

RAY_COLORS: dict[str, str] = {
    "edu_405_desktop": "#a78bfa",
    "pro_365_iline": "#818cf8",
    "flagship_b2_266": "#38bdf8",
    "industrial_krf_248": "#60a5fa",
}


def _hex_to_rgb(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float64)


def _shade_faces(mesh, hex_color: str, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    verts = mesh.vertices
    faces = mesh.faces
    if len(faces) == 0:
        return np.zeros((0, 3, 3)), np.zeros((0, 4))

    # Downsample ultra-dense meshes softly for crisp, fast studio preview renders
    max_tris = 3600
    if len(faces) > max_tris:
        step = max(1, len(faces) // max_tris)
        faces = faces[::step]

    tris = verts[faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(1e-9, norms)

    light_key = np.array([0.45, -0.55, 0.70])
    light_key /= np.linalg.norm(light_key)
    light_rim = np.array([-0.60, 0.45, 0.65])
    light_rim /= np.linalg.norm(light_rim)

    diff = np.clip(np.abs(normals @ light_key), 0.15, 1.0)
    rim = 0.25 * np.clip(normals @ light_rim, 0.0, 1.0)
    intensity = np.clip(0.32 + 0.68 * diff + rim, 0.18, 1.20)

    rgb = _hex_to_rgb(hex_color)
    face_rgb = np.clip(rgb[None, :] * intensity[:, None], 0.0, 1.0)
    rgba = np.column_stack([face_rgb, np.full(len(faces), alpha, dtype=np.float64)])
    return tris, rgba


def render_preview(preset_id: str, out_path: Path, bg_hex: str = "#090b10") -> None:
    prof = load_machine_preset(preset_id)
    cad = build_machine_cad(prof, include_hood=True, tessellation_tol_mm=1.1, export_to_disk=False)

    fig = plt.figure(figsize=(9.6, 6.4), dpi=100, facecolor=bg_hex)
    ax = fig.add_subplot(111, projection="3d", facecolor=bg_hex)
    ax.set_axis_off()

    all_pts: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    all_rgba: list[np.ndarray] = []

    for part in cad.parts:
        nm_l = part.name.lower()
        is_hood = any(tok in nm_l for tok in ("hood", "enclosure", "plenum", "ulpa"))
        if is_hood:
            continue
        mesh = part.mesh
        if not part.is_metal_housing:
            alpha = 0.86
        elif "barrel" in nm_l:
            mesh = extract_cutaway_mesh(mesh, clip_x_positive=True)
            alpha = 0.92
        else:
            alpha = 1.0

        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            continue
        all_pts.append(mesh.vertices)
        tris, rgba = _shade_faces(mesh, part.color, alpha)
        if len(tris) == 0:
            continue
        all_tris.append(tris)
        all_rgba.append(rgba)

    if all_tris:
        coll = Poly3DCollection(
            np.vstack(all_tris),
            facecolors=np.vstack(all_rgba),
            linewidths=0.0,
            edgecolor="none",
            zsort="average",
        )
        ax.add_collection3d(coll)

    # Render optical ray bundles with glowing multi-pass core
    ray_hex = RAY_COLORS.get(preset_id, "#38bdf8")
    for poly in cad.ray_polylines_mm:
        pts = np.asarray(poly["points_mm"], dtype=np.float64)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=ray_hex, alpha=0.50, linewidth=3.4, zorder=200)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#f8fafc", alpha=0.90, linewidth=1.0, zorder=201)

    pts_cat = np.vstack(all_pts)
    pmin, pmax = np.min(pts_cat, axis=0), np.max(pts_cat, axis=0)
    center = 0.5 * (pmin + pmax)
    span = float(np.max(pmax - pmin)) * 0.42

    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span * 0.78, center[2] + span * 0.78)
    ax.set_box_aspect((1.0, 1.0, 0.86))
    ax.view_init(elev=22, azim=-40)

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=bg_hex, dpi=100)
    plt.close(fig)


def main() -> None:
    out_dir = get_project_root() / "artifacts" / "public_cache" / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pid in PRESET_ORDER:
        target_dark = out_dir / f"{pid}.png"
        render_preview(pid, target_dark, bg_hex="#090b10")
        target_light = out_dir / f"{pid}_light.png"
        render_preview(pid, target_light, bg_hex="#f1f5f9")
        print(f"Rendered {target_dark.name} ({target_dark.stat().st_size:,} B) + {target_light.name} ({target_light.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
