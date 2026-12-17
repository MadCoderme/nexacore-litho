"""Convert build123d machine CAD assemblies into physically shaded glTF 2.0 (.glb) binaries and node metadata."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Any

import numpy as np
import trimesh

from b2_sim.common.machine_profiles import MachineProfile
from b2_sim.exp09_cad_assembly.cad_assembly import SubAssemblyPart
from b2_sim.exp09_cad_assembly.multi_machine_cad import (
    MultiMachineCadResult,
    apply_exploded_offsets,
    build_machine_cad,
)


def _slugify(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return clean[:40] or "part"


def _classify_role(part: SubAssemblyPart) -> str:
    name_l = part.name.lower()
    sub_l = part.subsystem.lower()
    mat_l = part.material_name.lower()

    if "silicon" in mat_l or "wafer" in name_l or "slide" in name_l:
        return "wafer"
    if any(k in name_l for k in ("dmd", "dlp", "reticle")):
        return "dmd"
    if any(k in name_l for k in ("hood", "enclosure", "ulpa", "plenum")):
        return "hood"
    if not part.is_metal_housing and any(k in mat_l or k in name_l for k in ("corning", "lens", "doublet")):
        return "optic_glass"
    if not part.is_metal_housing and any(k in mat_l or k in name_l for k in ("zerodur", "mirror")):
        return "optic_mirror"
    if any(k in name_l for k in ("option-c", "alignment")):
        return "option_c"
    if ("rail" not in name_l) and any(
        k in name_l or k in sub_l
        for k in ("carriage", "chuck", "platen", "carrier", "encoder scale", "stage")
    ):
        return "stage_moving"
    return "structure"


def _hex_rgba(hex_color: str, alpha_01: float) -> list[int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return [148, 163, 184, int(round(alpha_01 * 255))]
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    a = int(round(float(np.clip(alpha_01, 0.05, 1.0)) * 255.0))
    return [r, g, b, a]


def _pbr_material_for_part(part: SubAssemblyPart, role: str) -> trimesh.visual.material.PBRMaterial:
    name_l = part.name.lower()
    mat_l = part.material_name.lower()

    if role == "wafer":
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[22, 34, 62, 255],
            metallicFactor=0.94,
            roughnessFactor=0.10,
            emissiveFactor=[0.02, 0.05, 0.12],
        )
    if role == "dmd":
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[34, 48, 74, 255],
            metallicFactor=0.86,
            roughnessFactor=0.22,
            emissiveFactor=[0.03, 0.08, 0.16],
        )
    if role == "optic_glass" or "corning" in mat_l:
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[110, 224, 255, 138],
            metallicFactor=0.08,
            roughnessFactor=0.05,
            alphaMode="BLEND",
            emissiveFactor=[0.03, 0.14, 0.22],
        )
    if role == "optic_mirror" or "zerodur" in mat_l:
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[240, 244, 250, 255],
            metallicFactor=0.98,
            roughnessFactor=0.05,
        )
    if role == "hood":
        if "ulpa" in name_l or "plenum" in name_l:
            return trimesh.visual.material.PBRMaterial(
                baseColorFactor=[234, 238, 244, 255],
                metallicFactor=0.22,
                roughnessFactor=0.45,
            )
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[180, 205, 230, 88],
            metallicFactor=0.12,
            roughnessFactor=0.08,
            alphaMode="BLEND",
        )
    if role == "option_c":
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[18, 132, 102, 255],
            metallicFactor=0.76,
            roughnessFactor=0.28,
        )
    if "illuminat" in name_l or "laser" in name_l or "heatsink" in name_l:
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[28, 86, 150, 255],
            metallicFactor=0.78,
            roughnessFactor=0.28,
        )
    if "barrel" in name_l or "chuck" in name_l:
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[36, 41, 50, 255],
            metallicFactor=0.82,
            roughnessFactor=0.28,
        )
    if "rail" in name_l:
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[205, 212, 222, 255],
            metallicFactor=0.92,
            roughnessFactor=0.18,
        )
    if role == "stage_moving":
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[52, 60, 74, 255],
            metallicFactor=0.80,
            roughnessFactor=0.30,
        )
    if "granite" in mat_l:
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[30, 34, 42, 255],
            metallicFactor=0.05,
            roughnessFactor=0.78,
        )
    if "rubber" in mat_l:
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[18, 20, 26, 255],
            metallicFactor=0.04,
            roughnessFactor=0.88,
        )
    if "invar" in mat_l:
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[176, 180, 190, 255],
            metallicFactor=0.88,
            roughnessFactor=0.24,
        )
    if "steel" in mat_l:
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[186, 194, 206, 255],
            metallicFactor=0.88,
            roughnessFactor=0.24,
        )
    if "al-6061" in mat_l or "al" in mat_l:
        return trimesh.visual.material.PBRMaterial(
            baseColorFactor=[162, 172, 186, 255],
            metallicFactor=0.78,
            roughnessFactor=0.32,
        )
    return trimesh.visual.material.PBRMaterial(
        baseColorFactor=_hex_rgba(part.color, part.opacity),
        metallicFactor=0.65,
        roughnessFactor=0.32,
    )


def _export_cad_to_glb_bytes(
    cad: MultiMachineCadResult,
    profile: MachineProfile,
) -> tuple[bytes, dict[str, Any]]:
    scene = trimesh.Scene()
    exploded = apply_exploded_offsets(cad.parts, 100.0)

    parts_meta: list[dict[str, Any]] = []
    dmd_center = [0.0, 0.0, 220.0]
    wafer_center = [0.0, 0.0, 0.0]
    option_c_center: list[float] | None = None

    for idx, part in enumerate(cad.parts):
        node_name = f"part_{idx:02d}_{_slugify(part.name)}"
        role = _classify_role(part)
        mesh = part.mesh.copy()
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            continue

        # Ensure clean face/vertex normals and PBR material for crisp WebGL reflections
        mesh.visual = trimesh.visual.TextureVisuals(material=_pbr_material_for_part(part, role))
        scene.add_geometry(mesh, node_name=node_name, geom_name=node_name)

        if role == "dmd":
            dmd_center = [round(float(v), 2) for v in part.cg_mm]
        elif role == "wafer":
            wafer_center = [round(float(v), 2) for v in part.cg_mm]
        elif role == "option_c":
            option_c_center = [round(float(v), 2) for v in part.cg_mm]

        parts_meta.append(
            {
                "node_name": node_name,
                "name": part.name,
                "subsystem": part.subsystem,
                "material": part.material_name,
                "role": role,
                "is_metal_housing": bool(part.is_metal_housing),
                "mass_kg": round(float(part.mass_kg), 4),
                "cg_mm": [round(float(v), 2) for v in part.cg_mm],
                "exploded_offset_mm": [round(float(v), 2) for v in exploded[idx]],
            }
        )

    glb_bytes = bytes(scene.export(file_type="glb"))

    all_bounds = np.vstack([p.mesh.bounds for p in cad.parts if len(p.mesh.vertices) > 0])
    bmin = np.min(all_bounds, axis=0)
    bmax = np.max(all_bounds, axis=0)
    center_mm = (0.5 * (bmin + bmax)).tolist()

    rays_out: list[list[list[float]]] = []
    for r in cad.ray_polylines_mm:
        pts = np.asarray(r["points_mm"], dtype=np.float64)
        rays_out.append([[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for x, y, z in pts])

    # Fallback DMD center from highest ray endpoint if no explicit DMD solid matched
    if rays_out and dmd_center == [0.0, 0.0, 220.0]:
        top_pts = np.array([line[-1] for line in rays_out], dtype=np.float64)
        dmd_center = [round(float(v), 2) for v in np.mean(top_pts, axis=0)]

    meta = {
        "preset_id": cad.preset_id,
        "display_name": cad.display_name,
        "wavelength_nm": float(profile.wavelength_nm),
        "na_image": float(profile.na_image),
        "demagnification": float(profile.demagnification),
        "wafer_radius_mm": float(profile.wafer_size_mm) * 0.5,
        "wafer_center_mm": wafer_center,
        "dmd_center_mm": dmd_center,
        "option_c_center_mm": option_c_center,
        "min_z_mm": round(float(bmin[2]), 2),
        "max_z_mm": round(float(bmax[2]), 2),
        "bounding_box_mm": [round(float(v), 2) for v in cad.bounding_box_mm],
        "center_mm": [round(float(v), 2) for v in center_mm],
        "system_cg_mm": [round(float(v), 2) for v in cad.system_cg_mm],
        "total_mass_kg": round(float(cad.total_mass_kg), 3),
        "total_clashes": int(cad.total_clashes),
        "min_ray_margin_mm": round(float(cad.min_ray_margin_mm), 3),
        "gate_statuses": cad.gate_statuses,
        "parts": parts_meta,
        "ray_polylines_mm": rays_out,
        "clash_rows": [
            {
                "part_name": r.part_name,
                "subsystem": r.subsystem,
                "clash_count": r.clash_count,
                "min_ray_margin_mm": round(float(r.min_ray_margin_mm), 3),
                "status": r.status,
            }
            for r in cad.clash_rows
        ],
    }
    return glb_bytes, meta


@lru_cache(maxsize=12)
def _cached_glb_by_json(prof_hash: str, prof_json: str, include_hood: bool) -> tuple[bytes, dict[str, Any]]:
    _ = prof_hash
    profile = MachineProfile.model_validate_json(prof_json)
    cad = build_machine_cad(profile, include_hood=include_hood, tessellation_tol_mm=0.85, export_to_disk=False)
    return _export_cad_to_glb_bytes(cad, profile)


def build_cad_glb_and_metadata(profile: MachineProfile, include_hood: bool = True) -> tuple[bytes, dict[str, Any]]:
    """Return cached binary GLB model bytes and structured animation/part metadata for a MachineProfile."""
    pj = profile.model_dump_json()
    h = hashlib.sha256(pj.encode("utf-8")).hexdigest()[:16]
    return _cached_glb_by_json(h, pj, bool(include_hood))
