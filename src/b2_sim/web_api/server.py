"""Starlette ASGI REST API and SPA host for NexaCore Litho Studio."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import tempfile
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from b2_sim.common.config import get_project_root
from b2_sim.common.design_loader import (
    BUILTIN_DESIGN_NAMES,
    DesignSpec,
    inspect_gds_oas_bytes,
    load_builtin_design,
    load_gds_oas_design,
    load_raster_design,
    load_svg_design,
    mask_to_gds_bytes,
)
from b2_sim.common.machine_profiles import (
    PRESET_ORDER,
    MachineProfile,
    build_custom_profile,
    load_all_machine_presets,
    load_machine_preset,
)
from b2_sim.common.report_exporter import (
    generate_audit_html,
    generate_audit_markdown,
    mask_to_png_bytes,
)
from b2_sim.exp09_cad_assembly.multi_machine_cad import (
    build_cad_bom_csv,
    build_machine_cad,
    export_multi_machine_cad_bytes,
)
from b2_sim.public_studio import (
    STOP_CRASH_PRESETS,
    compare_design_across_all_presets,
    run_machine_stop_audit,
    run_printability_audit,
)
from b2_sim.web_api.glb_exporter import build_cad_glb_and_metadata

_PRESET_DESCRIPTIONS: dict[str, dict[str, Any]] = {
    "edu_405_desktop": {
        "tagline": "Open-Hardware 405 nm Maker Stepper",
        "capabilities": [
            "405 nm UV-LED · NA 0.25 · 10× objective",
            "OS³L K=4 scan with TI DLP4500 modulator",
            "Al-6061 2020/4040 extrusion desktop frame (~13 kg)",
        ],
        "use_cases": ["Microfluidics", "MEMS", "Bio-Sensors", "PCB"],
        "recommended": False,
    },
    "pro_365_iline": {
        "tagline": "University i-Line Benchtop Workhorse",
        "capabilities": [
            "365 nm narrowband source · NA 0.45 · 20× telecentric",
            "TI DLP7000UV (32.5 kHz) + 1-axis piezo Z-AF",
            "Granite baseplate + Steel-304 box gantry (~219 kg)",
        ],
        "use_cases": ["RF SAW Filters", "SOI Photonics", "MEMS"],
        "recommended": False,
    },
    "flagship_b2_266": {
        "tagline": "Accessible Sub-150 nm Maskless Stepper",
        "capabilities": [
            "266 nm DPSS Laser · NA 0.65 · 50× Catadioptric (<13.3 nm WFE)",
            "Dual-DMD SMO + OS³L oblique scan + PyTorch AI DILT",
            "Invar-36 Option-C bridge, 3-axis AF, ULPA+AMC (~424 kg)",
        ],
        "use_cases": ["130–180 nm CMOS", "GaN MMIC", "SOI Photonics", "5G SAW"],
        "recommended": True,
    },
    "industrial_krf_248": {
        "tagline": "300 mm Fab Production Reference Scanner",
        "capabilities": [
            "248 nm KrF Excimer · NA 0.85 · 4× all-refractive column",
            "6-inch quartz reticle stage · 300 mm dual mag-lev stage",
            "Zerodur metrology frame + 1.0 Hz air mounts (~5.5 tons)",
        ],
        "use_cases": ["90–110 nm Foundry CMOS", "High-Volume 300 mm"],
        "recommended": False,
    },
}

# Bounded FIFO audit cache for downloads & STOP chaining across requests
_AUDIT_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_AUDIT_CACHE = 32


def _store_audit_session(
    audit_id: str,
    profile: MachineProfile,
    design: DesignSpec,
    audit_res: Any,
    stop_dict: dict[str, Any] | None = None,
) -> None:
    _AUDIT_CACHE[audit_id] = {
        "profile": profile,
        "design": design,
        "audit": audit_res,
        "stop_summary": stop_dict,
    }
    while len(_AUDIT_CACHE) > _MAX_AUDIT_CACHE:
        _AUDIT_CACHE.popitem(last=False)


def _b64_png(arr: np.ndarray | None, invert: bool = False) -> str | None:
    if arr is None:
        return None
    return base64.b64encode(mask_to_png_bytes(arr, invert=invert)).decode("ascii")


def _serialize_machine(prof: MachineProfile, cad_summaries: dict[str, Any]) -> dict[str, Any]:
    bom_total, bom_items = prof.estimate_bom()
    meta = _PRESET_DESCRIPTIONS.get(
        prof.preset_id,
        {
            "tagline": "Custom Multi-Tier Lithography Configuration",
            "capabilities": [
                f"{prof.wavelength_nm:.0f} nm · NA {prof.na_image:.2f} · {prof.demagnification:.0f}× optics",
                f"{prof.modulator_type} ({'OS³L K=' + str(prof.oblique_k) if prof.enable_os3l else 'Static/Reticle'})",
                f"{prof.bridge_material} bridge · {prof.autofocus_mode}",
            ],
            "use_cases": [prof.target_apps or "Custom R&D"],
            "recommended": False,
        },
    )
    cs = cad_summaries.get(prof.preset_id)
    return {
        "profile": prof.model_dump(),
        "bom_total_usd": bom_total,
        "bom_items": [b.model_dump() for b in bom_items],
        "min_dense_cd_nm": round(prof.min_dense_cd_nm(), 1),
        "min_iso_cd_nm": round(prof.min_iso_cd_nm(), 1),
        "theoretical_dof_nm": round(prof.theoretical_dof_nm(), 1),
        "write_time_min_cm2": round(prof.estimated_write_time_min_per_cm2(), 2),
        "native_pixel_nm": round(prof.native_pixel_nm, 1),
        "virtual_grid_nm": round(prof.virtual_grid_nm, 1),
        "preview_url": f"/static/previews/{prof.preset_id}.png" if prof.preset_id in PRESET_ORDER else "/static/previews/flagship_b2_266.png",
        "cad_summary": cs,
        **meta,
    }


async def api_health(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "nexacore-litho-studio"})


async def api_machines(_request: Request) -> JSONResponse:
    presets = load_all_machine_presets()
    cad_cache_p = get_project_root() / "artifacts" / "public_cache" / "cad_summaries.json"
    cad_summaries = json.loads(cad_cache_p.read_text(encoding="utf-8")) if cad_cache_p.exists() else {}
    payload = [_serialize_machine(presets[pid], cad_summaries) for pid in PRESET_ORDER if pid in presets]
    return JSONResponse({"machines": payload})


async def api_custom_machine(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        base_id = str(body.get("base_preset_id", "flagship_b2_266"))
        overrides = dict(body.get("overrides", {}))
        prof = build_custom_profile(base_preset_id=base_id, **overrides)
        return JSONResponse(_serialize_machine(prof, {}))
    except Exception as exc:
        return JSONResponse({"error": f"Invalid custom machine configuration: {exc}"}, status_code=400)


def _resolve_profile_from_id(preset_id: str) -> MachineProfile:
    if preset_id in PRESET_ORDER:
        return load_machine_preset(preset_id)
    raise FileNotFoundError(f"Unknown machine preset '{preset_id}'")


async def api_cad_glb(request: Request) -> Response:
    preset_id = request.path_params["preset_id"]
    include_hood = request.query_params.get("include_hood", "true").lower() != "false"
    try:
        prof = _resolve_profile_from_id(preset_id)
        glb_bytes, _ = build_cad_glb_and_metadata(prof, include_hood=include_hood)
        return Response(
            content=glb_bytes,
            media_type="model/gltf-binary",
            headers={"Cache-Control": "public, max-age=3600"},
        )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_custom_cad_glb(request: Request) -> Response:
    try:
        body = await request.json()
        include_hood = bool(body.get("include_hood", True))
        prof = MachineProfile(**body["profile"])
        glb_bytes, meta = build_cad_glb_and_metadata(prof, include_hood=include_hood)
        if request.query_params.get("format") == "meta":
            return JSONResponse(meta)
        return Response(content=glb_bytes, media_type="model/gltf-binary")
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_cad_metadata(request: Request) -> JSONResponse:
    preset_id = request.path_params["preset_id"]
    include_hood = request.query_params.get("include_hood", "true").lower() != "false"
    try:
        prof = _resolve_profile_from_id(preset_id)
        _, meta = build_cad_glb_and_metadata(prof, include_hood=include_hood)
        return JSONResponse(meta)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_cad_export(request: Request) -> Response:
    preset_id = request.path_params["preset_id"]
    fmt = request.path_params["fmt"].lower()
    if fmt not in {"step", "stl", "csv"}:
        return JSONResponse({"error": "Format must be step, stl, or csv"}, status_code=400)
    try:
        prof = _resolve_profile_from_id(preset_id)
        cad = build_machine_cad(prof, include_hood=True, tessellation_tol_mm=0.9, export_to_disk=False)
        if fmt == "csv":
            csv_s = build_cad_bom_csv(cad, prof)
            return Response(
                content=csv_s.encode("utf-8"),
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{preset_id}_cad_bom.csv"'},
            )
        step_b, stl_b = export_multi_machine_cad_bytes(cad)
        payload = step_b if fmt == "step" else stl_b
        return Response(
            content=payload,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{preset_id}_machine.{fmt}"'},
        )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_designs(_request: Request) -> JSONResponse:
    items: list[dict[str, Any]] = []
    for name in BUILTIN_DESIGN_NAMES:
        d = load_builtin_design(name, grid_size=128)
        items.append(
            {
                "name": d.name,
                "window_width_um": d.window_width_um,
                "recommended_min_cd_nm": d.recommended_min_cd_nm,
                "recommended_source_mode": d.recommended_source_mode,
                "notes": d.notes,
                "thumbnail_png": _b64_png(d.target_mask),
            }
        )
    return JSONResponse({"designs": items})


async def api_inspect_upload(request: Request) -> JSONResponse:
    try:
        form = await request.form()
        up = form.get("file")
        if up is None or not hasattr(up, "read"):
            return JSONResponse({"error": "Missing uploaded file field 'file'."}, status_code=400)
        raw_bytes = await up.read()
        filename = getattr(up, "filename", None) or "upload.bin"
        ext = Path(filename).suffix.lower()

        if ext in {".gds", ".gdsii", ".oas", ".oasis"}:
            meta = inspect_gds_oas_bytes(raw_bytes, filename)
            return JSONResponse({"kind": "gds", "filename": filename, **meta})
        if ext == ".svg":
            d = load_svg_design(raw_bytes, filename, window_width_um=2.0, grid_size=128)
            return JSONResponse(
                {
                    "kind": "svg",
                    "filename": filename,
                    "valid": True,
                    "estimated_min_cd_nm": d.recommended_min_cd_nm,
                }
            )
        if ext in {".png", ".jpg", ".jpeg", ".bmp"}:
            d = load_raster_design(raw_bytes, filename, window_width_um=2.0, grid_size=128)
            return JSONResponse(
                {
                    "kind": "raster",
                    "filename": filename,
                    "valid": True,
                    "estimated_min_cd_nm": d.recommended_min_cd_nm,
                }
            )
        return JSONResponse(
            {"error": f"Unsupported file format '{ext}'. Upload .gds, .oas, .svg, .png, .jpg, or .bmp."},
            status_code=400,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": f"Failed to inspect upload: {exc}"}, status_code=400)


async def _parse_sim_request(request: Request) -> tuple[dict[str, Any], bytes | None, str | None]:
    ct = request.headers.get("content-type", "")
    if "multipart/form-data" in ct:
        form = await request.form()
        raw_payload = form.get("payload")
        opts = json.loads(raw_payload) if isinstance(raw_payload, str) else {}
        up = form.get("file")
        if up is not None and hasattr(up, "read"):
            raw_b = await up.read()
            fname = getattr(up, "filename", "upload.bin")
            return opts, raw_b, fname
        return opts, None, None
    opts = await request.json()
    return opts, None, None


def _resolve_profile_dict(opts: dict[str, Any]) -> MachineProfile:
    if isinstance(opts.get("profile"), dict):
        return MachineProfile(**opts["profile"])
    pid = str(opts.get("preset_id", "flagship_b2_266"))
    return load_machine_preset(pid)


def _resolve_design(opts: dict[str, Any], upload_bytes: bytes | None, filename: str | None) -> DesignSpec:
    invert = bool(opts.get("invert_polarity", False))
    if upload_bytes is not None and filename is not None:
        ext = Path(filename).suffix.lower()
        win_w = float(opts.get("window_width_um", 2.0))
        if ext in {".gds", ".gdsii", ".oas", ".oasis"}:
            lf = opts.get("layer_filter")
            layer_tup = (int(lf[0]), int(lf[1])) if isinstance(lf, list) and len(lf) == 2 else None
            rc = opts.get("roi_center_um")
            roi_tup = (float(rc[0]), float(rc[1])) if isinstance(rc, list) and len(rc) == 2 else None
            return load_gds_oas_design(
                upload_bytes,
                filename,
                cell_name=opts.get("cell_name"),
                layer_filter=layer_tup,
                roi_center_um=roi_tup,
                window_width_um=win_w,
                grid_size=128,
                invert_polarity=invert,
            )
        if ext == ".svg":
            return load_svg_design(upload_bytes, filename, window_width_um=win_w, grid_size=128, invert_polarity=invert)
        if ext in {".png", ".jpg", ".jpeg", ".bmp"}:
            thresh = float(opts.get("threshold", 0.5))
            return load_raster_design(
                upload_bytes,
                filename,
                window_width_um=win_w,
                grid_size=128,
                threshold=thresh,
                invert_polarity=invert,
            )
        raise ValueError(f"Unsupported upload extension '{ext}'.")

    name = str(opts.get("design_name", "SKY130 / 130 nm 6T SRAM Bitcell"))
    return load_builtin_design(name, grid_size=128, invert_polarity=invert)


async def api_simulate_printability(request: Request) -> JSONResponse:
    try:
        opts, up_bytes, fname = await _parse_sim_request(request)
        profile = _resolve_profile_dict(opts)
        design = _resolve_design(opts, up_bytes, fname)

        audit = run_printability_audit(
            profile=profile,
            design=design,
            source_mode_override=str(opts.get("source_mode", "Auto")),
            defocus_nm=float(opts.get("defocus_nm", 0.0)),
            run_dilt=bool(opts.get("run_dilt", True)),
            dilt_iters=int(opts.get("dilt_iters", 65)),
            barc_enabled=bool(opts.get("barc_enabled", True)),
            substrate_name=str(opts.get("substrate_name", "Bare Silicon")),
        )

        audit_id = uuid.uuid4().hex[:12]
        _store_audit_session(audit_id, profile, design, audit)

        barc_curve = None
        if audit.barc_result is not None:
            barc_curve = {
                "thickness_nm": [round(float(x), 1) for x in audit.barc_result.barc_sweep_nm[::4]],
                "reflectivity_pct": [round(float(y), 3) for y in audit.barc_result.reflectivity_sweep_pct[::4]],
            }

        summary = audit.to_summary_dict()
        return JSONResponse(
            {
                "audit_id": audit_id,
                "summary": summary,
                "design": {
                    "name": design.name,
                    "source_kind": design.source_kind,
                    "window_width_um": round(design.window_width_um, 3),
                    "pixel_size_nm": round(design.pixel_size_nm, 2),
                    "recommended_min_cd_nm": round(design.recommended_min_cd_nm, 1),
                    "recommended_source_mode": design.recommended_source_mode,
                    "notes": design.notes,
                },
                "gate_statuses": audit.gate_statuses,
                "barc_thickness_used_nm": round(audit.barc_thickness_used_nm, 1),
                "barc_curve": barc_curve,
                "loss_history": [round(float(v), 5) for v in audit.loss_history],
                "images": {
                    "target_mask_png": _b64_png(audit.target_mask),
                    "raw_aerial_png": _b64_png(audit.raw_aerial),
                    "raw_sem_png": _b64_png(audit.raw_sem),
                    "dilt_mask_png": _b64_png(audit.dilt_mask),
                    "dilt_sem_png": _b64_png(audit.dilt_sem),
                },
            }
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": f"Simulation failed: {exc}"}, status_code=400)


async def api_compare_all(request: Request) -> JSONResponse:
    try:
        opts, up_bytes, fname = await _parse_sim_request(request)
        design = _resolve_design(opts, up_bytes, fname)
        invert = bool(opts.get("invert_polarity", False))
        cache_p = get_project_root() / "artifacts" / "public_cache" / "builtin_printability_matrix.json"
        if up_bytes is None and not invert and cache_p.exists():
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            if design.name in cached:
                return JSONResponse({"design_name": design.name, "cached": True, "rows": cached[design.name]})
        rows = compare_design_across_all_presets(design, run_dilt_on_feasible=True)
        return JSONResponse({"design_name": design.name, "cached": False, "rows": rows})
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": f"Comparison failed: {exc}"}, status_code=400)


async def api_simulate_stop(request: Request) -> JSONResponse:
    try:
        opts = await request.json()
        profile = _resolve_profile_dict(opts)
        audit_id = opts.get("audit_id")
        if isinstance(audit_id, str) and audit_id in _AUDIT_CACHE:
            design = _AUDIT_CACHE[audit_id]["design"]
        else:
            design = load_builtin_design(str(opts.get("design_name", "SKY130 / 130 nm 6T SRAM Bitcell")), grid_size=128)

        scenario = str(opts.get("scenario_name", "Recommended Baseline"))
        sc_defaults = STOP_CRASH_PRESETS.get(scenario, {})

        bridge_mat = opts.get("bridge_material") or sc_defaults.get("bridge_material")
        coldplates_on = opts.get("coldplates_on") if "coldplates_on" in opts else sc_defaults.get("coldplates_on")
        isolators_on = opts.get("isolators_on") if "isolators_on" in opts else sc_defaults.get("isolators_on")
        remote_on = opts.get("remote_laser_on") if "remote_laser_on" in opts else sc_defaults.get("remote_laser_on")
        af_mode = opts.get("autofocus_mode") or sc_defaults.get("autofocus_mode")
        floor_cls = str(opts.get("floor_class", sc_defaults.get("floor_class", "VC-C")))
        soak_hr = float(opts.get("soak_time_hr", sc_defaults.get("soak_time_hr", 4.0)))
        recal_on = bool(opts.get("fiducial_recal_on", sc_defaults.get("fiducial_recal_on", True)))

        res = run_machine_stop_audit(
            profile=profile,
            design=design,
            scenario_name=scenario,
            bridge_material_override=bridge_mat,
            coldplates_override=coldplates_on,
            isolators_override=isolators_on,
            remote_laser_override=remote_on,
            autofocus_override=af_mode,
            floor_class=floor_cls,
            soak_time_hr=soak_hr,
            fiducial_recal_on=recal_on,
        )

        stop_summary = {
            "scenario_name": res.scenario_name,
            "post_wfe_nm": round(res.post_wfe_nm, 3),
            "gate_wfe": res.gate_statuses["post_wfe"],
            "post_strehl": round(res.post_strehl, 4),
            "gate_strehl": res.gate_statuses["post_strehl"],
            "f1_hz": round(res.f1_hz, 2),
            "rms_vibration_nm": round(res.rms_vibration_nm, 3),
            "lens_barrel_dt_k": round(res.lens_barrel_dt_k, 3),
            "option_c_drift_raw_nm": round(res.option_c_drift_raw_nm, 2),
            "option_c_drift_eff_nm": round(res.option_c_drift_eff_nm, 2),
            "residual_defocus_corner_nm": round(res.residual_defocus_corner_nm, 2),
            "overlay_3s_nm": round(res.overlay_3s_nm, 2),
            "overlay_node_compat": res.overlay_node_compat,
            "gate_overlay": res.gate_statuses["post_overlay"],
            "nom_design_epe_nm": round(res.nom_design_epe_nm, 2),
            "post_design_epe_nm": round(res.post_design_epe_nm, 2),
            "post_design_fg": res.post_design_fg,
            "post_design_holes": res.post_design_holes,
            "post_design_topology": res.post_design_topology,
            "gate_design": res.gate_statuses["post_design"],
            "all_gates_pass": res.all_gates_pass,
        }
        if isinstance(audit_id, str) and audit_id in _AUDIT_CACHE:
            _AUDIT_CACHE[audit_id]["stop_summary"] = stop_summary

        return JSONResponse(
            {
                "summary": stop_summary,
                "nom_wfe_nm": round(res.nom_wfe_nm, 3),
                "nom_strehl": round(res.nom_strehl, 4),
                "bridge_material": res.bridge_material,
                "coldplates_on": res.coldplates_on,
                "isolators_on": res.isolators_on,
                "remote_laser_on": res.remote_laser_on,
                "autofocus_mode": res.autofocus_mode,
                "overlay_breakdown": [
                    {"name": n, "pct": round(float(v), 2)}
                    for n, v in zip(res.overlay_names, res.overlay_var_pct)
                ],
                "images": {
                    "nom_sem_png": _b64_png(res.nom_design_sem),
                    "post_sem_png": _b64_png(res.post_design_sem),
                },
                "notes": res.notes,
            }
        )
    except Exception as exc:
        return JSONResponse({"error": f"STOP simulation failed: {exc}"}, status_code=400)


async def api_export_audit(request: Request) -> Response:
    audit_id = request.path_params["audit_id"]
    kind = request.path_params["kind"].lower()
    if audit_id not in _AUDIT_CACHE:
        return JSONResponse({"error": "Audit session expired or not found. Re-run simulation first."}, status_code=404)
    entry = _AUDIT_CACHE[audit_id]
    prof: MachineProfile = entry["profile"]
    design: DesignSpec = entry["design"]
    audit = entry["audit"]
    stop_dict = entry.get("stop_summary")
    slug = design.name.replace(" ", "_").replace("/", "_")[:40]

    if kind == "md":
        md = generate_audit_markdown(prof, design, audit.to_summary_dict(), stop_dict)
        return Response(
            content=md.encode("utf-8"),
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{slug}_audit.md"'},
        )
    if kind == "html":
        html_s = generate_audit_html(prof, design, audit.to_summary_dict(), stop_dict)
        return Response(
            content=html_s.encode("utf-8"),
            media_type="text/html",
            headers={"Content-Disposition": f'attachment; filename="{slug}_audit.html"'},
        )
    if kind == "gds":
        mask_arr = audit.dilt_mask if (audit.dilt_ran and audit.dilt_mask is not None) else audit.effective_input_mask
        gds_b = mask_to_gds_bytes(mask_arr, design.pixel_size_nm, cell_name="REPAIRED_MASK")
        return Response(
            content=gds_b,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{slug}_repaired.gds"'},
        )
    if kind == "sem":
        sem_arr = audit.dilt_sem if (audit.dilt_ran and audit.dilt_sem is not None) else audit.raw_sem
        png_b = mask_to_png_bytes(sem_arr)
        return Response(
            content=png_b,
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{slug}_sem.png"'},
        )
    return JSONResponse({"error": "Export kind must be md, html, gds, or sem"}, status_code=400)


async def api_export_mp4(request: Request) -> Response:
    """Transcode recorded browser WebM/MP4 canvas stream to a faststart H.264 MP4 via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return JSONResponse(
            {"error": "ffmpeg is not installed on the server for MP4 transcoding."},
            status_code=501,
        )
    form = await request.form()
    upload = form.get("video")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Missing 'video' file field in multipart upload."}, status_code=400)
    raw = await upload.read()
    if not raw:
        return JSONResponse({"error": "Uploaded video stream is empty."}, status_code=400)

    raw_name = str(form.get("filename") or "nexacore_litho_simulation.mp4")
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(raw_name).stem).strip("_")
    out_name = f"{safe_stem or 'nexacore_litho_simulation'}.mp4"

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "input.webm"
        out_path = Path(tmpdir) / "output.mp4"
        in_path.write_bytes(raw)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(in_path),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if proc.returncode != 0 or not out_path.exists():
            err_tail = (proc.stderr or proc.stdout or "ffmpeg failed")[-400:]
            return JSONResponse({"error": f"MP4 encoding failed: {err_tail}"}, status_code=500)
        mp4_bytes = out_path.read_bytes()

    return Response(
        content=mp4_bytes,
        media_type="video/mp4",
        headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
    )


def create_app() -> Starlette:
    root = get_project_root()
    previews_dir = root / "artifacts" / "public_cache" / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    web_dist_dir = root / "web" / "dist"

    routes: list[Any] = [
        Route("/api/health", api_health, methods=["GET"]),
        Route("/api/machines", api_machines, methods=["GET"]),
        Route("/api/machines/custom", api_custom_machine, methods=["POST"]),
        Route("/api/cad/custom/model.glb", api_custom_cad_glb, methods=["POST"]),
        Route("/api/cad/{preset_id}/model.glb", api_cad_glb, methods=["GET"]),
        Route("/api/cad/{preset_id}/metadata", api_cad_metadata, methods=["GET"]),
        Route("/api/cad/{preset_id}/export/{fmt}", api_cad_export, methods=["GET"]),
        Route("/api/designs", api_designs, methods=["GET"]),
        Route("/api/designs/inspect-upload", api_inspect_upload, methods=["POST"]),
        Route("/api/simulate/printability", api_simulate_printability, methods=["POST"]),
        Route("/api/simulate/compare-all", api_compare_all, methods=["POST"]),
        Route("/api/simulate/stop", api_simulate_stop, methods=["POST"]),
        Route("/api/exports/{audit_id}/{kind}", api_export_audit, methods=["GET"]),
        Route("/api/export/mp4", api_export_mp4, methods=["POST"]),
        Mount("/static/previews", app=StaticFiles(directory=str(previews_dir)), name="previews"),
    ]

    if web_dist_dir.exists() and (web_dist_dir / "index.html").exists():
        routes.append(Mount("/", app=StaticFiles(directory=str(web_dist_dir), html=True), name="spa"))

    application = Starlette(routes=routes)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return application


app = create_app()
