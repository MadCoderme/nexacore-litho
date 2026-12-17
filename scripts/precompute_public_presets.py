"""Precompute lightweight startup cache bundles for NexaCore Litho Studio under artifacts/public_cache/."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from b2_sim.common.config import get_project_root
from b2_sim.common.design_loader import BUILTIN_DESIGN_NAMES, load_builtin_design
from b2_sim.common.machine_profiles import PRESET_ORDER, load_all_machine_presets
from b2_sim.exp09_cad_assembly.multi_machine_cad import build_machine_cad
from b2_sim.public_studio import (
    STOP_CRASH_PRESETS,
    compare_design_across_all_presets,
    run_machine_stop_audit,
)


def main() -> None:
    t0 = time.perf_counter()
    cache_dir = get_project_root() / "artifacts" / "public_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    presets = load_all_machine_presets()

    # 1. Machine Presets Summary + Costed BOM
    machines_summary: dict[str, dict] = {}
    for pid in PRESET_ORDER:
        p = presets[pid]
        total_bom, items = p.estimate_bom()
        machines_summary[pid] = {
            "preset_id": p.preset_id,
            "display_name": p.display_name,
            "tier": p.tier,
            "wavelength_nm": p.wavelength_nm,
            "na_image": p.na_image,
            "demagnification": p.demagnification,
            "min_dense_cd_nm": round(p.min_dense_cd_nm(), 2),
            "min_iso_cd_nm": round(p.min_iso_cd_nm(), 2),
            "theoretical_dof_nm": round(p.theoretical_dof_nm(), 1),
            "write_time_min_cm2": round(p.estimated_write_time_min_per_cm2(), 3),
            "bom_total_usd": total_bom,
            "bom_items": [i.model_dump() for i in items],
        }
    (cache_dir / "machine_presets_summary.json").write_text(
        json.dumps(machines_summary, indent=2), encoding="utf-8"
    )
    print("Wrote machine_presets_summary.json")

    # 2. Built-in Open-Silicon & Microfab Printability Matrix across all 4 machines
    matrix: dict[str, list[dict]] = {}
    for name in BUILTIN_DESIGN_NAMES:
        design = load_builtin_design(name, grid_size=128)
        rows = compare_design_across_all_presets(design, run_dilt_on_feasible=True)
        matrix[name] = rows
        print(f"  Cached 4-machine comparison: {name}")
    (cache_dir / "builtin_printability_matrix.json").write_text(
        json.dumps(matrix, indent=2), encoding="utf-8"
    )
    print("Wrote builtin_printability_matrix.json")

    # 3. CAD Summaries for all 4 Presets
    cad_summary: dict[str, dict] = {}
    for pid in PRESET_ORDER:
        p = presets[pid]
        res = build_machine_cad(p, include_hood=True, tessellation_tol_mm=0.9, export_to_disk=False)
        cad_summary[pid] = {
            "preset_id": pid,
            "display_name": p.display_name,
            "total_mass_kg": round(res.total_mass_kg, 3),
            "system_cg_mm": [round(x, 2) for x in res.system_cg_mm],
            "bounding_box_mm": [round(x, 2) for x in res.bounding_box_mm],
            "total_clashes": res.total_clashes,
            "min_ray_margin_mm": round(res.min_ray_margin_mm, 3),
            "part_count": len(res.parts),
            "bom_total_usd": res.bom_total_usd,
        }
    (cache_dir / "cad_summaries.json").write_text(
        json.dumps(cad_summary, indent=2), encoding="utf-8"
    )
    print("Wrote cad_summaries.json")

    # 4. STOP Crash-Test Scenario Summaries on Flagship B2-266
    b2 = presets["flagship_b2_266"]
    sram = load_builtin_design("SKY130 / 130 nm 6T SRAM Bitcell", grid_size=128)
    stop_summary: dict[str, dict] = {}
    for sc_name, sc in STOP_CRASH_PRESETS.items():
        r = run_machine_stop_audit(
            profile=b2,
            design=sram,
            scenario_name=sc_name,
            bridge_material_override=sc["bridge_material"],
            coldplates_override=sc["coldplates_on"],
            remote_laser_override=sc["remote_laser_on"],
            isolators_override=sc["isolators_on"],
            autofocus_override=sc["autofocus_mode"],
            floor_class=sc["floor_class"],
            soak_time_hr=sc["soak_time_hr"],
            fiducial_recal_on=sc["fiducial_recal_on"],
        )
        stop_summary[sc_name] = {
            "scenario_name": sc_name,
            "post_wfe_nm": round(r.post_wfe_nm, 3),
            "post_strehl": round(r.post_strehl, 4),
            "f1_hz": round(r.f1_hz, 2),
            "rms_vibration_nm": round(r.rms_vibration_nm, 3),
            "option_c_drift_eff_nm": round(r.option_c_drift_eff_nm, 2),
            "overlay_3s_nm": round(r.overlay_3s_nm, 2),
            "post_design_epe_nm": round(r.post_design_epe_nm, 2),
            "post_design_topology": r.post_design_topology,
            "all_gates_pass": r.all_gates_pass,
        }
        print(f"  Cached STOP scenario: {sc_name}")
    (cache_dir / "stop_crashtest_presets.json").write_text(
        json.dumps(stop_summary, indent=2), encoding="utf-8"
    )
    print(f"All public caches built in {time.perf_counter() - t0:.1f} s -> {cache_dir}")


if __name__ == "__main__":
    main()
