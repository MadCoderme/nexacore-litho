"""Phase 3 Acceptance Tests: Multi-machine profiles, universal design uploaders, 3D CAD cutaway, STOP crash-tests, & cache/app checks."""

from __future__ import annotations

import io
import json
import py_compile
from pathlib import Path

import gdstk
import numpy as np
import pytest
from PIL import Image

from b2_sim.common.config import get_project_root
from b2_sim.common.design_loader import (
    BUILTIN_DESIGN_NAMES,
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
)
from b2_sim.common.report_exporter import (
    generate_audit_html,
    generate_audit_markdown,
    mask_to_png_bytes,
)
from b2_sim.exp09_cad_assembly.multi_machine_cad import (
    apply_exploded_offsets,
    build_cad_bom_csv,
    build_machine_cad,
    export_multi_machine_cad_bytes,
    extract_cutaway_mesh,
)
from b2_sim.public_studio import run_machine_stop_audit, run_printability_audit


def test_machine_presets_schema_bom_and_b2_baseline() -> None:
    """1. Validate all 4 presets, BOM ranges, custom YAML roundtrip & B2 flagship lock."""
    presets = load_all_machine_presets()
    for pid in PRESET_ORDER:
        assert pid in presets
        prof = presets[pid]
        assert isinstance(prof, MachineProfile)
        yaml_rt = MachineProfile.from_yaml_str(prof.to_yaml_str())
        assert yaml_rt.preset_id == pid

    edu_bom = presets["edu_405_desktop"].total_bom_usd()
    pro_bom = presets["pro_365_iline"].total_bom_usd()
    b2_bom = presets["flagship_b2_266"].total_bom_usd()
    ind_bom = presets["industrial_krf_248"].total_bom_usd()

    assert edu_bom < 5_000.0
    assert 35_000.0 <= pro_bom <= 95_000.0
    assert 95_000.0 <= b2_bom <= 155_000.0
    assert ind_bom > 1_000_000.0

    # Verify Flagship B2-266 preserves locked baseline specs
    b2 = presets["flagship_b2_266"]
    assert b2.wavelength_nm == pytest.approx(266.0)
    assert b2.na_image == pytest.approx(0.65)
    assert b2.demagnification == pytest.approx(50.0)
    assert b2.baseline_rms_wfe_nm <= 13.3

    # Verify custom builder alters BOM when bridge material & isolators change
    custom_cheap = build_custom_profile("flagship_b2_266", bridge_material="Al-6061", has_isolators=False)
    assert custom_cheap.total_bom_usd() < b2_bom


def test_design_loader_builtin_uploads_and_guardrails(tmp_path: Path) -> None:
    """2. Built-in library, synthetic GDS/SVG/PNG uploads, 10 MB/corrupt guardrails & exporters."""
    assert len(BUILTIN_DESIGN_NAMES) >= 7
    for name in BUILTIN_DESIGN_NAMES:
        d = load_builtin_design(name, grid_size=128)
        assert d.target_mask.shape == (128, 128)
        assert float(np.mean(d.target_mask)) > 0.05
        assert d.pixel_size_nm > 0.0
        assert d.gds_bytes is not None and len(d.gds_bytes) > 50

    # Synthetic GDS upload + inspect + load
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    c = lib.new_cell("USER_CELL")
    c.add(gdstk.rectangle((-0.30, -0.30), (-0.05, 0.30), layer=3, datatype=0))
    c.add(gdstk.rectangle((0.05, -0.30), (0.30, 0.30), layer=3, datatype=0))
    gds_p = tmp_path / "user_test.gds"
    lib.write_gds(str(gds_p))
    gds_raw = gds_p.read_bytes()

    meta = inspect_gds_oas_bytes(gds_raw, "user_test.gds")
    assert "USER_CELL" in meta["cell_names"]
    d_gds = load_gds_oas_design(gds_raw, "user_test.gds", cell_name="USER_CELL", layer_filter=(3, 0), window_width_um=1.024)
    assert d_gds.target_mask.shape == (128, 128)
    assert float(np.mean(d_gds.target_mask)) > 0.1

    # Synthetic SVG upload
    svg_bytes = (
        b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        b'<rect x="10" y="10" width="30" height="80"/>'
        b'<path d="M 60 10 L 90 10 L 90 90 L 60 90 Z"/>'
        b"</svg>"
    )
    d_svg = load_svg_design(svg_bytes, "logo.svg", window_width_um=2.0)
    assert d_svg.target_mask.shape == (128, 128)
    assert 0.1 < float(np.mean(d_svg.target_mask)) < 0.9

    # Synthetic PNG upload + .gds roundtrip
    arr = np.zeros((64, 64), dtype=np.uint8)
    arr[16:48, 12:24] = 255
    arr[16:48, 40:52] = 255
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    d_png = load_raster_design(buf.getvalue(), "mask.png", window_width_um=2.0)
    assert d_png.target_mask.shape == (128, 128)
    rt_gds = mask_to_gds_bytes(d_png.target_mask, d_png.pixel_size_nm)
    assert len(rt_gds) > 100

    # Guardrail checks: >10 MB & corrupt payloads raise ValueError cleanly
    with pytest.raises(ValueError, match="10.0 MB"):
        load_raster_design(b"0" * (10 * 1024 * 1024 + 64), "huge.png")
    with pytest.raises(ValueError):
        load_raster_design(b"not-a-valid-image", "broken.png")
    with pytest.raises(ValueError):
        load_svg_design(b"<svg><broken", "broken.svg")
    with pytest.raises(ValueError):
        inspect_gds_oas_bytes(b"corrupt_gds_bytes", "broken.gds")

    # Exporters check
    b2 = load_all_machine_presets()["flagship_b2_266"]
    summary = {"verdict": "PRINTABLE (PASS)", "raw_epe_nm": 7.5}
    assert "PRINTABLE" in generate_audit_markdown(b2, d_svg, summary)
    assert "<html" in generate_audit_html(b2, d_svg, summary).lower()
    assert len(mask_to_png_bytes(d_svg.target_mask)) > 100


def test_physics_differentiation_across_machines() -> None:
    """3. SRAM must FAIL on Edu-405, PASS with AI DILT on Flagship B2-266, and Microfluidic T-Junction must PASS on Edu-405."""
    presets = load_all_machine_presets()
    sram = load_builtin_design("SKY130 / 130 nm 6T SRAM Bitcell", grid_size=128)
    micro = load_builtin_design("2.0 µm Microfluidic T-Junction", grid_size=128)

    r_edu_sram = run_printability_audit(presets["edu_405_desktop"], sram, run_dilt=False)
    assert r_edu_sram.verdict == "BEYOND MACHINE RESOLUTION LIMIT"
    assert r_edu_sram.raw_topology_status != "INTACT"

    r_b2_sram = run_printability_audit(presets["flagship_b2_266"], sram, run_dilt=True, dilt_iters=80)
    assert r_b2_sram.verdict == "PRINTABLE (PASS)"
    assert r_b2_sram.dilt_topology_status == "INTACT"
    assert r_b2_sram.dilt_fg_count == 1
    assert r_b2_sram.dilt_hole_count == 4
    assert r_b2_sram.post_dilt_epe_nm is not None and r_b2_sram.post_dilt_epe_nm < 10.0

    r_edu_micro = run_printability_audit(presets["edu_405_desktop"], micro, run_dilt=False)
    assert r_edu_micro.verdict == "PRINTABLE (PASS)"
    assert r_edu_micro.raw_topology_status == "INTACT"


def test_multi_machine_cad_cutaway_and_exports() -> None:
    """4. Parametric build123d CAD mass/clash validation + exploded/cutaway + STEP/STL/CSV exports."""
    presets = load_all_machine_presets()
    cad_results = {}
    for pid in PRESET_ORDER:
        res = build_machine_cad(presets[pid], include_hood=True, tessellation_tol_mm=1.0, export_to_disk=False)
        cad_results[pid] = res
        assert res.total_mass_kg > 0.0
        assert res.total_clashes == 0

    assert cad_results["edu_405_desktop"].total_mass_kg < 40.0
    assert 80.0 <= cad_results["pro_365_iline"].total_mass_kg <= 350.0
    assert 250.0 <= cad_results["flagship_b2_266"].total_mass_kg <= 600.0
    assert cad_results["flagship_b2_266"].min_ray_margin_mm >= 2.0
    assert cad_results["industrial_krf_248"].total_mass_kg > 1_500.0

    b2_cad = cad_results["flagship_b2_266"]
    offs_0 = apply_exploded_offsets(b2_cad.parts, 0.0)
    offs_60 = apply_exploded_offsets(b2_cad.parts, 60.0)
    assert any(abs(offs_60[i][2] - offs_0[i][2]) > 5.0 or abs(offs_60[i][1] - offs_0[i][1]) > 5.0 for i in offs_60)

    cut_mesh = extract_cutaway_mesh(b2_cad.parts[0].mesh, clip_x_positive=True)
    assert len(cut_mesh.faces) > 0 and len(cut_mesh.faces) <= len(b2_cad.parts[0].mesh.faces)

    step_b, stl_b = export_multi_machine_cad_bytes(cad_results["edu_405_desktop"])
    assert len(step_b) > 10_000 and len(stl_b) > 10_000
    bom_csv = build_cad_bom_csv(cad_results["edu_405_desktop"], presets["edu_405_desktop"])
    assert "CAD Solid" in bom_csv and "BOM Estimate" in bom_csv


def test_streamlit_compile_no_hardcoded_paths_cache_and_stop() -> None:
    """5. All app/studio scripts compile, zero /home/ paths, public cache intact, STOP crash-test verified."""
    root = get_project_root()

    # Compile every Streamlit entrypoint & page
    py_files = [
        root / "app" / "app.py",
        root / "app" / "Home.py",
        *sorted((root / "app" / "studio").glob("*.py")),
        *sorted((root / "app" / "pages").glob("*.py")),
    ]
    for pyf in py_files:
        py_compile.compile(str(pyf), doraise=True)

    # Ensure zero hardcoded personal workspace /home/ paths
    scan_paths = [
        *sorted((root / "src").rglob("*.py")),
        *sorted((root / "app").rglob("*.py")),
        *sorted((root / "configs").rglob("*.yaml")),
        *sorted((root / "scripts").rglob("*.py")),
        root / "Dockerfile",
        root / "docker-compose.yml",
    ]
    for p in scan_paths:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert "/home/" not in txt, f"Found hardcoded /home/ path in {p.relative_to(root)}"

    # Startup public cache files exist & are valid JSON
    cache_dir = root / "artifacts" / "public_cache"
    for fname in (
        "machine_presets_summary.json",
        "builtin_printability_matrix.json",
        "cad_summaries.json",
        "stop_crashtest_presets.json",
    ):
        fpath = cache_dir / fname
        assert fpath.exists(), f"Missing precomputed public cache file: {fpath}"
        parsed = json.loads(fpath.read_text(encoding="utf-8"))
        assert len(parsed) >= 4

    # STOP crash-test baseline vs Aluminum Budget Frame
    b2 = load_all_machine_presets()["flagship_b2_266"]
    sram = load_builtin_design("SKY130 / 130 nm 6T SRAM Bitcell", grid_size=128)
    s_ok = run_machine_stop_audit(b2, sram, "Recommended Baseline")
    assert s_ok.post_wfe_nm <= 13.5
    assert s_ok.post_strehl >= 0.90
    assert s_ok.post_design_topology == "INTACT"
    assert s_ok.all_gates_pass

    s_al = run_machine_stop_audit(
        b2,
        sram,
        "Aluminum Budget Frame",
        bridge_material_override="Al-6061",
        coldplates_override=False,
        fiducial_recal_on=False,
    )
    assert s_al.option_c_drift_eff_nm > 100.0
    assert not s_al.all_gates_pass
