"""Tests for the NexaCore Public 3D Web API, static CAD preview renders, GLB exporter, and frontend bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anyio

from b2_sim.common.config import get_project_root
from b2_sim.common.machine_profiles import PRESET_ORDER, load_machine_preset
from b2_sim.web_api.glb_exporter import build_cad_glb_and_metadata
from b2_sim.web_api.server import app


def _asgi_request(
    method: str,
    path: str,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Invoke the Starlette ASGI app directly in-process without needing an external HTTP client."""

    async def _run() -> tuple[int, dict[str, str], bytes]:
        hdrs = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "path": path,
            "raw_path": path.encode("latin-1"),
            "query_string": b"",
            "headers": hdrs,
        }
        sent = False
        done_event = anyio.Event()
        status_code = 500
        resp_headers: dict[str, str] = {}
        chunks = bytearray()

        async def receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await done_event.wait()
            return {"type": "http.disconnect"}

        async def send(msg: dict[str, Any]) -> None:
            nonlocal status_code, resp_headers
            if msg["type"] == "http.response.start":
                status_code = int(msg["status"])
                resp_headers = {
                    k.decode("latin-1").lower(): v.decode("latin-1") for k, v in msg.get("headers", [])
                }
            elif msg["type"] == "http.response.body":
                chunks.extend(msg.get("body", b""))
                if not msg.get("more_body", False):
                    done_event.set()

        await app(scope, receive, send)
        return status_code, resp_headers, bytes(chunks)

    return anyio.run(_run)


def test_static_machine_previews_and_glb_exports() -> None:
    """All 4 machine presets have non-empty PNG previews and valid clash-free binary glTF (.glb) models."""
    previews_dir = get_project_root() / "artifacts" / "public_cache" / "previews"
    for pid in PRESET_ORDER:
        png_path = previews_dir / f"{pid}.png"
        assert png_path.exists(), f"Missing preview PNG: {png_path}"
        png_bytes = png_path.read_bytes()
        assert len(png_bytes) > 20_000
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

        prof = load_machine_preset(pid)
        glb_bytes, meta = build_cad_glb_and_metadata(prof, include_hood=True)
        assert glb_bytes[:4] == b"glTF"
        assert len(glb_bytes) > 30_000
        assert meta["total_clashes"] == 0
        roles = {p["role"] for p in meta["parts"]}
        assert "wafer" in roles and "stage_moving" in roles and "dmd" in roles


def test_web_api_endpoints_and_simulation_flow() -> None:
    """Verify machines, designs, GLB endpoint, printability audit, STOP crash-test, exports & upload guardrails."""
    st, _, body = _asgi_request("GET", "/api/health")
    assert st == 200
    assert json.loads(body)["status"] == "ok"

    st, _, body = _asgi_request("GET", "/api/machines")
    assert st == 200
    machines = json.loads(body)["machines"]
    assert len(machines) == 4
    assert any(m["recommended"] and m["profile"]["preset_id"] == "flagship_b2_266" for m in machines)

    st, _, body = _asgi_request("GET", "/api/designs")
    assert st == 200
    designs = json.loads(body)["designs"]
    assert len(designs) >= 8

    # Custom machine BOM calculation endpoint
    custom_req = json.dumps({"base_preset_id": "flagship_b2_266", "overrides": {"bridge_material": "Al-6061"}}).encode()
    st, _, body = _asgi_request("POST", "/api/machines/custom", custom_req, {"content-type": "application/json"})
    assert st == 200
    assert json.loads(body)["profile"]["preset_id"] == "custom"

    # GLB + metadata endpoints
    st, _, glb_b = _asgi_request("GET", "/api/cad/flagship_b2_266/model.glb")
    assert st == 200 and glb_b[:4] == b"glTF"
    st, _, meta_b = _asgi_request("GET", "/api/cad/flagship_b2_266/metadata")
    assert st == 200 and json.loads(meta_b)["total_clashes"] == 0

    # Edu-405 + 130 nm SRAM -> BEYOND MACHINE RESOLUTION LIMIT (FAIL)
    edu_payload = json.dumps({
        "preset_id": "edu_405_desktop",
        "design_name": "SKY130 / 130 nm 6T SRAM Bitcell",
        "run_dilt": False,
    }).encode()
    st, _, body = _asgi_request("POST", "/api/simulate/printability", edu_payload, {"content-type": "application/json"})
    assert st == 200
    edu_res = json.loads(body)
    assert edu_res["summary"]["verdict"] == "BEYOND MACHINE RESOLUTION LIMIT"

    # Flagship B2-266 + 130 nm SRAM + AI DILT -> PRINTABLE (PASS)
    b2_payload = json.dumps({
        "preset_id": "flagship_b2_266",
        "design_name": "SKY130 / 130 nm 6T SRAM Bitcell",
        "run_dilt": True,
        "dilt_iters": 65,
    }).encode()
    st, _, body = _asgi_request("POST", "/api/simulate/printability", b2_payload, {"content-type": "application/json"})
    assert st == 200
    b2_res = json.loads(body)
    assert b2_res["summary"]["verdict"] == "PRINTABLE (PASS)"
    assert b2_res["summary"]["post_dilt_epe_nm"] < 10.0
    assert b2_res["images"]["raw_aerial_png"]
    assert b2_res["images"]["dilt_sem_png"]
    audit_id = b2_res["audit_id"]

    # Export report download check
    st, _, md_b = _asgi_request("GET", f"/api/exports/{audit_id}/md")
    assert st == 200 and b"PRINTABLE (PASS)" in md_b

    # STOP crash-test endpoint
    stop_payload = json.dumps({
        "preset_id": "flagship_b2_266",
        "audit_id": audit_id,
        "scenario_name": "Recommended Baseline",
    }).encode()
    st, _, body = _asgi_request("POST", "/api/simulate/stop", stop_payload, {"content-type": "application/json"})
    assert st == 200
    stop_res = json.loads(body)
    assert stop_res["summary"]["post_wfe_nm"] <= 13.5
    assert stop_res["summary"]["post_design_topology"] == "INTACT"

    # Upload guardrail test (corrupt payload -> HTTP 400 clean JSON error)
    boundary = "----TestBoundary7e2"
    mp_body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="broken.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
        "not-a-valid-png-payload\r\n"
        f"--{boundary}--\r\n"
    ).encode()
    st, _, err_b = _asgi_request(
        "POST",
        "/api/designs/inspect-upload",
        mp_body,
        {"content-type": f"multipart/form-data; boundary={boundary}"},
    )
    assert st == 400
    assert "error" in json.loads(err_b)


def test_built_frontend_dist_served() -> None:
    """Built React + Three.js bundle exists and serves at GET /."""
    dist_idx = get_project_root() / "web" / "dist" / "index.html"
    assert dist_idx.exists(), f"Missing built frontend bundle: {dist_idx}"
    st, _, body = _asgi_request("GET", "/")
    assert st == 200
    assert b"NexaCore Litho Studio" in body
