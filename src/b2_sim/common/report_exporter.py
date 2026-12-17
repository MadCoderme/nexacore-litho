"""Downloadable audit report (.md / .html) and simulated SEM / repaired mask (.png) exporters."""

from __future__ import annotations

import html
import io
from datetime import datetime, timezone
from typing import Any

import numpy as np
from PIL import Image

from b2_sim.common.design_loader import DesignSpec
from b2_sim.common.machine_profiles import MachineProfile


def mask_to_png_bytes(img_2d: np.ndarray, invert: bool = False) -> bytes:
    """Convert a 2D [0, 1] float mask or simulated SEM array into grayscale PNG bytes."""
    arr = np.asarray(img_2d, dtype=np.float64)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi > 1.0 or lo < 0.0:
        arr = (arr - lo) / max(1e-9, hi - lo)
    arr = np.flipud(np.clip(arr, 0.0, 1.0))
    if invert:
        arr = 1.0 - arr
    u8 = np.round(arr * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def generate_audit_markdown(
    profile: MachineProfile,
    design: DesignSpec,
    audit_result: dict[str, Any],
    stop_result: dict[str, Any] | None = None,
) -> str:
    """Generate a self-contained Markdown printability & STOP engineering audit report."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    bom_usd = profile.total_bom_usd()
    lines = [
        f"# NexaCore Litho Studio — Printability & STOP Audit Report",
        f"",
        f"**Generated:** {now}",
        f"",
        f"## 1. Active Machine Configuration",
        f"| Parameter | Value |",
        f"| :--- | :--- |",
        f"| **Machine Profile** | `{profile.display_name}` (`{profile.preset_id}`) |",
        f"| **Tier / Category** | {profile.tier} |",
        f"| **Estimated Hardware BOM** | **\\${bom_usd:,.0f}** |",
        f"| **Wavelength / Bandwidth** | {profile.wavelength_nm:.1f} nm / {profile.bandwidth_nm:.4f} nm |",
        f"| **Image NA / Demagnification** | {profile.na_image:.2f} / {profile.demagnification:.0f}x |",
        f"| **Modulator & Scan Mode** | {profile.modulator_type} ({'OS3L K=' + str(profile.oblique_k) if profile.enable_os3l else 'Static/Reticle'}) |",
        f"| **Dual-DMD SMO** | {'Enabled' if profile.enable_dual_dmd_smo else 'Disabled'} |",
        f"| **Baseline Optical WFE** | {profile.baseline_rms_wfe_nm:.2f} nm RMS |",
        f"| **Bridge / Gantry / Base** | {profile.bridge_material} / {profile.gantry_material} / {profile.base_material} |",
        f"",
        f"## 2. Target Chip Design",
        f"| Parameter | Value |",
        f"| :--- | :--- |",
        f"| **Design Name** | `{design.name}` ({design.source_kind}) |",
        f"| **Simulation Window** | {design.window_width_um:.3f} x {design.window_width_um:.3f} um ({design.pixel_size_nm:.2f} nm/px) |",
        f"| **Estimated Min CD** | {design.recommended_min_cd_nm:.1f} nm |",
        f"| **Target Topology** | {audit_result.get('target_fg_count', 0)} foreground / {audit_result.get('target_hole_count', 0)} holes |",
        f"",
        f"## 3. Optical & Resist Printability Audit",
        f"**Overall Verdict:** **{audit_result.get('verdict', 'UNKNOWN')}** ({audit_result.get('verdict_status', 'INFO')})",
        f"",
        f"| Metric | Nominal (Raw) | Post-AI DILT Repair | Gate / Notes |",
        f"| :--- | :--- | :--- | :--- |",
        f"| **Mean EPE** | {audit_result.get('raw_epe_nm', 0.0):.2f} nm | {audit_result.get('post_dilt_epe_nm_str', 'N/A')} | < {audit_result.get('epe_gate_nm', 10.0):.1f} nm |",
        f"| **Topology Check** | {audit_result.get('raw_topology_status', 'N/A')} ({audit_result.get('raw_fg_count', 0)} fg / {audit_result.get('raw_hole_count', 0)} holes) | {audit_result.get('dilt_topology_str', 'N/A')} | 100% Match |",
        f"| **Aerial Contrast** | {audit_result.get('aerial_contrast', 0.0):.3f} | {audit_result.get('dilt_contrast_str', 'N/A')} | > 0.25 |",
        f"| **Illumination Pupil** | {audit_result.get('source_mode_used', profile.default_source_mode)} | {audit_result.get('source_mode_used', profile.default_source_mode)} | - |",
        f"| **BARC Back-Reflectivity** | {audit_result.get('barc_reflectivity_pct', 0.0):.2f}% | - | < 1.0% |",
        f"| **Standing-Wave Swing** | {audit_result.get('swing_ratio_pct', 0.0):.2f}% | - | < 5.0% |",
    ]

    if stop_result:
        lines.extend([
            "",
            "## 4. Closed-Loop STOP Crash-Test Summary",
            "| Metric | Value | Status |",
            "| :--- | :--- | :--- |",
            f"| **Scenario** | {stop_result.get('scenario_name', 'Baseline')} | - |",
            f"| **Post-STOP RMS WFE** | {stop_result.get('post_wfe_nm', 0.0):.2f} nm | {stop_result.get('gate_wfe', 'INFO')} |",
            f"| **Post-STOP Strehl** | {stop_result.get('post_strehl', 0.0):.4f} | {stop_result.get('gate_strehl', 'INFO')} |",
            f"| **First Structural Mode f1** | {stop_result.get('f1_hz', 0.0):.1f} Hz | - |",
            f"| **3-Sigma Overlay Budget** | {stop_result.get('overlay_3s_nm', 0.0):.2f} nm | {stop_result.get('gate_overlay', 'INFO')} |",
            f"| **Post-STOP Design EPE** | {stop_result.get('post_design_epe_nm', 0.0):.2f} nm ({stop_result.get('post_design_topology', 'N/A')}) | {stop_result.get('gate_design', 'INFO')} |",
        ])

    return "\n".join(lines) + "\n"


def generate_audit_html(
    profile: MachineProfile,
    design: DesignSpec,
    audit_result: dict[str, Any],
    stop_result: dict[str, Any] | None = None,
) -> str:
    """Generate a styled standalone HTML engineering audit report."""
    md_esc = html.escape
    verdict = str(audit_result.get("verdict", "UNKNOWN"))
    v_color = "#16a34a" if "PASS" in verdict else ("#d97706" if "DILT" in verdict else "#dc2626")
    bom_usd = profile.total_bom_usd()

    stop_block = ""
    if stop_result:
        stop_block = f"""
        <h2>4. Closed-Loop STOP Crash-Test ({md_esc(str(stop_result.get('scenario_name', 'Baseline')))})</h2>
        <table>
          <tr><th>Metric</th><th>Value</th><th>Gate</th></tr>
          <tr><td>Post-STOP RMS WFE</td><td>{stop_result.get('post_wfe_nm', 0.0):.2f} nm</td><td>{md_esc(str(stop_result.get('gate_wfe', 'N/A')))}</td></tr>
          <tr><td>Post-STOP Strehl</td><td>{stop_result.get('post_strehl', 0.0):.4f}</td><td>{md_esc(str(stop_result.get('gate_strehl', 'N/A')))}</td></tr>
          <tr><td>First Structural Mode f1</td><td>{stop_result.get('f1_hz', 0.0):.1f} Hz</td><td>INFO</td></tr>
          <tr><td>3-Sigma Overlay Budget</td><td>{stop_result.get('overlay_3s_nm', 0.0):.2f} nm</td><td>{md_esc(str(stop_result.get('gate_overlay', 'N/A')))}</td></tr>
          <tr><td>Post-STOP Design EPE</td><td>{stop_result.get('post_design_epe_nm', 0.0):.2f} nm ({md_esc(str(stop_result.get('post_design_topology', '')))})</td><td>{md_esc(str(stop_result.get('gate_design', 'N/A')))}</td></tr>
        </table>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>NexaCore Litho Studio Audit — {md_esc(design.name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background:#0b1120; color:#f1f5f9; max-width:960px; margin:32px auto; padding:0 20px; line-height:1.5; }}
  h1, h2 {{ color:#38bdf8; border-bottom:1px solid #1e293b; padding-bottom:6px; }}
  .banner {{ border:2px solid {v_color}; background:rgba(56,189,248,0.06); padding:14px 18px; border-radius:10px; margin:18px 0; }}
  .verdict {{ font-size:1.35rem; font-weight:700; color:{v_color}; }}
  table {{ width:100%; border-collapse:collapse; margin:12px 0 24px 0; background:#111827; }}
  th, td {{ border:1px solid #1e293b; padding:8px 12px; text-align:left; }}
  th {{ background:#0f172a; color:#94a3b8; }}
</style>
</head>
<body>
<h1>NexaCore Litho Studio — Engineering Audit Report</h1>
<div class="banner">
  <div class="verdict">{md_esc(verdict)}</div>
  <div>Machine: <b>{md_esc(profile.display_name)}</b> (Est. BOM: <b>${bom_usd:,.0f}</b>) &middot; Design: <b>{md_esc(design.name)}</b></div>
</div>
<h2>1. Machine Summary</h2>
<table>
  <tr><th>Wavelength</th><td>{profile.wavelength_nm:.1f} nm</td><th>NA / Mag</th><td>{profile.na_image:.2f} / {profile.demagnification:.0f}&times;</td></tr>
  <tr><th>Modulator</th><td>{md_esc(profile.modulator_type)}</td><th>Dual-DMD SMO / OS3L</th><td>{'Yes' if profile.enable_dual_dmd_smo else 'No'} / {'Yes' if profile.enable_os3l else 'No'}</td></tr>
  <tr><th>Bridge / Gantry / Base</th><td>{md_esc(profile.bridge_material)} / {md_esc(profile.gantry_material)} / {md_esc(profile.base_material)}</td><th>Baseline WFE</th><td>{profile.baseline_rms_wfe_nm:.2f} nm RMS</td></tr>
</table>
<h2>2. Printability Results</h2>
<table>
  <tr><th>Metric</th><th>Nominal (Raw)</th><th>Post-AI DILT</th><th>Target</th></tr>
  <tr><td>Mean EPE</td><td>{audit_result.get('raw_epe_nm', 0.0):.2f} nm</td><td>{md_esc(str(audit_result.get('post_dilt_epe_nm_str', 'N/A')))}</td><td>&lt; {audit_result.get('epe_gate_nm', 10.0):.1f} nm</td></tr>
  <tr><td>Topology</td><td>{md_esc(str(audit_result.get('raw_topology_status', '')))} ({audit_result.get('raw_fg_count', 0)} fg / {audit_result.get('raw_hole_count', 0)} holes)</td><td>{md_esc(str(audit_result.get('dilt_topology_str', 'N/A')))}</td><td>{audit_result.get('target_fg_count', 0)} fg / {audit_result.get('target_hole_count', 0)} holes</td></tr>
  <tr><td>Aerial Contrast</td><td>{audit_result.get('aerial_contrast', 0.0):.3f}</td><td>{md_esc(str(audit_result.get('dilt_contrast_str', 'N/A')))}</td><td>&gt; 0.25</td></tr>
  <tr><td>BARC Reflectivity</td><td>{audit_result.get('barc_reflectivity_pct', 0.0):.2f}%</td><td>-</td><td>&lt; 1.0%</td></tr>
</table>
{stop_block}
</body>
</html>
"""
