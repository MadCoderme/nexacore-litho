"""Shared Plotly/Matplotlib styling and pass/fail gate badge helpers."""

from __future__ import annotations

from typing import Literal

GateStatus = Literal["PASS", "MARGINAL", "FAIL"]


def evaluate_gate_max(value: float, limit: float, marginal_ratio: float = 1.15) -> GateStatus:
    """Evaluate a <= limit gate (e.g. RMS WFE < 13.3 nm)."""
    if value <= limit:
        return "PASS"
    if value <= limit * marginal_ratio:
        return "MARGINAL"
    return "FAIL"


def evaluate_gate_min(value: float, limit: float, marginal_ratio: float = 0.85) -> GateStatus:
    """Evaluate a >= limit gate (e.g. Strehl > 0.90, clearance > 5.0 mm)."""
    if value >= limit:
        return "PASS"
    if value >= limit * marginal_ratio:
        return "MARGINAL"
    return "FAIL"


def gate_color(status: GateStatus) -> str:
    return {
        "PASS": "#16a34a",
        "MARGINAL": "#d97706",
        "FAIL": "#dc2626",
    }[status]


import numpy as np

SEM_COLORSCALE = [
    [0.0, "#0b0d10"],
    [0.25, "#232830"],
    [0.55, "#6b737e"],
    [0.80, "#c8cfd8"],
    [1.0, "#f5f7fa"],
]


def synthesize_sem_image(
    aerial_intensity: np.ndarray,
    threshold: float = 0.30,
    steepness: float = 32.0,
    noise_sigma: float = 0.035,
    seed: int = 42,
) -> np.ndarray:
    """Convert an aerial/dose map into a realistic Top-Down SEM view (bright secondary-electron resist edges)."""
    resist = 1.0 / (1.0 + np.exp(-steepness * (aerial_intensity - threshold)))
    gy, gx = np.gradient(resist)
    edge_glow = np.sqrt(gx**2 + gy**2)
    edge_glow = edge_glow / max(1e-6, float(np.max(edge_glow)))
    # Positive-tone resist: cleared silicon is darker, remaining resist is mid-gray, sidewalls emit bright SEs
    base = 0.16 + 0.36 * (1.0 - resist) + 0.58 * (edge_glow**0.75)
    rng = np.random.default_rng(seed)
    noisy = base + rng.normal(0.0, noise_sigma, size=base.shape)
    return np.clip(noisy, 0.0, 1.0)


def gate_badge_html(label: str, value_str: str, target_str: str, status: GateStatus) -> str:
    color = gate_color(status)
    bg = {
        "PASS": "rgba(22, 163, 74, 0.12)",
        "MARGINAL": "rgba(217, 119, 6, 0.12)",
        "FAIL": "rgba(220, 38, 38, 0.12)",
    }[status]
    return (
        f'<div style="border:1px solid {color};background:{bg};border-radius:8px;'
        f'padding:10px 12px;margin-bottom:6px;">'
        f'<div style="font-size:0.78rem;color:#94a3b8;font-weight:600;">{label}</div>'
        f'<div style="font-size:1.15rem;font-weight:700;color:#f8fafc;margin:2px 0;">{value_str}</div>'
        f'<div style="display:flex;justify-content:space-between;align-items:center;font-size:0.75rem;">'
        f'<span style="color:#cbd5e1;">Gate: {target_str}</span>'
        f'<span style="color:{color};font-weight:700;">{status}</span>'
        f"</div></div>"
    )
