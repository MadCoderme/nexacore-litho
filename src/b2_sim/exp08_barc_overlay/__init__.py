"""Experiment 8: 3D Thin-Film BARC Standing-Wave TMM (8A) & Multi-Layer Overlay Budget (8B)."""

from b2_sim.exp08_barc_overlay.barc_tmm import (
    SUBSTRATE_OPTICAL_CONSTANTS,
    BarcTmmResult,
    Exp08Config,
    load_exp08_config,
    run_barc_tmm_8a,
    save_exp08_barc_artifact,
)
from b2_sim.exp08_barc_overlay.overlay_budget import (
    OverlayBudgetResult,
    run_overlay_budget_8b,
    save_exp08_overlay_artifact,
)

__all__ = [
    "SUBSTRATE_OPTICAL_CONSTANTS",
    "Exp08Config",
    "BarcTmmResult",
    "OverlayBudgetResult",
    "load_exp08_config",
    "run_barc_tmm_8a",
    "save_exp08_barc_artifact",
    "run_overlay_budget_8b",
    "save_exp08_overlay_artifact",
]
