"""Experiment 9: Parametric 3D Machine CAD Assembly & Ray-to-Metal Clash Check."""

from __future__ import annotations

from .cad_assembly import (
    ClashCheckRow,
    Exp09CadConfig,
    Exp09CadGates,
    Exp09CadResult,
    OpticalLayoutSpec,
    SubAssemblyPart,
    export_cad_artifacts,
    load_exp09_config,
    load_optical_layout_spec,
    run_exp09_cad_assembly,
    trace_optiland_3d_rays,
)

__all__ = [
    "ClashCheckRow",
    "Exp09CadConfig",
    "Exp09CadGates",
    "Exp09CadResult",
    "OpticalLayoutSpec",
    "SubAssemblyPart",
    "export_cad_artifacts",
    "load_exp09_config",
    "load_optical_layout_spec",
    "run_exp09_cad_assembly",
    "trace_optiland_3d_rays",
]
