"""Experiment 2: DMD Blazed-Grating Diffraction & Laser Speckle Simulation."""

from b2_sim.exp02_dmd_illumination.simulator import (
    BlazeSweepResult,
    DmdDiffractionResult,
    Exp02FullResult,
    PowerBudgetResult,
    SpeckleResult,
    auto_optimize_blaze_angle,
    compute_dmd_diffraction,
    compute_power_budget,
    run_exp02,
    save_exp02_artifact,
    simulate_speckle_scrambler,
    sweep_blaze_angles,
)

__all__ = [
    "BlazeSweepResult",
    "DmdDiffractionResult",
    "Exp02FullResult",
    "PowerBudgetResult",
    "SpeckleResult",
    "auto_optimize_blaze_angle",
    "compute_dmd_diffraction",
    "compute_power_budget",
    "run_exp02",
    "save_exp02_artifact",
    "simulate_speckle_scrambler",
    "sweep_blaze_angles",
]
