"""Experiment 1: Mirror-Count & Off-Axis Freeform Optical Feasibility."""

from .evaluator import Exp01EvaluationResult, evaluate_optic
from .optimizer import (
    OptimizationResult,
    compare_topologies,
    optimize_topology,
    save_exp01_artifacts,
)
from .topologies import build_off_axis_system, get_default_params

__all__ = [
    "Exp01EvaluationResult",
    "OptimizationResult",
    "build_off_axis_system",
    "compare_topologies",
    "evaluate_optic",
    "get_default_params",
    "optimize_topology",
    "save_exp01_artifacts",
]
