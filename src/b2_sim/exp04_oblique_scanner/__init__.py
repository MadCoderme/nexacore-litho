"""Experiment 4: Oblique Continuous-Scanning (OS3L) & Error-Injection Simulator."""

from b2_sim.exp04_oblique_scanner.scanner import (
    Exp04FullResult,
    ThroughputMetrics,
    compute_blank_field_ripple,
    compute_throughput,
    run_exp04,
    save_exp04_artifacts,
    simulate_oblique_scan_mask,
    simulate_static_stitch_mask,
)

__all__ = [
    "Exp04FullResult",
    "ThroughputMetrics",
    "compute_blank_field_ripple",
    "compute_throughput",
    "run_exp04",
    "save_exp04_artifacts",
    "simulate_oblique_scan_mask",
    "simulate_static_stitch_mask",
]
