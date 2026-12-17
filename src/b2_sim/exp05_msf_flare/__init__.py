"""Experiment 5: Mirror Surface Roughness (MSF/HSF) PSD, TIS & Kirk Dark-Box Flare RFQ."""

from b2_sim.exp05_msf_flare.flare import (
    Exp05Config,
    Exp05FullResult,
    compute_analytical_tis,
    compute_numerical_tis_from_height_map,
    generate_mirror_roughness_map,
    load_exp05_config,
    run_exp05,
    save_exp05_artifact,
)

__all__ = [
    "Exp05Config",
    "Exp05FullResult",
    "compute_analytical_tis",
    "compute_numerical_tis_from_height_map",
    "generate_mirror_roughness_map",
    "load_exp05_config",
    "run_exp05",
    "save_exp05_artifact",
]
