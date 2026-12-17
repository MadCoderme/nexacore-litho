"""Experiment 3: PyTorch Vector Abbe Imaging Engine & Bossung/ED Process Window Suite."""

from b2_sim.exp03_vector_aerial.bossung import (
    BossungResult,
    EDWindowResult,
    Exp03FullResult,
    compute_bossung_and_ed,
    generate_test_pattern,
    measure_1d_cd_nils,
    run_exp03,
    save_exp03_artifact,
)
from b2_sim.exp03_vector_aerial.engine import (
    VectorAbbeEngine,
    build_source_pupil,
    evaluate_fringe_zernike_map,
    load_exp01_zernike_pupil,
    target_spec_b2_zernike_waves,
)

__all__ = [
    "BossungResult",
    "EDWindowResult",
    "Exp03FullResult",
    "VectorAbbeEngine",
    "build_source_pupil",
    "compute_bossung_and_ed",
    "evaluate_fringe_zernike_map",
    "generate_test_pattern",
    "load_exp01_zernike_pupil",
    "measure_1d_cd_nils",
    "run_exp03",
    "save_exp03_artifact",
    "target_spec_b2_zernike_waves",
]
