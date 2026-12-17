"""Physics verification tests for Experiment 3: exact Rayleigh & Sparrow cutoffs and Vector TE vs TM."""

from __future__ import annotations

import numpy as np

from b2_sim.exp03_vector_aerial import VectorAbbeEngine, generate_test_pattern


def _grating_contrast(
    engine: VectorAbbeEngine,
    pitch_nm: float,
    source_mode: str,
    sigma_in: float,
    sigma_out: float,
    polarization: str = "TE",
    imaging_model: str = "Vector",
) -> float:
    mask, _ = generate_test_pattern(
        pattern_type="Dense L/S",
        target_cd_nm=pitch_nm / 2.0,
        pitch_ratio=2.0,
        grid_size=engine.grid_size,
        pixel_size_nm=engine.pixel_size_nm,
    )
    aerial = engine.compute_aerial_image(
        mask=mask,
        source_mode=source_mode,  # type: ignore[arg-type]
        sigma_in=sigma_in,
        sigma_out=sigma_out,
        opening_angle_deg=25.0,
        polarization=polarization,  # type: ignore[arg-type]
        imaging_model=imaging_model,  # type: ignore[arg-type]
        source_grid_n=15,
    )
    prof = aerial[engine.grid_size // 2, :]
    i_max, i_min = float(np.max(prof)), float(np.min(prof))
    return (i_max - i_min) / max(1e-12, i_max + i_min)


def test_coherent_rayleigh_cutoff_lambda_over_na() -> None:
    """At lambda=266 nm, NA=0.65, coherent cutoff is P = lambda/NA = 409.23 nm."""
    # Choose periodic window L = 1440 nm (grid=360, px=4 nm) so P=480 nm (3 cycles) and P=360 nm (4 cycles)
    # are exact integer periods with zero FFT window-edge leakage!
    engine = VectorAbbeEngine(wavelength_nm=266.0, na_image=0.65, pixel_size_nm=4.0, grid_size=360)
    # Above cutoff (P = 480 nm > 409.2 nm) must resolve with high contrast
    c_above = _grating_contrast(engine, pitch_nm=480.0, source_mode="Conventional", sigma_in=0.0, sigma_out=0.02)
    # Below cutoff (P = 360 nm < 409.2 nm) must have zero contrast under coherent illumination
    c_below = _grating_contrast(engine, pitch_nm=360.0, source_mode="Conventional", sigma_in=0.0, sigma_out=0.02)

    assert c_above > 0.70, f"Coherent P=480 nm contrast too low: {c_above:.3f}"
    assert c_below < 1e-4, f"Coherent P=360 nm should be cut off, got contrast {c_below:.4f}"


def test_oblique_dipole_cutoff_lambda_over_2na_and_te_beats_tm() -> None:
    """Under extreme X-Dipole (sigma -> 0.95), cutoff extends toward lambda/(2*NA) = 204.6 nm, and TE > TM."""
    # Periodic window L = 1440 nm (grid=360, px=4 nm): P=288 nm (5 cycles) and P=180 nm (8 cycles) are exact integers!
    engine = VectorAbbeEngine(wavelength_nm=266.0, na_image=0.65, pixel_size_nm=4.0, grid_size=360)
    # P = 288 nm (144 nm half-pitch > 204.6 nm) resolves cleanly with X-Dipole
    c_te = _grating_contrast(engine, pitch_nm=288.0, source_mode="X-Dipole", sigma_in=0.70, sigma_out=0.95, polarization="TE")
    c_tm = _grating_contrast(engine, pitch_nm=288.0, source_mode="X-Dipole", sigma_in=0.70, sigma_out=0.95, polarization="TM")
    # P = 180 nm (< 204.6 nm fundamental limit) cannot resolve even under extreme dipole
    c_sub = _grating_contrast(engine, pitch_nm=180.0, source_mode="X-Dipole", sigma_in=0.70, sigma_out=0.95, polarization="TE")

    assert c_te > 0.65, f"Dipole TE P=288 nm contrast too low: {c_te:.3f}"
    assert c_te > c_tm + 0.15, f"Expected TE ({c_te:.3f}) > TM ({c_tm:.3f}) at NA=0.65"
    assert c_sub < 1e-4, f"P=180 nm (< lambda/2NA=204.6 nm) should be cut off, got {c_sub:.4f}"


def test_exp03_reconstructed_pupil_rms_matches_exp01_within_2pct() -> None:
    """Verify Exp 3 reconstructs all 37 Fringe Zernikes (Z4-Z37) matching Exp 1 RMS WFE within < 2% for all 9 fields."""
    from b2_sim.exp03_vector_aerial.engine import compute_pupil_rms_wfe_nm, load_exp01_zernike_pupil

    for field_idx in range(9):
        z_waves, exp1_rms_nm, loaded = load_exp01_zernike_pupil(field_idx=field_idx)
        assert loaded is True, "exp01_zernike_pupil.npz must exist"
        assert exp1_rms_nm > 0.0
        exp3_rms_nm = compute_pupil_rms_wfe_nm(z_waves, wavelength_nm=266.0)
        rel_err = abs(exp3_rms_nm - exp1_rms_nm) / exp1_rms_nm
        assert rel_err < 0.02, (
            f"Field {field_idx}: Exp 3 reconstructed RMS ({exp3_rms_nm:.2f} nm) "
            f"differs from Exp 1 ({exp1_rms_nm:.2f} nm) by {rel_err * 100:.2f}%"
        )
