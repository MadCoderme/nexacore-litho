"""Physics verification tests for Experiment 2: Parseval energy conservation, DPSS vs LED blaze, and 1/sqrt(N) speckle."""

from __future__ import annotations

import numpy as np

from b2_sim.exp02_dmd_illumination import (
    auto_optimize_blaze_angle,
    compute_dmd_diffraction,
    simulate_speckle_scrambler,
)


def test_parseval_energy_conservation_and_dpss_beats_led() -> None:
    """2D padded FFT must conserve energy to machine precision, and narrowband DPSS must beat 12 nm LED."""
    opt_angle = auto_optimize_blaze_angle(wavelength_nm=266.0, dmd_pitch_um=10.8, dmd_tilt_deg=12.0)

    r_dpss = compute_dmd_diffraction(
        wavelength_nm=266.0,
        spectral_fwhm_nm=0.01,
        incident_angle_deg=opt_angle,
        na_obj=0.013,
        n_mirrors_patch=24,
    )
    r_led = compute_dmd_diffraction(
        wavelength_nm=265.0,
        spectral_fwhm_nm=12.0,
        incident_angle_deg=opt_angle,
        na_obj=0.013,
        n_mirrors_patch=24,
    )

    assert r_dpss.parseval_rel_err < 1e-10
    assert r_led.parseval_rel_err < 1e-10
    assert r_dpss.blaze_efficiency > 0.60, f"DPSS blaze eff {r_dpss.blaze_efficiency:.3f} <= 0.60"
    assert r_dpss.centroid_offset_deg < 0.05, f"DPSS centroid {r_dpss.centroid_offset_deg:.4f} deg >= 0.05"
    assert r_dpss.blaze_efficiency > r_led.blaze_efficiency + 0.10


def test_speckle_contrast_follows_inverse_sqrt_n() -> None:
    """Speckle contrast C(N) must scale as C_1 / sqrt(N) and drop below 1.5% at N=400 pulses."""
    sp = simulate_speckle_scrambler(
        wavelength_nm=266.0,
        na_image=0.65,
        n_pulses=400,
        n_homog_channels=25,
        grid_n=80,
        seed=123,
    )
    c1 = float(sp.contrast_curve[0])
    c400 = float(sp.speckle_contrast)
    expected_c400 = c1 / np.sqrt(400.0)

    # Allow statistical tolerance around analytical 1/sqrt(N) scaling
    rel_diff = abs(c400 - expected_c400) / max(1e-9, expected_c400)
    assert rel_diff < 0.30, f"C(400)={c400:.4f} deviates from C1/sqrt(400)={expected_c400:.4f}"
    assert c400 < 0.015, f"Speckle contrast {c400 * 100:.2f}% >= 1.5%"
