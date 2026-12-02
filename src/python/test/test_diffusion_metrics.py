# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Tobias Hienzsch

import numpy as np
import pytest

from pffdtd.diffusion.metrics import correlation_scattering, directional_diffusion, reflection_bands


def test_directional_diffusion_limits():
    assert directional_diffusion(np.array([1.0, 0.0, 0.0])) == 0
    assert directional_diffusion(np.ones(3)) == 1
    assert np.isnan(directional_diffusion(np.zeros(3)))


def test_correlation_scattering_uses_complex_phase_and_band_energy():
    flat = np.array([[1j, 1j], [1j, 1j]])
    qrd = np.array([[2, 1], [2, -1]])

    assert correlation_scattering(qrd, flat) == pytest.approx(0.2)
    assert correlation_scattering(flat, flat) == pytest.approx(0)
    assert np.isnan(correlation_scattering(qrd, np.zeros_like(flat)))


def test_reflection_bands_require_three_real_bins_and_upper_edge_in_passband():
    response = np.zeros((3, 240))  # 30 ms, with 33.3 Hz between FFT bins.
    response[:, 4] = [1, 2, 3]
    bands = list(reflection_bands(response, response, fs=8000, fmax=1100))

    assert [band.frequency for band in bands] == [400, 500, 630, 800]
    for band in bands:
        assert band.fft_bins >= 3
        assert band.normalized_diffusion == pytest.approx(0)
        assert band.scattering == pytest.approx(0)


def test_uniform_flat_response_has_undefined_normalized_diffusion():
    flat = np.ones((3, 1))*np.eye(1, 240)
    qrd = flat*np.array([[1], [2], [3]])
    band = next(reflection_bands(qrd, flat, fs=8000, fmax=1100))

    assert band.flat_diffusion == 1
    assert np.isnan(band.normalized_diffusion)
