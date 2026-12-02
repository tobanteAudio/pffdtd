# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Tobias Hienzsch

from dataclasses import dataclass

import numpy as np


@dataclass
class ReflectionBand:
    frequency: int
    fft_bins: int
    qrd_energy: np.ndarray
    flat_energy: np.ndarray
    diffusion: float
    flat_diffusion: float
    normalized_diffusion: float
    scattering: float


def directional_diffusion(energy):
    squared_sum = np.sum(energy**2)
    if squared_sum == 0:
        return np.nan
    return (np.sum(energy)**2-squared_sum)/((energy.size-1)*squared_sum)


def correlation_scattering(qrd, flat):
    """Average the frequency-wise Mommertz coefficient using QRD energy."""
    qrd_power = np.sum(np.abs(qrd)**2, axis=0)
    flat_power = np.sum(np.abs(flat)**2, axis=0)
    valid = (qrd_power > 0) & (flat_power > 0)
    if not np.any(valid):
        return np.nan
    overlap = np.sum(qrd[:, valid]*flat[:, valid].conj(), axis=0)
    coherence = np.abs(overlap)**2/(qrd_power[valid]*flat_power[valid])
    return np.average(np.clip(1-coherence, 0, 1), weights=qrd_power[valid])


def reflection_bands(qrd, flat, fs, fmax):
    """Analyze paired, cropped pressure responses shaped (receiver, sample)."""
    qrd_spectrum = np.fft.rfft(qrd, axis=-1)
    flat_spectrum = np.fft.rfft(flat, axis=-1)
    frequencies = np.fft.rfftfreq(qrd.shape[-1], 1/fs)
    nominal = (100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
               1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000)

    # Exact base-10 one-third-octave edges, with nominal centers for reporting.
    edges = 1000*10**((np.arange(len(nominal)+1)-10.5)/10)
    for frequency, low, high in zip(nominal, edges[:-1], edges[1:]):
        if high > min(fmax, fs/2):
            break
        bins = (low <= frequencies) & (frequencies < high)
        count = np.count_nonzero(bins)
        if count < 3:
            continue
        qrd_band = qrd_spectrum[:, bins]
        flat_band = flat_spectrum[:, bins]
        qrd_energy = np.sum(np.abs(qrd_band)**2, axis=-1)
        flat_energy = np.sum(np.abs(flat_band)**2, axis=-1)
        d = directional_diffusion(qrd_energy)
        d_flat = directional_diffusion(flat_energy)
        # A nearly uniform flat response makes the normalization ill-conditioned.
        d_norm = (d-d_flat)/(1-d_flat) if 1-d_flat > 1e-6 else np.nan
        yield ReflectionBand(frequency, count, qrd_energy, flat_energy, d,
                             d_flat, d_norm, correlation_scattering(qrd_band, flat_band))
