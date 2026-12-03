# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2025 Tobias Hienzsch
import numpy as np
from numpy.typing import NDArray
from scipy import signal


def butterworth_Qs(order: int) -> NDArray[np.float64]:
    """
    Calculate the Q factors for each second-order section (SOS) of a Butterworth filter
    of an even order.

    Parameters:
        order: The filter order (must be even: 4, 6, 8, ...).

    Returns:
        qs: A list of Q factors for each SOS.
    """
    if order % 2 != 0:
        raise ValueError('Order must be even.')

    poles = []
    # Calculate all poles using the standard Butterworth formula:
    # s_k = wc * exp(j * (pi/2 + (2k+1)*pi/(2*order))), for k = 0, ..., order-1
    wc = 1
    for k in range(order):
        theta = np.pi/2 + (2*k + 1) * np.pi / (2 * order)
        s = wc * np.exp(1j * theta)
        # Only consider poles in the left half-plane
        if s.real < 0:
            poles.append(s)

    # To avoid duplicates from complex conjugate pairs, only keep poles with positive imaginary parts.
    unique_poles = [p for p in poles if p.imag > 0]

    qs = []
    # For each complex conjugate pair, calculate Q
    for s in unique_poles:
        sigma = -s.real  # Make sigma positive since s.real is negative in the LHP
        omega_0 = np.abs(s)  # Natural frequency (should be wc, typically 1)
        Q = omega_0 / (2 * sigma)
        qs.append(Q)

    return np.array(qs)


def low_pass(fc: float, Q: float, fs: float) -> NDArray[np.float64]:
    omega0 = 2 * np.pi * fc / fs
    d = 1 / Q
    cos0 = np.cos(omega0)
    sin0 = np.sin(omega0)
    beta = 0.5 * ((1 - (d * 0.5) * sin0) / (1 + (d * 0.5) * sin0))
    gamma = (0.5 + beta) * cos0

    b0 = (0.5 + beta - gamma) * 0.5
    b1 = 0.5 + beta - gamma
    b2 = b0

    a0 = 1
    a1 = -2 * gamma
    a2 = 2 * beta

    return signal.tf2sos(np.array([b0, b1, b2]), np.array([a0, a1, a2]))


def peak_filter(fc: float, gain: float, Q: float, fs: float) -> NDArray[np.float64]:
    assert fs > 0
    assert fc > 0
    assert fc <= fs * 0.5
    assert Q > 0
    assert gain > 0

    A = np.sqrt(gain)
    omega = (2 * np.pi * max(fc, 2.0)) / fs
    alpha = np.sin(omega) / (Q * 2)
    c2 = -2 * np.cos(omega)
    alphaTimesA = alpha * A
    alphaOverA = alpha / A

    b = np.array([1 + alphaTimesA, c2, 1 - alphaTimesA])
    a = np.array([1 + alphaOverA, c2, 1 - alphaOverA])

    b = b / a[0]
    a = a / a[0]

    return signal.tf2sos(b, a)


def linkwitz_riley_crossover(fc: float, fs: float, order: int = 4) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    assert order >= 2
    assert order % 2 == 0
    low = signal.butter(order//2, Wn=fc, fs=fs, btype='low', output='sos')
    high = signal.butter(order//2, Wn=fc, fs=fs, btype='high', output='sos')
    return np.concatenate([low, low]), np.concatenate([high, high])


def dolby_atmos_target_curve(fs: float) -> NDArray[np.float64]:
    """Returns an SOS filter matching the Dolby Atmos Target Curve with a maximum error of +/-0.5dB

    - https://gracedesign.com/support/manuals/m908_Atmos_Target_Curve_EQ.pdf
    """
    return np.concatenate([
        peak_filter(16, 10**(-2.3/20), 1.52, fs),
        peak_filter(71, 10**(+1.2/20), 0.44, fs),
        peak_filter(185, 10**(-0.6/20), 0.86, fs),
        peak_filter(5770, 10**(-1.4/20), 0.6, fs),
        peak_filter(20000, 10**(-6.4/20), 0.2, fs),
    ])
