# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2025 Tobias Hienzsch
import numpy as np
from numpy.typing import NDArray

from pffdtd.signals.phase import minimum_phase_reconstruction


def group_delay_seconds(H: NDArray[np.complexfloating], freqs: NDArray[np.floating]) -> NDArray[np.floating]:
    phase = np.unwrap(np.angle(H))
    dphase_df = np.gradient(phase, freqs)
    return -dphase_df / (2 * np.pi)


def excess_group_delay_seconds(H: NDArray[np.complexfloating], freqs: NDArray[np.floating]) -> NDArray[np.floating]:
    minphase = minimum_phase_reconstruction(np.abs(H))
    gd_minphase = group_delay_seconds(np.fft.rfft(minphase), freqs)
    return group_delay_seconds(H, freqs)-gd_minphase
