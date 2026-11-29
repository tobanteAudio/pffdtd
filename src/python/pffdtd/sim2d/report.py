# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024 Tobias Hienzsch
from pathlib import Path

import click
import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from pffdtd.analysis.summary import plot_impulse_response_summary


@click.command(name='report', help='Generate report.')
@click.option('--sim_dir', type=click.Path(exists=True))
@click.argument('out_file', nargs=-1, type=click.Path(exists=True))
def main(sim_dir, out_file) -> None:
    out_file = out_file[0]
    sim_dir = Path(sim_dir)

    with h5py.File(sim_dir / 'constants.h5', 'r') as constants:
        fs = float(constants['fs'][...])
        fmax = float(constants['fmax'][...])

    Ts = 1/fs
    fmin = 20.0
    trim_ms = 20
    trim_samples = int(fs/1000*trim_ms)

    with h5py.File(out_file, 'r') as file:
        out = file['out'][...]

    print(f"{out_file=}")
    print(f"{fs=:.3f} Hz")
    print(f"len={out.shape[-1]/fs:.2f} s")
    print(f"{trim_ms=}")
    print(f"{trim_samples=}")
    print(f"{out.shape=}")

    b = Ts/2*np.array([1, 1])
    a = np.array([1, -1])
    out = signal.lfilter(b, a, out)

    sos = signal.butter(4, fmin, fs=fs, btype='high', output='sos')
    out = signal.sosfilt(sos, out)

    sos = signal.butter(4, fmax, fs=fs, btype='low', output='sos')
    out = signal.sosfilt(sos, out)

    out /= np.max(np.abs(out))

    plot_impulse_response_summary(out[0, :], fs, fmax=fmax, smoothing=0.0, window=('tukey', 0.005))
    plt.show()
