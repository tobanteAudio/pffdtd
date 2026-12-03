# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2021 Brian Hamilton
from pathlib import Path
import glob
import os

import numpy as np
from numpy.typing import NDArray
import scipy.io.wavfile


def wavread(fname: str | Path) -> tuple[float, NDArray[np.float64]]:
    fs, data = scipy.io.wavfile.read(fname)  # reads in (Nsamples,Nchannels)
    if data.dtype == np.int16:
        data = data/32768.0
    return float(fs), data.T.astype(np.float64)


def wavwrite(fname: str | Path, fs: int | float, data: NDArray[np.floating]) -> None:
    # expects (Nchannels,Nsamples), this will also assert that
    data = np.atleast_2d(data)
    # reads in (Nsamples,Nchannels)
    scipy.io.wavfile.write(fname, int(fs), data.T.astype(np.float32))
    print(f'wrote {fname} at fs={fs/1000:.2f} kHz')


def save_as_wav_files(
    y: NDArray[np.floating],
    fs: int | float,
    sim_dir: str | Path,
    verbose: bool = True,
) -> None:
    """save in WAV files, with native scaling and normalised across group of receivers
    """
    # saves processed outputs
    y = np.atleast_2d(y)
    n_fac = np.max(np.abs(y.flat[:]))
    if verbose:
        print(f'headroom = {-20*np.log10(n_fac):.1}dB')

    for i in range(y.shape[0]):
        # normalised across receivers
        fname = Path(sim_dir) / f'R{i+1:03d}_out_normalised.wav'
        wavwrite(fname, int(fs), y[i]/n_fac)
        if n_fac < 1.0:
            # not scaled, direct sound amplitude ~1/4πR
            fname = Path(sim_dir) / f'R{i+1:03d}_out_native.wav'
            wavwrite(fname, int(fs), y[i])


def collect_wav_files(folder: str | Path, pattern: str = '*.wav') -> list[str]:
    return list(sorted(glob.glob(os.path.join(folder, pattern))))


def load_wav_files(files: list[str]) -> tuple[float, NDArray[np.float64]]:
    assert len(files) > 0
    fs, y = wavread(files[0])
    buf = np.zeros((len(files), y.shape[0]), dtype=np.float64)
    buf[0, :] = y
    for i, file in enumerate(files[1:]):
        fs_f, y_f = wavread(file)
        assert fs_f == fs
        assert y_f.shape == y.shape
        buf[i+1, :] = y_f
    return fs, buf
