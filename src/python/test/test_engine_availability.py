# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Tobias Hienzsch
import os
from pathlib import Path
import subprocess

import pytest


@pytest.fixture(scope='module')
def exe_path():
    env = os.environ.get('PFFDTD_ENGINE_EXE')
    if not env:
        pytest.skip('Native engine not available')
    exe = Path(env).absolute()
    assert exe.is_file()
    return exe


@pytest.mark.parametrize(('engine', 'precision', 'status', 'output'), [
    ('CPU', '32', 0, 'available'),
    ('cpu', '64', 0, 'available'),
    ('metal', '64', 1, 'unavailable'),
])
def test_engine_availability(exe_path, engine, precision, status, output):
    result = subprocess.run(
        [str(exe_path), 'check', '--engine', engine, '--precision', precision],
        capture_output=True,
        text=True,
    )
    assert result.returncode == status
    assert result.stdout.strip() == output


@pytest.mark.parametrize(('engine', 'precision'), [('unknown', '32'), ('cpu', '16')])
def test_engine_availability_rejects_invalid_options(exe_path, engine, precision):
    result = subprocess.run(
        [str(exe_path), 'check', '-e', engine, '-p', precision],
        capture_output=True,
        text=True,
    )
    assert result.returncode not in (0, 1)
    assert result.stderr
