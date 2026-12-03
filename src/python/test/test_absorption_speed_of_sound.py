# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Tobias Hienzsch

import pytest
from click.testing import CliRunner

from pffdtd.absorption.cli import absorption
from pffdtd.absorption.speed_of_sound import (
    pressure_from_elevation_standard_atmosphere,
    saturation_vapor_pressure_buck_pa,
    speed_of_sound_moist_air,
)
from pffdtd.sim3d.constants import SimConstants


@pytest.mark.parametrize(('elevation', 'expected_pa'), [
    (-430.0, 106598.0),
    (0.0, 101325.0),
    (1000.0, 89875.0),
    (11000.0, 22632.0),
    (20000.0, 5475.0),
])
def test_standard_atmosphere_pressure(elevation, expected_pa):
    assert pressure_from_elevation_standard_atmosphere(elevation) == pytest.approx(expected_pa, abs=1.0)


@pytest.mark.parametrize(('temperature', 'expected_pa'), [
    (-10.0, 286.56),
    (0.0, 611.21),
    (20.0, 2338.34),
])
def test_buck_saturation_pressure_over_liquid_water(temperature, expected_pa):
    assert saturation_vapor_pressure_buck_pa(temperature) == pytest.approx(expected_pa, abs=0.01)


@pytest.mark.parametrize(('humidity', 'expected_speed'), [(0.0, 343.230), (0.5, 343.982)])
def test_speed_of_sound_at_sea_level(humidity, expected_speed):
    assert speed_of_sound_moist_air(20.0, humidity) == pytest.approx(expected_speed, abs=0.001)


def test_speed_of_sound_at_elevation_and_with_measured_pressure():
    elevated = speed_of_sound_moist_air(20.0, 0.5, elevation_m=1000.0)
    sea_level = speed_of_sound_moist_air(20.0, 0.5)
    measured = speed_of_sound_moist_air(20.0, 0.5, elevation_m=1000.0, pressure_pa=101325.0)

    assert elevated > sea_level
    assert measured == sea_level
    assert speed_of_sound_moist_air(20.0, 0.0, elevation_m=1000.0) == speed_of_sound_moist_air(20.0, 0.0)


@pytest.mark.parametrize(('humidity', 'limit'), [(-0.1, 0.0), (1.1, 1.0)])
def test_speed_of_sound_clamps_finite_humidity(humidity, limit):
    assert speed_of_sound_moist_air(20.0, humidity) == speed_of_sound_moist_air(20.0, limit)


def test_speed_of_sound_accepts_vapor_pressure_just_below_ambient_pressure():
    # At 20 °C and 100% humidity, water vapor accounts for about 99.5% of 2350 Pa.
    assert speed_of_sound_moist_air(20.0, 1.0, pressure_pa=2350.0) == pytest.approx(434.562, abs=0.001)


@pytest.mark.parametrize('pressure', [600.0, 611.21])
def test_speed_of_sound_rejects_vapor_pressure_at_or_above_ambient_pressure(pressure):
    with pytest.raises(ValueError, match='Vapor partial pressure'):
        speed_of_sound_moist_air(0.0, 1.0, pressure_pa=pressure)


@pytest.mark.parametrize(('overrides', 'message'), [
    ({'Tc': -273.15}, 'Temperature'),
    ({'Tc': float('nan')}, 'Temperature'),
    ({'Tc': -257.14}, 'Buck'),
    ({'relative_humidity': float('nan')}, 'Relative humidity'),
    ({'relative_humidity': float('inf')}, 'Relative humidity'),
    ({'elevation_m': float('inf')}, 'Elevation'),
    ({'pressure_pa': 0.0}, 'Ambient pressure'),
    ({'pressure_pa': -100.0}, 'Ambient pressure'),
    ({'pressure_pa': float('inf')}, 'Ambient pressure'),
    ({'gamma': 0.0}, 'Gamma'),
    ({'gamma': float('nan')}, 'Gamma'),
])
def test_speed_of_sound_rejects_invalid_inputs(overrides, message):
    with pytest.raises(ValueError, match=message):
        speed_of_sound_moist_air(**({'Tc': 20.0, 'relative_humidity': 0.5} | overrides))


@pytest.mark.parametrize(('temperature', 'moist_speed', 'reference_speed', 'wavelength'), [
    (-10.0, '325.281', '325.165', '16.264'),
    (0.0, '331.504', '331.286', '16.575'),
    (20.0, '343.982', '343.200', '17.199'),
])
def test_speed_of_sound_cli(temperature, moist_speed, reference_speed, wavelength):
    result = CliRunner().invoke(absorption, ['speed-of-sound', '--temperature', str(temperature)])

    assert result.exit_code == 0
    moist_line, reference_line = result.output.splitlines()
    assert f'{moist_speed}m/s' in moist_line
    assert f'20Hz={wavelength}m' in moist_line
    assert f'{reference_speed}m/s sim' in reference_line


@pytest.mark.parametrize(('option', 'value', 'message'), [
    ('--temperature', '-273.15', 'Temperature must be finite and above absolute zero'),
    ('--rh', '50', 'Invalid value for'),
])
def test_speed_of_sound_cli_reports_invalid_input(option, value, message):
    result = CliRunner().invoke(absorption, ['speed-of-sound', option, value])

    assert result.exit_code != 0
    assert message in result.output


@pytest.mark.parametrize(('temperature', 'expected_speed'), [
    (-10.0, 325.165), (0.0, 331.286), (20.0, 343.200), (50.0, 360.333),
])
def test_simulation_constants_use_absolute_temperature(temperature, expected_speed):
    constants = SimConstants(Tc=temperature, rh=50.0, fmax=1000.0, PPW=10.0, verbose=False)

    assert constants.c == pytest.approx(expected_speed, abs=0.001)
    assert constants.h == pytest.approx(expected_speed / 10000.0, abs=1e-7)
