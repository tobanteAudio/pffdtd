# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Tobias Hienzsch
import math

import click

R_UNIVERSAL = 8.31446261815324  # J/(mol·K)
M_DRY_AIR = 28.96546e-3  # Molar masses (kg/mol)
M_WATER_VAPOR = 18.01528e-3  # Molar masses (kg/mol)
GAMMA_AIR = 1.4  # Common acoustics approximation for gamma (ratio of specific heats)
KELVIN_OFFSET = 273.15


def _absolute_temperature(Tc: float) -> float:
    temperature_k = Tc + KELVIN_OFFSET
    if not math.isfinite(temperature_k) or temperature_k <= 0.0:
        raise ValueError('Temperature must be finite and above absolute zero.')
    return temperature_k


def speed_of_sound_reference_air(Tc: float) -> float:
    """Scale the simulation's 343.2 m/s reference at 20 °C using absolute temperature."""
    return 343.2 * math.sqrt(_absolute_temperature(Tc) / (20.0 + KELVIN_OFFSET))


def pressure_from_elevation_standard_atmosphere(elevation_m: float) -> float:
    """
    Estimate ambient pressure (Pa) from elevation (m) using the ISA troposphere
    model up to 11 km and an isothermal extension above it.

    Assumptions:
      - Sea-level pressure p0 = 101325 Pa
      - Sea-level temperature T0 = 288.15 K
      - Lapse rate L = 0.0065 K/m
    """
    p0 = 101325.0  # Pa
    T0 = 288.15    # K
    L = 0.0065     # K/m
    g0 = 9.80665   # m/s^2
    R_spec_dry = 287.05  # J/(kg·K), for dry air in ISA

    h = float(elevation_m)
    if not math.isfinite(h):
        raise ValueError('Elevation must be finite.')

    if h <= 11000.0:
        return p0 * (1.0 - (L * h) / T0) ** (g0 / (R_spec_dry * L))

    T11 = T0 - L * 11000.0
    p11 = p0 * (1.0 - (L * 11000.0) / T0) ** (g0 / (R_spec_dry * L))
    return p11 * math.exp(-g0 * (h - 11000.0) / (R_spec_dry * T11))


def saturation_vapor_pressure_buck_pa(Tc: float) -> float:
    """
    Buck (1996) saturation vapor pressure over liquid water.
    Returns e_s in Pa for temperature in °C.

    Intended for typical atmospheric temperatures.
    """
    denominator = 257.14 + Tc
    if not math.isfinite(Tc) or denominator <= 0.0:
        raise ValueError('The Buck equation requires a finite temperature above -257.14 °C.')

    # Buck formula gives kPa; convert to Pa
    es_kpa = 0.61121 * math.exp((18.678 - (Tc / 234.5)) * (Tc / denominator))
    return es_kpa * 1000.0


def speed_of_sound_moist_air(
    Tc: float,
    relative_humidity: float,
    elevation_m: float = 0.0,
    pressure_pa: float | None = None,
    gamma: float = GAMMA_AIR,
) -> float:
    """
    Ideal-gas mixture model using T + rh (+ elevation for pressure).
    Returns speed of sound c in m/s.

    Inputs:
      - Tc: temperature in °C
      - relative_humidity: fraction relative to liquid water, even below 0 °C.
                           Finite values are clamped to [0, 1].
      - elevation_m: meters above sea level (used only if pressure_pa is None)
      - pressure_pa: optionally provide measured ambient pressure in Pa
      - gamma: ratio of specific heats (default 1.4). Keeping it constant is a
               common engineering approximation.

    Model:
      - Compute vapor partial pressure e = rh * e_s(T) (Buck)
      - Mole fraction of water vapor x_w ≈ e / p
      - Mixture molar mass M = (1-x_w)*M_dry + x_w*M_water
      - R_mix = R_universal / M
      - c = sqrt(gamma * R_mix * T_K)

    Raises ValueError for invalid inputs or if vapor pressure is at least
    the ambient pressure.
    """
    Tc = float(Tc)
    T_K = _absolute_temperature(Tc)

    rh = float(relative_humidity)
    if not math.isfinite(rh):
        raise ValueError('Relative humidity must be finite.')
    rh = max(0.0, min(1.0, rh))

    gamma = float(gamma)
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError('Gamma must be finite and positive.')

    p = float(pressure_pa) if pressure_pa is not None else pressure_from_elevation_standard_atmosphere(elevation_m)
    if not math.isfinite(p) or p <= 0.0:
        raise ValueError('Ambient pressure must be finite and positive.')

    e = rh * saturation_vapor_pressure_buck_pa(Tc) if rh else 0.0
    if e >= p:
        raise ValueError('Vapor partial pressure must be below ambient pressure.')

    # Water vapor mole fraction (ideal gas)
    x_w = e / p

    # Mixture molar mass and gas constant
    M_mix = (1.0 - x_w) * M_DRY_AIR + x_w * M_WATER_VAPOR
    R_mix = R_UNIVERSAL / M_mix  # J/(kg·K)

    return math.sqrt(gamma * R_mix * T_K)


@click.command(name='speed-of-sound', help='Calculate the speed of sound in air.')
@click.option('--temperature', default=20.0, type=float)
@click.option('--rh', default=0.5, type=click.FloatRange(0.0, 1.0), help='Relative humidity as a fraction.')
@click.option('--elevation', default=0.0, type=float)
def main(temperature: float, rh: float, elevation: float):
    try:
        c = speed_of_sound_moist_air(temperature, rh, elevation_m=elevation)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    c_sim = speed_of_sound_reference_air(temperature)
    print(f'c ≈ {c:.3f}m/s at T={temperature}°C, rh={rh*100:.0f}%, elevation={elevation}m 20Hz={c/20:.3f}m')
    print(f'c ≈ {c_sim:.3f}m/s sim')
