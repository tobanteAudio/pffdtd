# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Tobias Hienzsch

import csv
import json
from pathlib import Path
import subprocess

import click
import ezdxf
from ezdxf import units
from ezdxf.gfxattribs import GfxAttribs
import h5py
from matplotlib.figure import Figure
import numpy as np

from pffdtd.diffusion.diffusor import quadratic_residue_diffusor
from pffdtd.diffusion.metrics import reflection_bands
from pffdtd.sim2d.dxf import load_dxf_scene
from pffdtd.sim2d.setup import sim_setup_2d
from pffdtd.sim3d.constants import SimConstants

ROOT = Path(__file__).resolve().parents[3]
CASES = ('empty', 'flat', 'qrd')
PRIME = 37
WELL_WIDTH = 0.075
WELL_DEPTH = 0.3
WALL_THICKNESS = 0.025
PANEL_WIDTH = PRIME*WELL_WIDTH+(PRIME+1)*WALL_THICKNESS
RECEIVER_ANGLES = np.arange(-89.5, 90.0, 1.0)


def generate_dxf(path, room, center, source, receivers, case):
    doc = ezdxf.new(setup=True)
    doc.units = units.M
    for layer in ('DOMAIN', 'RIGID', 'SOURCES', 'RECEIVERS'):
        doc.layers.add(layer)

    width, length = room
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (width, 0), (width, length), (0, length)],
                       close=True, dxfattribs=GfxAttribs(layer='DOMAIN'))

    if case != 'empty':
        x0, mouth = center - (PANEL_WIDTH/2, 0)
        x1 = x0+PANEL_WIDTH
        back = mouth-WELL_DEPTH-WALL_THICKNESS
        polyline = [(x0, back), (x0, mouth)]
        if case == 'qrd':
            depths = quadratic_residue_diffusor(PRIME, depth=WELL_DEPTH)
            for i, depth in enumerate(depths):
                if depth > 0:
                    left = x0+WALL_THICKNESS+i*(WELL_WIDTH+WALL_THICKNESS)
                    right = left+WELL_WIDTH
                    polyline.extend([(left, mouth), (left, mouth-depth),
                                     (right, mouth-depth), (right, mouth)])
        polyline.extend([(x1, mouth), (x1, back)])
        msp.add_lwpolyline(polyline, close=True, dxfattribs=GfxAttribs(layer='RIGID'))

    msp.add_point(source, dxfattribs=GfxAttribs(layer='SOURCES'))
    for receiver in receivers:
        msp.add_point(receiver, dxfattribs=GfxAttribs(layer='RECEIVERS'))
    doc.saveas(path)


def reflection_gate(room, center, source, receivers, c):
    low = center-(PANEL_WIDTH/2, WELL_DEPTH+WALL_THICKNESS)
    high = center+(PANEL_WIDTH/2, 0)

    def distance_to_panel(points):
        return np.linalg.norm(points-np.clip(points, low, high), axis=-1)

    direct_source = distance_to_panel(source)
    direct_receiver = np.min(distance_to_panel(receivers))
    first_wall_path = np.inf
    for axis, size in enumerate(room):
        for wall in (0, size):
            image_source = source.copy()
            image_receivers = receivers.copy()
            image_source[axis] = 2*wall-source[axis]
            image_receivers[:, axis] = 2*wall-receivers[:, axis]
            # The panel bounding box gives lower bounds on both broken paths.
            first_wall_path = min(first_wall_path,
                                  distance_to_panel(image_source)+direct_receiver,
                                  direct_source+np.min(distance_to_panel(image_receivers)))

    margin = 0.002  # Allow for source pulse, grid snapping, and dispersion.
    start = max(0, (direct_source+direct_receiver)/c-margin)
    end = first_wall_path/c-margin
    if end <= start:
        raise click.ClickException('The room gives no reflection window. Increase the wall clearance.')
    return float(start), float(end)


def setup(output_dir, room, source_radius, receiver_radius, incidences, fmax, ppw):
    constants = SimConstants(Tc=20, rh=50, fmax=fmax, PPW=ppw, verbose=False)
    if constants.h > WALL_THICKNESS:
        message = 'Grid spacing exceeds the divider thickness. Increase --ppw or --fmax.'
        raise click.ClickException(message)
    if source_radius <= receiver_radius:
        raise click.ClickException('The source radius must exceed the receiver radius.')

    center = np.array([room[0]/2, 0.375*room[1]])
    angles = np.deg2rad(RECEIVER_ANGLES)
    receivers = center+receiver_radius*np.column_stack((np.sin(angles), np.cos(angles)))
    panel_corners = [center-(PANEL_WIDTH/2, WELL_DEPTH+WALL_THICKNESS),
                     center+(PANEL_WIDTH/2, 0)]
    plans = []
    for angle in dict.fromkeys(incidences):
        radians = np.deg2rad(angle)
        source = center+source_radius*np.array([np.sin(radians), np.cos(radians)])
        points = np.vstack([receivers, source, panel_corners])
        if np.any(points <= constants.h) or np.any(points >= np.array(room)-constants.h):
            raise click.ClickException('The panel, source, or arc is too close to a wall. Increase --room.')
        start, end = reflection_gate(room, center, source, receivers, constants.c)
        directory = f'incidence_{angle:+}deg'
        plans.append((directory, angle, source, start, end))

    metadata = dict(room=room, panel_center=center.tolist(), panel_width=PANEL_WIDTH,
                    source_radius=source_radius, receiver_radius=receiver_radius,
                    receiver_angles_deg=RECEIVER_ANGLES.tolist(), incidences=[])
    for directory, angle, source, start, end in plans:
        fraction = (source[1]-center[1])/(receivers[:, 1]+source[1]-2*center[1])
        reflection_x = source[0]+fraction*(receivers[:, 0]-source[0])
        outside = np.mean(np.abs(reflection_x-center[0]) > PANEL_WIDTH/2)
        click.echo(f'{angle:+g}° incidence, gate {1000*start:.1f}–{1000*end:.1f} ms, '
                   f'{outside:.0%} of receivers outside the geometric specular zone')
        for case in CASES:
            case_dir = output_dir/directory/case
            case_dir.mkdir(parents=True, exist_ok=True)
            dxf = case_dir/'scene.dxf'
            generate_dxf(dxf, room, center, source, receivers, case)
            size, model = load_dxf_scene(dxf)
            sim_setup_2d(sim_dir=case_dir, room=size, Tc=20, rh=50, fmax=fmax, ppw=ppw,
                         duration=end+0.01, model_factory=model, apply_loss=False,
                         diff=False, band_limited=True)
        metadata['incidences'].append(dict(directory=directory, angle_deg=angle,
                                           source=source.tolist(), gate_s=[start, end],
                                           fraction_outside_specular_zone=float(outside)))

    (output_dir/'measurement.json').write_text(json.dumps(metadata, indent=2)+'\n')


def load_triplet(directory, receiver_count):
    responses = []
    reference = None
    for case in CASES:
        case_dir = directory/case
        raw_path = case_dir/'out.h5'
        constants_path = case_dir/'constants.h5'
        sim_path = case_dir/'sim.h5'
        if not raw_path.is_file():
            raise click.ClickException(f'Missing raw solver output {raw_path}. Run the solve stage.')
        if raw_path.stat().st_mtime_ns < max(p.stat().st_mtime_ns for p in (constants_path, sim_path)):
            raise click.ClickException(f'{raw_path} predates its setup. Run the solve stage again.')

        with h5py.File(constants_path, 'r') as constants, h5py.File(sim_path, 'r') as sim:
            fs, fmax, dx, l2 = (float(constants[key][()]) for key in ('fs', 'fmax', 'h', 'l2'))
            sample_count = int(sim['Nt'][()])
            settings = (fs, fmax, dx, l2) + tuple(sim[key][...] for key in (
                'Nx', 'Ny', 'Nt', 'in_sigs', 'in_ixy', 'out_ixy', 'loss_factor'))
            if sim['out_ixy'].size != receiver_count or np.unique(sim['out_ixy'][...]).size != receiver_count:
                raise click.ClickException(f'{case_dir} does not have one distinct grid node per receiver.')
        if reference is None:
            reference = settings
        elif any(not np.array_equal(a, b) for a, b in zip(settings, reference)):
            raise click.ClickException(f'{case_dir} does not match the empty case grid, excitation, or receivers.')

        with h5py.File(raw_path, 'r') as h5:
            out = h5['out'][...]
        if out.shape != (receiver_count, sample_count) or not np.all(np.isfinite(out)):
            raise click.ClickException(f'Invalid receiver data in {raw_path}.')
        responses.append(out)
    empty, flat, qrd = responses
    return qrd-empty, flat-empty, fs, fmax


def polar_grid(count):
    columns = min(count, 2 if count == 4 else 3)
    rows = (count+columns-1)//columns
    fig = Figure(figsize=(3.8*columns, 3.2*rows), layout='constrained')
    axes = fig.subplots(rows, columns, squeeze=False, subplot_kw={'projection': 'polar'}).flat
    for ax in axes:
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_thetalim(-np.pi/2, np.pi/2)
        ax.set_thetagrids([-90, -60, -30, 0, 30, 60, 90])
    for ax in list(fig.axes)[count:]:
        ax.remove()
    return fig, fig.axes


def plot_reflections(directory, incidence, angles, bands):
    fig, axes = polar_grid(len(bands))
    fig.suptitle(f'Reflected level by receiver angle · {incidence:+g}° incidence\n'
                 'dB relative to the shared QRD/flat peak in each band')
    for ax, band in zip(axes, bands):
        peak = max(band.qrd_energy.max(), band.flat_energy.max())
        if peak > 0:
            for label, energy in [('QRD', band.qrd_energy), ('Flat', band.flat_energy)]:
                db = 10*np.log10(np.maximum(energy/peak, 1e-4))
                ax.plot(angles, 40+db, label=label)
        ax.set(ylim=(0, 40), title=f'{band.frequency} Hz · dₙ={band.normalized_diffusion:.2f} · s={band.scattering:.2f}')
        ax.set_rticks([10, 20, 30, 40], labels=['−30', '−20', '−10', '0'])
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='outside lower center', ncols=2)
    fig.savefig(directory/'reflected-polars.png', dpi=150)


def plot_gate(directory, qrd, flat, fs, gate):
    time_ms = 1000*np.arange(qrd.shape[-1])/fs
    fig = Figure(figsize=(8, 3.5), layout='constrained')
    ax = fig.subplots()
    for label, response in [('QRD − empty', qrd), ('Flat − empty', flat)]:
        ax.plot(time_ms, np.sqrt(np.mean(response**2, axis=0)), label=label)
    ax.axvspan(1000*gate[0], 1000*gate[1], color='0.8', alpha=0.5, label='Analysis gate')
    ax.set(xlabel='Time (ms)', ylabel='Pressure RMS across receivers')
    ax.legend()
    fig.savefig(directory/'reflection-gate.png', dpi=150)


def plot_incidence(output_dir, results):
    frequencies = sorted({band.frequency for _, bands in results for band in bands})
    fig, axes = polar_grid(len(frequencies))
    fig.suptitle('Directional coefficients by source incidence angle')
    results = sorted(results, key=lambda result: result[0])
    angles = np.deg2rad([angle for angle, _ in results])
    indexed = [{band.frequency: band for band in bands} for _, bands in results]
    normalized = [band.normalized_diffusion for _, bands in results for band in bands
                  if np.isfinite(band.normalized_diffusion)]
    radial_min = np.floor(2*min([0]+normalized))/2
    for frequency, ax in zip(frequencies, axes):
        for label, metric in [('Normalized diffusion', 'normalized_diffusion'), ('Scattering', 'scattering')]:
            values = [getattr(bands.get(frequency), metric, np.nan) for bands in indexed]
            ax.plot(angles, values, 'o-', label=label)
        ax.set(ylim=(radial_min, 1), title=f'{frequency} Hz')
        ax.set_rticks([radial_min, 0, 0.5, 1] if radial_min < 0 else [0, 0.5, 1])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=2)
    fig.savefig(output_dir/'incidence-polars.png', dpi=150)


def analyze(output_dir, metadata):
    angles = np.deg2rad(metadata['receiver_angles_deg'])
    results = []
    for entry in metadata['incidences']:
        directory = output_dir/entry['directory']
        qrd, flat, fs, fmax = load_triplet(directory, len(angles))
        gate = entry['gate_s']
        samples = slice(*(int(np.ceil(t*fs)) for t in gate))
        if not 0 <= samples.start < samples.stop <= qrd.shape[-1]:
            raise click.ClickException(f'The reflection gate is outside the recording in {directory}.')
        plot_gate(directory, qrd, flat, fs, gate)
        bands = list(reflection_bands(qrd[:, samples], flat[:, samples], fs, fmax))
        if bands:
            click.echo(f'{entry["angle_deg"]:+g}° incidence, {len(bands)} bands '
                       f'from {bands[0].frequency} to {bands[-1].frequency} Hz')
            plot_reflections(directory, entry['angle_deg'], angles, bands)
        else:
            (directory/'reflected-polars.png').unlink(missing_ok=True)
            click.echo(f'{entry["angle_deg"]:+g}° incidence has no bands with at least three FFT bins.', err=True)
        results.append((entry['angle_deg'], bands))

    if not any(bands for _, bands in results):
        raise click.ClickException('No supported bands. Inspect the gate plots and increase wall clearance.')
    with (output_dir/'coefficients.csv').open('w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['incidence_deg', 'frequency_hz', 'fft_bins', 'diffusion',
                         'flat_diffusion', 'normalized_diffusion', 'scattering'])
        for angle, bands in results:
            for band in bands:
                writer.writerow([angle, band.frequency, band.fft_bins, band.diffusion,
                                 band.flat_diffusion, band.normalized_diffusion, band.scattering])
    if len(results) > 1:
        plot_incidence(output_dir, results)
    else:
        (output_dir/'incidence-polars.png').unlink(missing_ok=True)


@click.command()
@click.option('--stage', type=click.Choice(['setup', 'solve', 'analyze', 'all']), default='setup')
@click.option('--output-dir', type=click.Path(path_type=Path, file_okay=False), default=ROOT/'sim_data/2d/Diffusor2D')
@click.option('--room', type=click.FloatRange(min=0, min_open=True), nargs=2, default=(30, 32), help='Room width and length in meters.')
@click.option('--source-radius', type=click.FloatRange(min=0, min_open=True), default=10.0)
@click.option('--receiver-radius', type=click.FloatRange(min=0, min_open=True), default=5.0)
@click.option('--incidence', type=click.FloatRange(-90, 90, min_open=True, max_open=True), multiple=True, default=(0.0,), help='Source angle in degrees. Repeat for a sweep.')
@click.option('--fmax', type=click.FloatRange(min=0, min_open=True), default=4000.0)
@click.option('--ppw', type=click.FloatRange(min=0, min_open=True), default=10.5)
@click.option('--engine-exe', type=click.Path(path_type=Path, dir_okay=False), default=ROOT/'build/src/cpp/pffdtd-engine')
@click.option('--engine', default='cpu')
@click.option('--precision', type=click.Choice(['32', '64']), default='64')
def main(
    stage: str,
    output_dir: Path,
    room: tuple[float, float],
    source_radius: float,
    receiver_radius: float,
    incidence: tuple[float, ...],
    fmax: float,
    ppw: float,
    engine_exe: Path,
    engine: str,
    precision: str
) -> None:
    """Measure in-plane 2D QRD reflection using empty, flat, and QRD runs.

    Setup writes the DXFs, solver inputs, and a measurement manifest. Analyze
    reads the raw solver outputs and saves the gate plots, band polars, and
    coefficients.csv to the output directory.
    """
    if stage in ('solve', 'all') and not engine_exe.is_file():
        raise click.ClickException(f'Missing solver executable {engine_exe}.')
    if stage in ('setup', 'all'):
        setup(output_dir, room, source_radius, receiver_radius, incidence, fmax, ppw)
    if stage == 'setup':
        return

    manifest = output_dir/'measurement.json'
    if not manifest.is_file():
        raise click.ClickException(f'Missing {manifest}. Run the setup stage.')
    metadata = json.loads(manifest.read_text())
    if stage in ('solve', 'all'):
        for entry in metadata['incidences']:
            for case in CASES:
                directory = output_dir/entry['directory']/case
                command = [str(engine_exe.resolve()), 'sim2d', '-e', engine, '-p', precision,
                           '-s', str(directory), '-o', 'out.h5']
                try:
                    subprocess.run(command, check=True)
                except subprocess.CalledProcessError as error:
                    raise click.ClickException(f'Solver failed for {directory} (exit {error.returncode}).') from error
    if stage in ('analyze', 'all'):
        analyze(output_dir, metadata)


if __name__ == '__main__':
    main(show_default=True)
