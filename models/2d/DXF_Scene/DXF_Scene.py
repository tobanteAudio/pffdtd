# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Tobias Hienzsch
import pathlib

import ezdxf
from ezdxf import units
from ezdxf.gfxattribs import GfxAttribs

from pffdtd.diffusion.diffusor import quadratic_residue_diffusor
from pffdtd.sim2d.dxf import load_dxf_scene
from pffdtd.sim2d.setup import sim_setup_2d


def generate_dxf(path: pathlib.Path):
    doc = ezdxf.new(setup=True)
    doc.units = units.M
    doc.layers.add('DOMAIN')
    doc.layers.add('RIGID')
    doc.layers.add('SOURCES')
    doc.layers.add('RECEIVERS')

    width = 15
    length = 15
    msp = doc.modelspace()
    msp.add_lwpolyline(
        [(0, 0), (width, 0), (width, length), (0, length)],
        close=True,
        dxfattribs=GfxAttribs(layer='DOMAIN')
    )

    well_width = 0.07*2.0
    back_thickness = 0.025
    qrd = quadratic_residue_diffusor(97, depth=3.5)
    polyline = [(0, qrd[0]), (well_width, qrd[0])]
    for well in qrd[1:]:
        last_x = polyline[-1][0]
        polyline.append((last_x, well))
        polyline.append((last_x+well_width, well))

    polyline.append((polyline[-1][0], 0.0-back_thickness))
    polyline.append((0.0, 0.0-back_thickness))

    x_offset = width/2-max(x for x, _ in polyline)/2
    polyline = [(x+x_offset, y) for x, y in polyline]
    msp.add_lwpolyline(polyline, close=True, dxfattribs=GfxAttribs(layer='RIGID'))

    msp.add_point((width/2, length/2), dxfattribs=GfxAttribs(layer='SOURCES'))
    msp.add_point((1, 1), dxfattribs=GfxAttribs(layer='RECEIVERS'))

    doc.saveas(path)


def main():
    sim_dir = pathlib.Path('../../../sim_data/2d/DXF_Scene')
    sim_dir.mkdir(parents=True, exist_ok=True)

    dxf_path = sim_dir/'scene.dxf'
    generate_dxf(dxf_path)
    room, model = load_dxf_scene(dxf_path)

    sim_setup_2d(
        sim_dir=sim_dir,
        room=room,
        Tc=20,
        rh=50,
        fmax=5000,
        ppw=10.5,
        duration=0.05*10,
        refl_coeff=0.99,
        model_factory=model,
        apply_loss=True,
        diff=False,
        band_limited=True,
        image=True,
        verbose=True,
    )


if __name__ == '__main__':
    main()
