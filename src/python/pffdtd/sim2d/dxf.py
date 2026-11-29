# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Tobias Hienzsch
import ezdxf
from ezdxf.addons import geo
import numpy as np
from shapely import contains_xy, intersects_xy, prepare
from shapely.affinity import translate
from shapely.geometry import GeometryCollection, shape
from shapely.ops import unary_union

from pffdtd.geometry.math import to_ixy


def layer_geometry(modelspace, layer, tolerance):
    geometries = []

    for entity in modelspace:
        if entity.dxf.layer.upper() != layer or entity.dxftype() == 'POINT':
            continue

        geometry = shape(
            geo.proxy(entity, distance=tolerance).__geo_interface__
        )
        if geometry.geom_type not in {'Polygon', 'MultiPolygon'}:
            raise ValueError(
                f'{layer} entity {entity.dxftype()} is not a closed area'
            )
        geometries.append(geometry)

    if not geometries:
        return GeometryCollection()

    return unary_union(geometries)


def layer_points(modelspace, layer):
    return [
        (entity.dxf.location.x, entity.dxf.location.y)
        for entity in modelspace
        if entity.dxf.layer.upper() == layer
        and entity.dxftype() == 'POINT'
    ]


def load_dxf_scene(path, tolerance=1e-3):
    modelspace = ezdxf.readfile(path).modelspace()

    domain = layer_geometry(modelspace, 'DOMAIN', tolerance)
    rigid = layer_geometry(modelspace, 'RIGID', tolerance)

    if domain.is_empty:
        raise ValueError('DXF has no DOMAIN geometry')
    if not domain.is_valid:
        raise ValueError('DXF DOMAIN geometry is invalid')
    if not rigid.is_valid:
        raise ValueError('DXF RIGID geometry is invalid')

    min_x, min_y, max_x, max_y = domain.bounds
    room = (max_x-min_x, max_y-min_y)

    # sim_setup_2d expects the lower room corner at the origin.
    domain = translate(domain, xoff=-min_x, yoff=-min_y)
    rigid = translate(rigid, xoff=-min_x, yoff=-min_y)

    sources = [
        (x-min_x, y-min_y)
        for x, y in layer_points(modelspace, 'SOURCES')
    ]
    receivers = [
        (x-min_x, y-min_y)
        for x, y in layer_points(modelspace, 'RECEIVERS')
    ]

    if not sources:
        raise ValueError('DXF has no source POINT entities')
    if not receivers:
        raise ValueError('DXF has no receiver POINT entities')

    prepare(domain)
    prepare(rigid)

    def model(*, Lx, Ly, Nx, Ny, dx, X, Y, in_mask):
        del Lx, Ly, dx

        in_mask[:] = contains_xy(domain, X, Y)
        if not rigid.is_empty:
            in_mask[intersects_xy(rigid, X, Y)] = False

        def rasterize_points(points, kind):
            indices = []
            x_samples = X[:, 0]
            y_samples = Y[0, :]

            for x, y in points:
                ix = int(np.argmin(np.abs(x_samples-x)))
                iy = int(np.argmin(np.abs(y_samples-y)))

                if not in_mask[ix, iy]:
                    raise ValueError(
                        f'{kind} at {(x, y)} snaps outside the air domain'
                    )

                indices.append(to_ixy(ix, iy, Nx, Ny))

            return indices

        in_ixy = rasterize_points(sources, 'source')
        out_ixy = rasterize_points(receivers, 'receiver')
        return in_mask, in_ixy, out_ixy

    return room, model
