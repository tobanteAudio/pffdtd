# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Tobias Hienzsch
import json
import pathlib

import numpy as np

from pffdtd.absorption.admittance import convert_Sabs_to_Yn, write_freq_ind_mat_from_Yn
from pffdtd.sim3d.setup import Setup3D


class AnechoicChamber(Setup3D):
    """Point source in an anechoic chamber
    """
    fmax = 8000
    ppw = 5.6
    fcc = True
    model_file = 'model.json'
    mat_folder = '../../../sim_data/3d/AnechoicChamber/materials'
    materials = {
        'DummyTriangles': 'sabine_9512.h5',
    }
    duration = 0.2
    source_index = 1
    source_signal = 'impulse'
    diff_source = True
    Tc = 20
    rh = 50
    save_folder = '../../../sim_data/3d/AnechoicChamber/cpu'
    save_folder_gpu = '../../../sim_data/3d/AnechoicChamber/gpu'
    draw_vox = False
    draw_backend = 'polyscope'
    compress = 0
    rot_az_el = (0, 0)
    bmax = [3, 3, 3]
    bmin = [0, 0, 0]

    def generate_materials(self):
        filename = pathlib.Path(self.mat_folder) / 'sabine_9512.h5'
        write_freq_ind_mat_from_Yn(convert_Sabs_to_Yn(0.9512), filename=filename)

    def generate_model(self, constants):
        width = self.bmax[0]
        length = self.bmax[1]
        height = self.bmax[2]

        dummy_W = constants.h
        dummy_L = constants.h
        dummy_H = constants.h

        model = {
            'mats_hash': {
                'DummyTriangles': {
                    'tris': [
                        [0, 2, 1],
                        [0, 3, 2],
                        [1, 5, 4],
                        [1, 2, 5]
                    ],
                    'pts': [
                        [0.0, dummy_L, 0.0],
                        [dummy_W/2, dummy_L, 0.0],
                        [dummy_W/2, dummy_L, dummy_H],
                        [0.0, dummy_L, dummy_H],
                        [dummy_W, dummy_L, 0.0],
                        [dummy_W, dummy_L, dummy_H]
                    ],
                    'color': [255, 255, 255],
                    'sides': [0, 0, 0, 0]
                }
            }
        }

        model['sources'] = [{'name': 'S1', 'xyz': [width/2, length/2, height/2]}]
        model['receivers'] = [{'name': 'R1', 'xyz': [width/2, length-1, height/2]}]

        with open(self.model_file, 'w') as file:
            json.dump(model, file)
            print('', file=file)
