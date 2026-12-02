#!/bin/sh
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Tobias Hienzsch
set -e

export DPCPP_CPU_NUM_CUS="${DPCPP_CPU_NUM_CUS:-10}"
export DPCPP_CPU_PLACES="${DPCPP_CPU_PLACES:-cores}"
export DPCPP_CPU_CU_AFFINITY="${DPCPP_CPU_CU_AFFINITY:-spread}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"

root_dir="$(cd "$(dirname "$0")" && pwd)"
python "$root_dir/Diffusor2D.py" --stage all "$@"
