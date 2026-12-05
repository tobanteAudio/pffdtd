#!/bin/sh
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Tobias Hienzsch
set -e

cmake -B cmake-build-coverage -G Ninja -D CMAKE_BUILD_TYPE=Release \
    -D CMAKE_CXX_FLAGS="-fno-fast-math -ffp-contract=off -fprofile-instr-generate -fcoverage-mapping" \
    -D OpenMP_ROOT=`brew list libomp | grep libomp.a | sed -E "s/\/lib\/.*//"` \
    -D PFFDTD_ENABLE_SYCL_ACPP=ON \
    -D AdaptiveCpp_DIR="/Users/tobante/Developer/bin/acpp/lib/cmake/AdaptiveCpp" \
    -D ACPP_TARGETS="omp.library-only"

cmake --build cmake-build-coverage

export LLVM_PROFILE_FILE="cmake-build-coverage/coverage-%p.profraw"
export PFFDTD_ENGINE_EXE="cmake-build-coverage/src/cpp/pffdtd-engine"
export PFFDTD_EXTRA_TEST_ENGINES="sycl"
pytest --cov=pffdtd --cov-branch --cov-report=lcov:cmake-build-coverage/cov-python.info

xcrun llvm-profdata merge -sparse cmake-build-coverage/coverage-*.profraw -o cmake-build-coverage/coverage.profdata
xcrun llvm-cov export "$PFFDTD_ENGINE_EXE" -instr-profile=cmake-build-coverage/coverage.profdata -ignore-filename-regex='(^|/)_deps/' -format=lcov > cmake-build-coverage/cov-cpp.info

lcov -o cmake-build-coverage/cov-merged.info -a cmake-build-coverage/cov-cpp.info -a cmake-build-coverage/cov-python.info
genhtml cmake-build-coverage/cov-merged.info -o cmake-build-coverage/html
