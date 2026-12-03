<!-- SPDX-License-Identifier: MIT -->
<!-- SPDX-FileCopyrightText: 2024 Tobias Hienzsch -->

# Build

- For builds without conan these CMake options can be removed:
  - `-D CMAKE_PROJECT_TOP_LEVEL_INCLUDES`
  - `-D CONAN_HOST_PROFILE`

```shell
cd /path/to/pffdtd

# Only required if building with conan package manager. Optional on Linux & macOS
git clone https://github.com/conan-io/cmake-conan.git -b develop2 external/cmake-conan
```

## Linux

```shell
# Always required
sudo dnf install libomp-devel ninja-build # Fedora
sudo apt install libomp-dev ninja-build   # Ubuntu

# Can be skipped if building with conan package manager
sudo dnf install hdf5-devel fmt-devel cli11-devel # Fedora
sudo apt install libhdf5-dev libfmt-dev libcli11-dev # Ubuntu
```

### GCC or Clang

```shell
cmake -S . -B build -G Ninja -D CMAKE_BUILD_TYPE=Release -D CMAKE_PROJECT_TOP_LEVEL_INCLUDES=external/cmake-conan/conan_provider.cmake
```

### AdaptiveCPP

Assumes that `AdaptiveCPP` was build with `clang++`:

```shell
cmake -S . -B build -G Ninja -D CMAKE_BUILD_TYPE=Release -D CMAKE_C_COMPILER=clang -D CMAKE_CXX_COMPILER=clang++ -D PFFDTD_ENABLE_SYCL_ACPP=ON -D AdaptiveCpp_DIR=/usr/local/lib/cmake/AdaptiveCpp -D ACPP_TARGETS="generic" -D CMAKE_PROJECT_TOP_LEVEL_INCLUDES=external/cmake-conan/conan_provider.cmake
```

### Intel oneAPI

- <https://www.intel.com/content/www/us/en/developer/tools/oneapi/toolkits.html#base-kit>
- Nvidia:
  - Drivers
  - <https://developer.codeplay.com/products/oneapi/nvidia/2024.2.1/guides/get-started-guide-nvidia>
  - <https://www.server-world.info/en/note?os=Ubuntu_24.04&p=nvidia&f=2>

```shell
source /opt/intel/oneapi/setvars.sh

SETVARS_ARGS="--force" cmake -S. -B build -G Ninja -D CMAKE_BUILD_TYPE=Release -D CMAKE_C_COMPILER=icx -D CMAKE_CXX_COMPILER=icpx -D PFFDTD_ENABLE_SYCL_ONEAPI=ON -D CMAKE_PROJECT_TOP_LEVEL_INCLUDES=external/cmake-conan/conan_provider.cmake -D CONAN_HOST_PROFILE=../cmake/profile/linux-sycl-2026.02
cmake --build build

# Using hyper-threads is usally a slow down. Use the number of physical cores.
export DPCPP_CPU_PLACES=cores
export DPCPP_CPU_CU_AFFINITY=spread
export DPCPP_CPU_NUM_CUS=16
./run_2d.sh
```

### CUDA

```shell
cmake -S. -B build -G Ninja -D CMAKE_BUILD_TYPE=Release -D CMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -D PFFDTD_ENABLE_CUDA=ON -D CMAKE_PROJECT_TOP_LEVEL_INCLUDES=external/cmake-conan/conan_provider.cmake
```

## macOS

```sh
brew install cli11 fmt hdf5 libomp
cmake -B build -G Ninja -D CMAKE_BUILD_TYPE=Release -D OpenMP_ROOT=`brew list libomp | grep libomp.a | sed -E "s/\/lib\/.*//"`
```

### Coverage

```sh
brew install lcov

cmake -B cmake-build-coverage -G Ninja -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_FLAGS="-fno-fast-math -ffp-contract=off -fprofile-instr-generate -fcoverage-mapping" -D OpenMP_ROOT=`brew list libomp | grep libomp.a | sed -E "s/\/lib\/.*//"`
cmake --build cmake-build-coverage

export LLVM_PROFILE_FILE="coverage-%p.profraw"
export PFFDTD_ENGINE_EXE="cmake-build-coverage/src/cpp/pffdtd-engine"
pytest --cov=pffdtd --cov-branch --cov-report=lcov:cov-python.info

xcrun llvm-profdata merge -sparse coverage-*.profraw -o coverage.profdata
xcrun llvm-cov export "$PFFDTD_ENGINE_EXE" -instr-profile=coverage.profdata -ignore-filename-regex='(^|/)_deps/' -format=lcov > coverage.lcov

lcov -o cov-merged.info -a cov-cpp.lcov -a cov-python.info
genhtml cov-merged.info -o cmake-build-coverage/html
open cmake-build-coverage/html/index.html
```

## Windows

```shell
winget install -e --id Kitware.CMake
winget install -e --id Ninja-build.Ninja
winget install -e --id JFrog.Conan
```

### MSVC

```shell
cmake -S . -B build -G Ninja -D CMAKE_BUILD_TYPE=Release -D CMAKE_PROJECT_TOP_LEVEL_INCLUDES=external/cmake-conan/conan_provider.cmake
```

### Clang

Currently not supported. Has issues building HDF5 from source via conan.

### Intel oneAPI

```shell
# Use "Intel oneAPI command prompt" application
# Or: Set environment variables
. 'C:\Program Files (x86)\Intel\oneAPI\setvars.bat'

cmake -S . -B build -G Ninja -D PFFDTD_ENABLE_SYCL_ONEAPI=ON -D CMAKE_BUILD_TYPE=Release -D CMAKE_C_COMPILER=icx -D CMAKE_CXX_COMPILER=icx -D CMAKE_PROJECT_TOP_LEVEL_INCLUDES=external/cmake-conan/conan_provider.cmake -D CONAN_HOST_PROFILE=../cmake/profile/windows_sycl
```
