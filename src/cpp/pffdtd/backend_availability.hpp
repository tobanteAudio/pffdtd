// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 Tobias Hienzsch

#pragma once

#include "pffdtd/precision.hpp"

namespace pffdtd {

[[nodiscard]] constexpr auto cpuAvailable(Precision) -> bool { return true; }

#if defined(PFFDTD_HAS_CUDA)
[[nodiscard]] auto cudaAvailable(Precision precision) -> bool;
#else
[[nodiscard]] constexpr auto cudaAvailable(Precision) -> bool { return false; }
#endif

#if defined(PFFDTD_HAS_METAL)
[[nodiscard]] auto metalAvailable(Precision precision) -> bool;
#else
[[nodiscard]] constexpr auto metalAvailable(Precision) -> bool { return false; }
#endif

#if defined(PFFDTD_HAS_SYCL)
[[nodiscard]] auto syclAvailable(Precision precision) -> bool;
#else
[[nodiscard]] constexpr auto syclAvailable(Precision) -> bool { return false; }
#endif

} // namespace pffdtd
