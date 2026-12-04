// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2024 Tobias Hienzsch

#pragma once

#include "pffdtd/precision.hpp"
#include "pffdtd/time.hpp"

#if not defined(PFFDTD_HAS_SYCL)
  #error "SYCL must be enabled in CMake via PFFDTD_ENABLE_SYCL_ACPP or PFFDTD_ENABLE_SYCL_ONEAPI"
#endif

#include <sycl/sycl.hpp>

#include <cstddef>
#include <new>
#include <string>
#include <vector>

namespace pffdtd {

[[nodiscard]] auto makeSyclQueue(Precision precision) -> sycl::queue;

struct SyclDeviceMemory {
  explicit SyclDeviceMemory(sycl::queue& queue) : queue_{queue} { }

  ~SyclDeviceMemory();

  SyclDeviceMemory(SyclDeviceMemory const&)                    = delete;
  auto operator=(SyclDeviceMemory const&) -> SyclDeviceMemory& = delete;

  template<typename T>
  [[nodiscard]] auto allocate(std::size_t count) -> T* {
    if (count == 0) {
      return nullptr;
    }

    auto& allocation = allocations_.emplace_back(nullptr);
    auto* ptr        = sycl::malloc_device<T>(count, queue_);
    if (ptr == nullptr) {
      throw std::bad_alloc{};
    }
    allocation = ptr;
    return ptr;
  }

  template<typename T>
  [[nodiscard]] auto allocateZeroed(std::size_t count) -> T* {
    auto* ptr = allocate<T>(count);
    if (ptr != nullptr) {
      queue_.fill(ptr, T{}, count);
    }
    return ptr;
  }

  // Keep the source vector alive until the queued copy completes.
  template<typename T>
  [[nodiscard]] auto upload(std::vector<T> const& values) -> T const* {
    auto* ptr = allocate<T>(values.size());
    if (ptr != nullptr) {
      queue_.copy(values.data(), ptr, values.size());
    }
    return ptr;
  }

  private:
  sycl::queue& queue_;
  std::vector<void*> allocations_;
};

[[nodiscard]] auto elapsedTime(sycl::event const& event) -> std::chrono::nanoseconds;
[[nodiscard]] auto elapsedTime(sycl::event const& startEvent, sycl::event const& endEvent) -> std::chrono::nanoseconds;

auto toString(sycl::info::device_type type) -> std::string;
auto summary(sycl::device const& dev) -> void;

} // namespace pffdtd
