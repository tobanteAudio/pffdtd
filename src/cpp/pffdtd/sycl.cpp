// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2024 Tobias Hienzsch

#include "sycl.hpp"

#include "pffdtd/backend_availability.hpp"
#include "pffdtd/log.hpp"

namespace pffdtd {

auto makeSyclQueue(Precision precision) -> sycl::queue {
  // USM pointers do not establish dependencies between kernels.
  auto const properties
      = sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}};
  if (precision == Precision::Float) {
    return sycl::queue{properties};
  }

  auto const selector = [](sycl::device const& device) {
    return device.has(sycl::aspect::fp64) ? sycl::default_selector_v(device) : -1;
  };
  return sycl::queue{selector, properties};
}

auto syclAvailable(Precision precision) -> bool {
  try {
    static_cast<void>(makeSyclQueue(precision));
    return true;
  } catch (sycl::exception const&) { return false; }
}

SyclDeviceMemory::~SyclDeviceMemory() {
  // A submission may fail while earlier commands still use the allocations.
  queue_.wait();
  for (auto* ptr : allocations_) {
    if (ptr != nullptr) {
      sycl::free(ptr, queue_);
    }
  }
}

auto elapsedTime(sycl::event const& startEvent, sycl::event const& endEvent) -> std::chrono::nanoseconds {
  auto const start = startEvent.get_profiling_info<sycl::info::event_profiling::command_start>();
  auto const end   = endEvent.get_profiling_info<sycl::info::event_profiling::command_end>();
  return std::chrono::nanoseconds{end - start};
}

auto elapsedTime(sycl::event const& event) -> std::chrono::nanoseconds { return elapsedTime(event, event); }

auto toString(sycl::info::device_type type) -> std::string {
  switch (type) {
    case sycl::info::device_type::cpu: return "CPU";
    case sycl::info::device_type::gpu: return "GPU";
    case sycl::info::device_type::accelerator: return "Accelerator";
    case sycl::info::device_type::custom: return "Custom";
    case sycl::info::device_type::automatic: return "Automatic";
    case sycl::info::device_type::host: return "Host";
    case sycl::info::device_type::all: return "All";
  }

  return "Unkown";
}

auto summary(sycl::device const& dev) -> void {
  auto const vendor           = dev.get_info<sycl::info::device::vendor>();
  auto const name             = dev.get_info<sycl::info::device::name>();
  auto const type             = dev.get_info<sycl::info::device::device_type>();
  auto const driverVersion    = dev.get_info<sycl::info::device::driver_version>();
  auto const clockFrequency   = dev.get_info<sycl::info::device::max_clock_frequency>();
  auto const computeUnits     = dev.get_info<sycl::info::device::max_compute_units>();
  auto const workGroupSize    = dev.get_info<sycl::info::device::max_work_group_size>();
  auto const workItemSize     = dev.get_info<sycl::info::device::max_work_item_sizes<3>>();
  auto const allocSize        = dev.get_info<sycl::info::device::max_mem_alloc_size>();
  auto const globalMemorySize = dev.get_info<sycl::info::device::global_mem_size>();
  auto const localMemorySize  = dev.get_info<sycl::info::device::local_mem_size>();
  auto const hasProfiling     = dev.get_info<sycl::info::device::queue_profiling>();
  auto const extensions       = dev.get_info<sycl::info::device::extensions>();

  Log::info("----------------------------------------");
  Log::info("Vendor: {}", vendor);
  Log::info("Name: {}", name);
  Log::info("Type: {}", toString(type));
  Log::info("Driver: {}", driverVersion);
  Log::info("Has queue profiling: {}", hasProfiling ? "true" : "false");
  Log::info("Global memory: {} GB", globalMemorySize / 1'000'000'000);
  Log::info("Local memory: {} KB", localMemorySize / 1000);
  Log::info("Max alloc size: {} GB", allocSize / 1'000'000'000);
  Log::info("Max clock frequency: {} Hz", clockFrequency);
  Log::info("Max compute units: {}", computeUnits);
  Log::info("Max work group size: {}", workGroupSize);
  Log::info("Max work item size: [{},{},{}]", workItemSize[0], workItemSize[1], workItemSize[2]);
  Log::info("Extension:");
  for (auto const& ext : extensions) {
    Log::info("  - '{}'", ext);
  }
}

} // namespace pffdtd
