// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2024 Tobias Hienzsch

#pragma once

#if not defined(PFFDTD_HAS_METAL)
  #error "Metal must be enabled in CMake via PFFDTD_ENABLE_METAL"
#endif

#include "pffdtd/assert.hpp"

#include <fmt/core.h>
#include <fmt/format.h>

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pffdtd {

inline void summary(MTL::Device const* device) {
  fmt::println("- Device {}", device->name()->utf8String());
  fmt::println("  - Unified memory: {}", device->hasUnifiedMemory());
  fmt::println("  - Max buffer length {} MB", device->maxBufferLength() / 1'000'000);
  fmt::println("  - Recommended max working set size: {} MB", device->recommendedMaxWorkingSetSize() / 1'000'000);
  fmt::println("  - Max transfer rate: {}", device->maxTransferRate());
  fmt::println("  - Max threads per threadgroup: {}", device->maxThreadsPerThreadgroup().width);
  fmt::println("  - Max threadgroup memory size: {} bytes\n", device->maxThreadgroupMemoryLength());
}

inline auto makeComputePipeline(MTL::Library* library, char const* function)
    -> NS::SharedPtr<MTL::ComputePipelineState> {
  auto const kernel = NS::TransferPtr(library->newFunction(NS::String::string(function, NS::UTF8StringEncoding)));
  PFFDTD_ASSERT(kernel);

  NS::Error* error    = nullptr;
  auto const pipeline = NS::TransferPtr(library->device()->newComputePipelineState(kernel.get(), &error));
  PFFDTD_ASSERT(error == nullptr);
  PFFDTD_ASSERT(pipeline);

  fmt::println("- {}:", function);
  fmt::println("  - threadExecutionWidth = {}", pipeline->threadExecutionWidth());
  fmt::println("  - maxTotalThreadsPerThreadgroup = {}", pipeline->maxTotalThreadsPerThreadgroup());
  fmt::println("  - staticThreadgroupMemoryLength = {}\n", pipeline->staticThreadgroupMemoryLength());

  return pipeline;
}

template<typename T>
auto makeEmptyBuffer(MTL::Device* device, int64_t count, MTL::ResourceOptions mode) -> NS::SharedPtr<MTL::Buffer> {
  auto const size           = static_cast<size_t>(count) * sizeof(T);
  auto const allocationSize = std::max(size, sizeof(T));
  auto const buf            = NS::TransferPtr(device->newBuffer(allocationSize, mode));
  PFFDTD_ASSERT(buf);
  PFFDTD_ASSERT(buf->contents() != nullptr);
  std::memset(buf->contents(), 0, allocationSize);
  return buf;
}

template<typename T>
auto makeBuffer(MTL::Device* device, std::vector<T> const& data, MTL::ResourceOptions mode)
    -> NS::SharedPtr<MTL::Buffer> {
  if (data.empty()) {
    return makeEmptyBuffer<T>(device, 0, mode);
  }

  auto const buf = NS::TransferPtr(device->newBuffer(data.data(), data.size() * sizeof(T), mode));
  PFFDTD_ASSERT(buf);
  return buf;
}

} // namespace pffdtd
