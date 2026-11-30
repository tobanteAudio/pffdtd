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
#include <memory>
#include <vector>

namespace pffdtd {

// Keep release() calls on non-null objects, including when rotating buffer owners.
struct MetalRelease {
  template<typename T>
  void operator()(T* object) const noexcept {
    object->release();
  }
};

template<typename T>
using MetalPtr = std::unique_ptr<T, MetalRelease>;

template<typename T>
auto adoptMetal(T* object) -> MetalPtr<T> {
  return MetalPtr<T>{object};
}

auto summary(MTL::Device const* device) -> void;

auto makeComputePipeline(MTL::Library* library, char const* function) -> MetalPtr<MTL::ComputePipelineState>;

template<typename T>
auto makeEmptyBuffer(MTL::Device* device, int64_t count, MTL::ResourceOptions mode) -> MetalPtr<MTL::Buffer> {
  auto const size           = static_cast<size_t>(count) * sizeof(T);
  auto const allocationSize = std::max(size, sizeof(T));
  auto buf                  = adoptMetal(device->newBuffer(allocationSize, mode));
  PFFDTD_ASSERT(buf);
  PFFDTD_ASSERT(buf->contents() != nullptr);
  std::memset(buf->contents(), 0, allocationSize);
  return buf;
}

template<typename T>
auto makeBuffer(MTL::Device* device, std::vector<T> const& data, MTL::ResourceOptions mode) -> MetalPtr<MTL::Buffer> {
  if (data.empty()) {
    return makeEmptyBuffer<T>(device, 0, mode);
  }

  auto buf = adoptMetal(device->newBuffer(data.data(), data.size() * sizeof(T), mode));
  PFFDTD_ASSERT(buf);
  return buf;
}

} // namespace pffdtd
