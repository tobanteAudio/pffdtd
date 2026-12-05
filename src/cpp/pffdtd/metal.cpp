// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 Tobias Hienzsch
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "metal.hpp"

#include "pffdtd/backend_availability.hpp"
#include "pffdtd/print.hpp"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

namespace pffdtd {

auto metalAvailable(Precision precision) -> bool {
  if (precision != Precision::Float) {
    return false;
  }

  auto const pool   = adoptMetal(NS::AutoreleasePool::alloc()->init());
  auto const device = adoptMetal(MTL::CreateSystemDefaultDevice());
  return device != nullptr;
}

void summary(MTL::Device const* device) {
  stdex::println("- Device {}", device->name()->utf8String());
  stdex::println("  - Unified memory: {}", device->hasUnifiedMemory());
  stdex::println("  - Max buffer length {} MB", device->maxBufferLength() / 1'000'000);
  stdex::println("  - Recommended max working set size: {} MB", device->recommendedMaxWorkingSetSize() / 1'000'000);
  stdex::println("  - Max transfer rate: {}", device->maxTransferRate());
  stdex::println("  - Max threads per threadgroup: {}", device->maxThreadsPerThreadgroup().width);
  stdex::println("  - Max threadgroup memory size: {} bytes\n", device->maxThreadgroupMemoryLength());
}

auto makeComputePipeline(MTL::Library* library, char const* function) -> MetalPtr<MTL::ComputePipelineState> {
  auto const kernel = adoptMetal(library->newFunction(NS::String::string(function, NS::UTF8StringEncoding)));
  PFFDTD_ASSERT(kernel);

  NS::Error* error = nullptr;
  auto pipeline    = adoptMetal(library->device()->newComputePipelineState(kernel.get(), &error));
  PFFDTD_ASSERT(error == nullptr);
  PFFDTD_ASSERT(pipeline);

  stdex::println("- {}:", function);
  stdex::println("  - threadExecutionWidth = {}", pipeline->threadExecutionWidth());
  stdex::println("  - maxTotalThreadsPerThreadgroup = {}", pipeline->maxTotalThreadsPerThreadgroup());
  stdex::println("  - staticThreadgroupMemoryLength = {}\n", pipeline->staticThreadgroupMemoryLength());

  return pipeline;
}
} // namespace pffdtd
