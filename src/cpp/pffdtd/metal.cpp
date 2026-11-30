// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 Tobias Hienzsch
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "metal.hpp"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

namespace pffdtd {
void summary(MTL::Device const* device) {
  fmt::println("- Device {}", device->name()->utf8String());
  fmt::println("  - Unified memory: {}", device->hasUnifiedMemory());
  fmt::println("  - Max buffer length {} MB", device->maxBufferLength() / 1'000'000);
  fmt::println("  - Recommended max working set size: {} MB", device->recommendedMaxWorkingSetSize() / 1'000'000);
  fmt::println("  - Max transfer rate: {}", device->maxTransferRate());
  fmt::println("  - Max threads per threadgroup: {}", device->maxThreadsPerThreadgroup().width);
  fmt::println("  - Max threadgroup memory size: {} bytes\n", device->maxThreadgroupMemoryLength());
}

auto makeComputePipeline(MTL::Library* library, char const* function) -> NS::SharedPtr<MTL::ComputePipelineState> {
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
} // namespace pffdtd
