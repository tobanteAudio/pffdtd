// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2024 Tobias Hienzsch

#include "engine_metal_2d.hpp"

#include "pffdtd/engine_metal.hpp"
#include "pffdtd/metal.hpp"
#include "pffdtd/progress.hpp"
#include "pffdtd/time.hpp"

#include <fmt/core.h>
#include <fmt/format.h>

#include <algorithm>
#include <utility>

namespace pffdtd {

namespace {

constexpr auto simdGroupsPerThreadgroup = NS::UInteger{8};

auto threadsPerThreadgroup1D(MTL::ComputePipelineState const* pipeline) -> MTL::Size {
  auto const width      = pipeline->threadExecutionWidth();
  auto const maxThreads = pipeline->maxTotalThreadsPerThreadgroup();
  PFFDTD_ASSERT(width > 0);
  PFFDTD_ASSERT(maxThreads >= width);

  auto const simdGroups = std::min(simdGroupsPerThreadgroup, maxThreads / width);
  return MTL::Size::Make(width * simdGroups, 1, 1);
}

auto threadsPerThreadgroup2D(MTL::ComputePipelineState const* pipeline) -> MTL::Size {
  auto const width      = pipeline->threadExecutionWidth();
  auto const maxThreads = pipeline->maxTotalThreadsPerThreadgroup();
  PFFDTD_ASSERT(width > 0);
  PFFDTD_ASSERT(maxThreads >= width);

  auto const rows = std::min(simdGroupsPerThreadgroup, maxThreads / width);
  return MTL::Size::Make(width, rows, 1);
}

auto toFloat(std::vector<double> const& buf) {
  auto buf32 = std::vector<float>(buf.size());
  std::ranges::transform(buf, buf32.begin(), [](auto v) { return static_cast<float>(v); });
  return buf32;
}

auto run(Simulation2D const& sim) {
  auto const pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  summary(sim);

  auto const Nx          = sim.Nx;
  auto const Ny          = sim.Ny;
  auto const Npts        = Nx * Ny;
  auto const Nt          = sim.Nt;
  auto const Nb          = static_cast<int64_t>(sim.adj_bn.size());
  auto const Ns          = static_cast<int64_t>(sim.in_ixy.size());
  auto const Nr          = static_cast<int64_t>(sim.out_ixy.size());
  auto const loss_factor = sim.loss_factor;
  auto const in_sigs_f32 = toFloat(sim.in_sigs);

  auto const c = Constants2D<float>{
      .Nx         = Nx,
      .Ny         = Ny,
      .Nt         = Nt,
      .l2         = static_cast<float>(sim.l2),
      .lossFactor = static_cast<float>(loss_factor),
  };

  // Device
  auto const device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
  PFFDTD_ASSERT(device);
  summary(device.get());

  // Library
  auto const library = NS::TransferPtr(device->newDefaultLibrary());
  PFFDTD_ASSERT(library);

  auto const airUpdateKernel   = makeComputePipeline(library.get(), "pffdtd::sim2d::airUpdate");
  auto const rigidUpdateKernel = makeComputePipeline(library.get(), "pffdtd::sim2d::boundaryRigid");
  auto const rigidLossKernel   = makeComputePipeline(library.get(), "pffdtd::sim2d::boundaryLoss");
  auto const addSourceKernel   = makeComputePipeline(library.get(), "pffdtd::sim2d::addSource");
  auto const readOutputKernel  = makeComputePipeline(library.get(), "pffdtd::sim2d::readOutput");

  auto const airUpdateThreads   = threadsPerThreadgroup2D(airUpdateKernel.get());
  auto const rigidUpdateThreads = threadsPerThreadgroup1D(rigidUpdateKernel.get());
  auto const rigidLossThreads   = threadsPerThreadgroup1D(rigidLossKernel.get());
  auto const addSourceThreads   = threadsPerThreadgroup1D(addSourceKernel.get());
  auto const readOutputThreads  = threadsPerThreadgroup1D(readOutputKernel.get());

  // Buffer
  auto const in_mask   = makeBuffer(device.get(), sim.in_mask, MTL::ResourceStorageModeShared);
  auto const bn_ixy    = makeBuffer(device.get(), sim.bn_ixy, MTL::ResourceStorageModeShared);
  auto const adj_bn    = makeBuffer(device.get(), sim.adj_bn, MTL::ResourceStorageModeShared);
  auto const out_ixy   = makeBuffer(device.get(), sim.out_ixy, MTL::ResourceStorageModeShared);
  auto const in_ixy    = makeBuffer(device.get(), sim.in_ixy, MTL::ResourceStorageModeShared);
  auto const in_sigs   = makeBuffer(device.get(), in_sigs_f32, MTL::ResourceStorageModeShared);
  auto const constants = NS::TransferPtr(device->newBuffer(&c, sizeof(c), MTL::ResourceStorageModeShared));
  PFFDTD_ASSERT(constants);

  auto u0        = makeEmptyBuffer<float>(device.get(), Npts, MTL::ResourceStorageModeShared);
  auto u1        = makeEmptyBuffer<float>(device.get(), Npts, MTL::ResourceStorageModeShared);
  auto u2        = makeEmptyBuffer<float>(device.get(), Npts, MTL::ResourceStorageModeShared);
  auto const out = makeEmptyBuffer<float>(device.get(), Nr * Nt, MTL::ResourceStorageModeShared);

  // Queue
  auto const commandQueue = NS::TransferPtr(device->newCommandQueue());
  PFFDTD_ASSERT(commandQueue);

  auto const start = getTime();

  for (int64_t n{0}; n < Nt; ++n) {
    auto const sampleStart = getTime();

    auto const timestepPool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto* commandBuffer     = commandQueue->commandBuffer();

    auto const timestep = NS::TransferPtr(device->newBuffer(&n, sizeof(n), MTL::ResourceStorageModeShared));
    PFFDTD_ASSERT(timestep);

    // Air Update
    auto* airUpdate = commandBuffer->computeCommandEncoder();
    airUpdate->setComputePipelineState(airUpdateKernel.get());
    airUpdate->setBuffer(u0.get(), 0, 0);
    airUpdate->setBuffer(u1.get(), 0, 1);
    airUpdate->setBuffer(u2.get(), 0, 2);
    airUpdate->setBuffer(in_mask.get(), 0, 3);
    airUpdate->setBuffer(constants.get(), 0, 4);
    airUpdate->dispatchThreads(MTL::Size::Make(Ny - 2, Nx - 2, 1), airUpdateThreads);
    airUpdate->endEncoding();

    // Rigid Update
    auto* rigidUpdate = commandBuffer->computeCommandEncoder();
    rigidUpdate->setComputePipelineState(rigidUpdateKernel.get());
    rigidUpdate->setBuffer(u0.get(), 0, 0);
    rigidUpdate->setBuffer(u1.get(), 0, 1);
    rigidUpdate->setBuffer(u2.get(), 0, 2);
    rigidUpdate->setBuffer(bn_ixy.get(), 0, 3);
    rigidUpdate->setBuffer(adj_bn.get(), 0, 4);
    rigidUpdate->setBuffer(constants.get(), 0, 5);
    rigidUpdate->dispatchThreads(MTL::Size::Make(Nb, 1, 1), rigidUpdateThreads);
    rigidUpdate->endEncoding();

    // Rigid Loss
    auto* rigidLoss = commandBuffer->computeCommandEncoder();
    rigidLoss->setComputePipelineState(rigidLossKernel.get());
    rigidLoss->setBuffer(u0.get(), 0, 0);
    rigidLoss->setBuffer(u2.get(), 0, 1);
    rigidLoss->setBuffer(bn_ixy.get(), 0, 2);
    rigidLoss->setBuffer(adj_bn.get(), 0, 3);
    rigidLoss->setBuffer(constants.get(), 0, 4);
    rigidLoss->dispatchThreads(MTL::Size::Make(Nb, 1, 1), rigidLossThreads);
    rigidLoss->endEncoding();

    // Add Source
    auto* addSource = commandBuffer->computeCommandEncoder();
    addSource->setComputePipelineState(addSourceKernel.get());
    addSource->setBuffer(u0.get(), 0, 0);
    addSource->setBuffer(in_sigs.get(), 0, 1);
    addSource->setBuffer(in_ixy.get(), 0, 2);
    addSource->setBuffer(timestep.get(), 0, 3);
    addSource->dispatchThreads(MTL::Size::Make(Ns, 1, 1), addSourceThreads);
    addSource->endEncoding();

    // Read Outputs
    auto* readOutput = commandBuffer->computeCommandEncoder();
    readOutput->setComputePipelineState(readOutputKernel.get());
    readOutput->setBuffer(out.get(), 0, 0);
    readOutput->setBuffer(u0.get(), 0, 1);
    readOutput->setBuffer(out_ixy.get(), 0, 2);
    readOutput->setBuffer(constants.get(), 0, 3);
    readOutput->setBuffer(timestep.get(), 0, 4);
    readOutput->dispatchThreads(MTL::Size::Make(Nr, 1, 1), readOutputThreads);
    readOutput->endEncoding();

    // Wait
    commandBuffer->commit();
    commandBuffer->waitUntilCompleted();
    PFFDTD_ASSERT(commandBuffer->status() == MTL::CommandBufferStatusCompleted);

    // Rotate buffers
    std::swap(u2, u1);
    std::swap(u1, u0);

    auto const now           = getTime();
    auto const elapsed       = now - start;
    auto const elapsedSample = now - sampleStart;

    print(
        ProgressReport{
            .n                     = n,
            .Nt                    = Nt,
            .Npts                  = Npts,
            .Nb                    = Nb,
            .elapsed               = elapsed,
            .elapsedSample         = elapsedSample,
            .elapsedAir            = {},
            .elapsedSampleAir      = {},
            .elapsedBoundary       = {},
            .elapsedSampleBoundary = {},
            .numWorkers            = 1,
        }
    );
  }

  auto outputs_f64 = stdex::mdarray<double, stdex::dextents<size_t, 2>>(Nr, Nt);

  auto const* outputs_f32 = static_cast<float const*>(out->contents());
  for (auto i{0UL}; i < static_cast<size_t>(Nr * Nt); ++i) {
    outputs_f64.data()[i] = outputs_f32[i];
  }

  return outputs_f64;
}

} // namespace

auto EngineMETAL2D::operator()(Simulation2D const& sim, Precision precision) const
    -> stdex::mdarray<double, stdex::dextents<size_t, 2>> {
  PFFDTD_ASSERT(precision == Precision::Float);
  return run(sim);
}

} // namespace pffdtd
