// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2024 Tobias Hienzsch
#include "engine_metal_3d.hpp"

#include "pffdtd/assert.hpp"
#include "pffdtd/engine_metal.hpp"
#include "pffdtd/metal.hpp"
#include "pffdtd/progress.hpp"
#include "pffdtd/time.hpp"
#include "pffdtd/utility.hpp"

#include <fmt/core.h>
#include <fmt/format.h>

#include <algorithm>
#include <utility>
#include <vector>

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

auto threadsPerThreadgroup3D(MTL::ComputePipelineState const* pipeline) -> MTL::Size {
  auto const width      = pipeline->threadExecutionWidth();
  auto const maxThreads = pipeline->maxTotalThreadsPerThreadgroup();
  PFFDTD_ASSERT(width > 0);
  PFFDTD_ASSERT(maxThreads >= width);

  auto const rows  = std::min(NS::UInteger{2}, maxThreads / width);
  auto const depth = std::min(NS::UInteger{2}, maxThreads / (width * rows));
  return MTL::Size::Make(width, rows, depth);
}

template<typename Real>
auto run(Simulation3D const& sim) {
  auto const pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  PFFDTD_ASSERT(sim.grid == Grid::CART);

  // Device
  auto const device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
  PFFDTD_ASSERT(device);
  summary(device.get());

  // Library
  auto const library = NS::TransferPtr(device->newDefaultLibrary());
  PFFDTD_ASSERT(library);

  auto const kernelAirCart         = makeComputePipeline(library.get(), "pffdtd::sim3d::airUpdateCart");
  auto const kernelRigidCart       = makeComputePipeline(library.get(), "pffdtd::sim3d::rigidUpdateCart");
  auto const kernelCopyFromGrid    = makeComputePipeline(library.get(), "pffdtd::sim3d::copyFromGrid");
  auto const kernelCopyToGrid      = makeComputePipeline(library.get(), "pffdtd::sim3d::copyToGrid");
  auto const kernelBoundaryLossFD  = makeComputePipeline(library.get(), "pffdtd::sim3d::boundaryLossFD");
  auto const kernelBoundaryLossABC = makeComputePipeline(library.get(), "pffdtd::sim3d::boundaryLossABC");
  auto const kernelFlipHaloXY      = makeComputePipeline(library.get(), "pffdtd::sim3d::flipHaloXY");
  auto const kernelFlipHaloXZ      = makeComputePipeline(library.get(), "pffdtd::sim3d::flipHaloXZ");
  auto const kernelFlipHaloYZ      = makeComputePipeline(library.get(), "pffdtd::sim3d::flipHaloYZ");
  auto const kernelAddSource       = makeComputePipeline(library.get(), "pffdtd::sim3d::addSource");
  auto const kernelReadOutput      = makeComputePipeline(library.get(), "pffdtd::sim3d::readOutput");

  auto const airThreads      = threadsPerThreadgroup3D(kernelAirCart.get());
  auto const rigidThreads    = threadsPerThreadgroup1D(kernelRigidCart.get());
  auto const copyFromThreads = threadsPerThreadgroup1D(kernelCopyFromGrid.get());
  auto const copyToThreads   = threadsPerThreadgroup1D(kernelCopyToGrid.get());
  auto const lossFDThreads   = threadsPerThreadgroup1D(kernelBoundaryLossFD.get());
  auto const lossABCThreads  = threadsPerThreadgroup1D(kernelBoundaryLossABC.get());
  auto const haloXYThreads   = threadsPerThreadgroup2D(kernelFlipHaloXY.get());
  auto const haloXZThreads   = threadsPerThreadgroup2D(kernelFlipHaloXZ.get());
  auto const haloYZThreads   = threadsPerThreadgroup2D(kernelFlipHaloYZ.get());
  auto const sourceThreads   = threadsPerThreadgroup1D(kernelAddSource.get());
  auto const outputThreads   = threadsPerThreadgroup1D(kernelReadOutput.get());

  auto const Nx   = sim.Nx;
  auto const Ny   = sim.Ny;
  auto const Nz   = sim.Nz;
  auto const NzNy = Nz * Ny;
  auto const Npts = sim.Npts;
  auto const Nb   = sim.Nb;
  auto const Nbl  = sim.Nbl;
  auto const Nba  = sim.Nba;
  auto const Nr   = sim.Nr;
  auto const Ns   = sim.Ns;
  auto const Nt   = sim.Nt;

  auto const lo2 = static_cast<Real>(sim.lo2);
  auto const sl2 = static_cast<Real>(sim.sl2);
  auto const l   = static_cast<Real>(sim.l);
  auto const a1  = static_cast<Real>(sim.a1);
  auto const a2  = static_cast<Real>(sim.a2);

  auto const in_sigs_real   = convertTo<Real>(sim.in_sigs);
  auto const ssaf_bnl_real  = convertTo<Real>(sim.ssaf_bnl);
  auto const mat_beta_real  = convertTo<Real>(sim.mat_beta);
  auto const mat_quads_real = convertTo<Real>(sim.mat_quads);

  fmt::println("COPY-BUFFERS");
  auto const out_ixyz  = makeBuffer(device.get(), sim.out_ixyz, MTL::ResourceStorageModeShared);
  auto const in_ixyz   = makeBuffer(device.get(), sim.in_ixyz, MTL::ResourceStorageModeShared);
  auto const in_sigs   = makeBuffer(device.get(), in_sigs_real, MTL::ResourceStorageModeShared);
  auto const adj_bn    = makeBuffer(device.get(), sim.adj_bn, MTL::ResourceStorageModeShared);
  auto const bn_mask   = makeBuffer(device.get(), sim.bn_mask, MTL::ResourceStorageModeShared);
  auto const bn_ixyz   = makeBuffer(device.get(), sim.bn_ixyz, MTL::ResourceStorageModeShared);
  auto const bnl_ixyz  = makeBuffer(device.get(), sim.bnl_ixyz, MTL::ResourceStorageModeShared);
  auto const bna_ixyz  = makeBuffer(device.get(), sim.bna_ixyz, MTL::ResourceStorageModeShared);
  auto const ssaf_bnl  = makeBuffer(device.get(), ssaf_bnl_real, MTL::ResourceStorageModeShared);
  auto const mat_beta  = makeBuffer(device.get(), mat_beta_real, MTL::ResourceStorageModeShared);
  auto const mat_bnl   = makeBuffer(device.get(), sim.mat_bnl, MTL::ResourceStorageModeShared);
  auto const Mb        = makeBuffer(device.get(), sim.Mb, MTL::ResourceStorageModeShared);
  auto const mat_quads = makeBuffer(device.get(), mat_quads_real, MTL::ResourceStorageModeShared);
  auto const Q_bna     = makeBuffer(device.get(), sim.Q_bna, MTL::ResourceStorageModeShared);

  fmt::println("EMPTY-BUFFERS");
  auto u0          = makeEmptyBuffer<Real>(device.get(), Npts, MTL::ResourceStorageModeShared);
  auto u1          = makeEmptyBuffer<Real>(device.get(), Npts, MTL::ResourceStorageModeShared);
  auto u0b         = makeEmptyBuffer<Real>(device.get(), Nbl, MTL::ResourceStorageModeShared);
  auto u1b         = makeEmptyBuffer<Real>(device.get(), Nbl, MTL::ResourceStorageModeShared);
  auto u2b         = makeEmptyBuffer<Real>(device.get(), Nbl, MTL::ResourceStorageModeShared);
  auto const u2ba  = makeEmptyBuffer<Real>(device.get(), Nba, MTL::ResourceStorageModeShared);
  auto const gh1   = makeEmptyBuffer<Real>(device.get(), Nbl * MMb, MTL::ResourceStorageModeShared);
  auto const vh1   = makeEmptyBuffer<Real>(device.get(), Nbl * MMb, MTL::ResourceStorageModeShared);
  auto const u_out = makeEmptyBuffer<Real>(device.get(), Nr * Nt, MTL::ResourceStorageModeShared);

  auto const c = Constants3D<Real>{
      .l    = l,
      .lo2  = lo2,
      .sl2  = sl2,
      .a1   = a1,
      .a2   = a2,
      .Nx   = Nx,
      .Ny   = Ny,
      .Nz   = Nz,
      .NzNy = NzNy,
      .Nb   = Nb,
      .Nbl  = Nbl,
      .Nba  = Nba,
      .Ns   = Ns,
      .Nr   = Nr,
      .Nt   = Nt,
  };
  auto const constants = NS::TransferPtr(device->newBuffer(&c, sizeof(c), MTL::ResourceStorageModeShared));

  PFFDTD_ASSERT(constants);

  // Queue
  auto const commandQueue = NS::TransferPtr(device->newCommandQueue());
  PFFDTD_ASSERT(commandQueue);

  fmt::println("START");
  auto const start = getTime();
  for (int64_t n = 0; n < Nt; n++) {
    auto const sampleStart = getTime();

    auto const timestepPool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto* commandBuffer     = commandQueue->commandBuffer();
    auto const timestep     = NS::TransferPtr(device->newBuffer(&n, sizeof(n), MTL::ResourceStorageModeShared));
    PFFDTD_ASSERT(timestep);

    // Copy the previous state at the absorbing boundary.
    auto* copyToABC = commandBuffer->computeCommandEncoder();
    copyToABC->setComputePipelineState(kernelCopyFromGrid.get());
    copyToABC->setBuffer(u2ba.get(), 0, 0);
    copyToABC->setBuffer(u0.get(), 0, 1);
    copyToABC->setBuffer(bna_ixyz.get(), 0, 2);
    copyToABC->dispatchThreads(MTL::Size::Make(Nba, 1, 1), copyFromThreads);
    copyToABC->endEncoding();

    // Flip halo XY
    auto* flipHaloXY = commandBuffer->computeCommandEncoder();
    flipHaloXY->setComputePipelineState(kernelFlipHaloXY.get());
    flipHaloXY->setBuffer(u1.get(), 0, 0);
    flipHaloXY->setBuffer(constants.get(), 0, 1);
    flipHaloXY->dispatchThreads(MTL::Size::Make(Ny, Nx, 1), haloXYThreads);
    flipHaloXY->endEncoding();

    // Flip halo XZ
    auto* flipHaloXZ = commandBuffer->computeCommandEncoder();
    flipHaloXZ->setComputePipelineState(kernelFlipHaloXZ.get());
    flipHaloXZ->setBuffer(u1.get(), 0, 0);
    flipHaloXZ->setBuffer(constants.get(), 0, 1);
    flipHaloXZ->dispatchThreads(MTL::Size::Make(Nz, Nx, 1), haloXZThreads);
    flipHaloXZ->endEncoding();

    // Flip halo YZ
    auto* flipHaloYZ = commandBuffer->computeCommandEncoder();
    flipHaloYZ->setComputePipelineState(kernelFlipHaloYZ.get());
    flipHaloYZ->setBuffer(u1.get(), 0, 0);
    flipHaloYZ->setBuffer(constants.get(), 0, 1);
    flipHaloYZ->dispatchThreads(MTL::Size::Make(Nz, Ny, 1), haloYZThreads);
    flipHaloYZ->endEncoding();

    // Air update
    auto* airUpdate = commandBuffer->computeCommandEncoder();
    airUpdate->setComputePipelineState(kernelAirCart.get());
    airUpdate->setBuffer(u0.get(), 0, 0);
    airUpdate->setBuffer(u1.get(), 0, 1);
    airUpdate->setBuffer(bn_mask.get(), 0, 2);
    airUpdate->setBuffer(constants.get(), 0, 3);
    airUpdate->dispatchThreads(MTL::Size::Make(Nz - 2, Ny - 2, Nx - 2), airThreads);
    airUpdate->endEncoding();

    // ABC loss
    auto* abcLoss = commandBuffer->computeCommandEncoder();
    abcLoss->setComputePipelineState(kernelBoundaryLossABC.get());
    abcLoss->setBuffer(u0.get(), 0, 0);
    abcLoss->setBuffer(u2ba.get(), 0, 1);
    abcLoss->setBuffer(Q_bna.get(), 0, 2);
    abcLoss->setBuffer(bna_ixyz.get(), 0, 3);
    abcLoss->setBuffer(constants.get(), 0, 4);
    abcLoss->dispatchThreads(MTL::Size::Make(Nba, 1, 1), lossABCThreads);
    abcLoss->endEncoding();

    // Rigid boundary update
    auto* rigidUpdate = commandBuffer->computeCommandEncoder();
    rigidUpdate->setComputePipelineState(kernelRigidCart.get());
    rigidUpdate->setBuffer(u0.get(), 0, 0);
    rigidUpdate->setBuffer(u1.get(), 0, 1);
    rigidUpdate->setBuffer(bn_ixyz.get(), 0, 2);
    rigidUpdate->setBuffer(adj_bn.get(), 0, 3);
    rigidUpdate->setBuffer(constants.get(), 0, 4);
    rigidUpdate->dispatchThreads(MTL::Size::Make(Nb, 1, 1), rigidThreads);
    rigidUpdate->endEncoding();

    if (Nbl > 0) {
      // Copy lossy boundary nodes to their state buffer.
      auto* copyToBoundary = commandBuffer->computeCommandEncoder();
      copyToBoundary->setComputePipelineState(kernelCopyFromGrid.get());
      copyToBoundary->setBuffer(u0b.get(), 0, 0);
      copyToBoundary->setBuffer(u0.get(), 0, 1);
      copyToBoundary->setBuffer(bnl_ixyz.get(), 0, 2);
      copyToBoundary->dispatchThreads(MTL::Size::Make(Nbl, 1, 1), copyFromThreads);
      copyToBoundary->endEncoding();

      // Apply frequency-dependent boundary loss.
      auto* boundaryLoss = commandBuffer->computeCommandEncoder();
      boundaryLoss->setComputePipelineState(kernelBoundaryLossFD.get());
      boundaryLoss->setBuffer(u0b.get(), 0, 0);
      boundaryLoss->setBuffer(u2b.get(), 0, 1);
      boundaryLoss->setBuffer(vh1.get(), 0, 2);
      boundaryLoss->setBuffer(gh1.get(), 0, 3);
      boundaryLoss->setBuffer(ssaf_bnl.get(), 0, 4);
      boundaryLoss->setBuffer(mat_bnl.get(), 0, 5);
      boundaryLoss->setBuffer(mat_beta.get(), 0, 6);
      boundaryLoss->setBuffer(mat_quads.get(), 0, 7);
      boundaryLoss->setBuffer(Mb.get(), 0, 8);
      boundaryLoss->setBuffer(constants.get(), 0, 9);
      boundaryLoss->dispatchThreads(MTL::Size::Make(Nbl, 1, 1), lossFDThreads);
      boundaryLoss->endEncoding();

      // Copy the updated lossy boundary nodes back to the grid.
      auto* copyFromBoundary = commandBuffer->computeCommandEncoder();
      copyFromBoundary->setComputePipelineState(kernelCopyToGrid.get());
      copyFromBoundary->setBuffer(u0.get(), 0, 0);
      copyFromBoundary->setBuffer(u0b.get(), 0, 1);
      copyFromBoundary->setBuffer(bnl_ixyz.get(), 0, 2);
      copyFromBoundary->dispatchThreads(MTL::Size::Make(Nbl, 1, 1), copyToThreads);
      copyFromBoundary->endEncoding();
    }

    // Read receiver
    auto* readOutput = commandBuffer->computeCommandEncoder();
    readOutput->setComputePipelineState(kernelReadOutput.get());
    readOutput->setBuffer(u_out.get(), 0, 0);
    readOutput->setBuffer(u1.get(), 0, 1);
    readOutput->setBuffer(out_ixyz.get(), 0, 2);
    readOutput->setBuffer(constants.get(), 0, 3);
    readOutput->setBuffer(timestep.get(), 0, 4);
    readOutput->dispatchThreads(MTL::Size::Make(Nr, 1, 1), outputThreads);
    readOutput->endEncoding();

    // Add the source to the next state after the stencil and boundary updates.
    auto* addSource = commandBuffer->computeCommandEncoder();
    addSource->setComputePipelineState(kernelAddSource.get());
    addSource->setBuffer(u0.get(), 0, 0);
    addSource->setBuffer(in_sigs.get(), 0, 1);
    addSource->setBuffer(in_ixyz.get(), 0, 2);
    addSource->setBuffer(constants.get(), 0, 3);
    addSource->setBuffer(timestep.get(), 0, 4);
    addSource->dispatchThreads(MTL::Size::Make(Ns, 1, 1), sourceThreads);
    addSource->endEncoding();

    // Wait
    commandBuffer->commit();
    commandBuffer->waitUntilCompleted();
    PFFDTD_ASSERT(commandBuffer->status() == MTL::CommandBufferStatusCompleted);

    // Rotate buffers
    std::swap(u1, u0);
    std::swap(u2b, u1b);
    std::swap(u1b, u0b);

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

  auto const* output = static_cast<Real const*>(u_out->contents());
  for (auto i{0UL}; i < static_cast<size_t>(Nr * Nt); ++i) {
    sim.u_out[i] = output[i];
  }
}

} // namespace

auto EngineMETAL3D::operator()(Simulation3D const& sim) const -> void {
  PFFDTD_ASSERT(sim.precision == Precision::Float);
  run<float>(sim);
}

} // namespace pffdtd
