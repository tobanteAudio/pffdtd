// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2024 Tobias Hienzsch
#include "engine_sycl_3d.hpp"

#include "pffdtd/assert.hpp"
#include "pffdtd/exception.hpp"
#include "pffdtd/precision.hpp"
#include "pffdtd/progress.hpp"
#include "pffdtd/sycl.hpp"
#include "pffdtd/time.hpp"
#include "pffdtd/utility.hpp"

#include <algorithm>
#include <concepts>
#include <memory>
#include <utility>

namespace pffdtd {

namespace {

template<typename T>
struct RigidUpdateCart;
template<typename T>
struct CopyToBoundary;
template<typename T>
struct ApplyBoundaryLoss;
template<typename T>
struct CopyFromBoundary;
template<typename T>
struct CopyABCs;
template<typename T>
struct FlipHaloXY;
template<typename T>
struct FlipHaloXZ;
template<typename T>
struct FlipHaloYZ;
template<typename T>
struct AddSources;
template<typename T>
struct AirUpdateCart;
template<typename T>
struct LossABC;
template<typename T>
struct ReadOutput;

template<typename Real>
auto run(Simulation3D const& sim) -> void {
  PFFDTD_ASSERT(sim.grid == Grid::CART);

  // USM pointers do not establish dependencies between kernels.
  auto queue = sycl::queue{
      sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
  };
  auto device = queue.get_device();
  summary(device);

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

  auto const outputCount  = static_cast<size_t>(Nr) * static_cast<size_t>(Nt);
  auto const historyCount = static_cast<size_t>(Nbl) * MMb;
  // The host destination must outlive the queue drain in SyclDeviceMemory.
  std::unique_ptr<Real[]> hostOutput;
  auto memory = SyclDeviceMemory{queue};

  auto const* Q_bna     = memory.upload(sim.Q_bna);
  auto const* bn_mask   = memory.upload(sim.bn_mask);
  auto const* adj_bn    = memory.upload(sim.adj_bn);
  auto const* bn_ixyz   = memory.upload(sim.bn_ixyz);
  auto const* bnl_ixyz  = memory.upload(sim.bnl_ixyz);
  auto const* bna_ixyz  = memory.upload(sim.bna_ixyz);
  auto const* in_ixyz   = memory.upload(sim.in_ixyz);
  auto const* out_ixyz  = memory.upload(sim.out_ixyz);
  auto const* in_sigs   = memory.upload(in_sigs_real);
  auto const* mat_beta  = memory.upload(mat_beta_real);
  auto const* mat_bnl   = memory.upload(sim.mat_bnl);
  auto const* mat_quads = memory.upload(mat_quads_real);
  auto const* Mb        = memory.upload(sim.Mb);
  auto const* ssaf_bnl  = memory.upload(ssaf_bnl_real);

  auto* u0          = memory.allocateZeroed<Real>(Npts);
  auto* u1          = memory.allocateZeroed<Real>(Npts);
  auto* u0b         = memory.allocate<Real>(Nbl);
  auto* u1b         = memory.allocateZeroed<Real>(Nbl);
  auto* u2b         = memory.allocateZeroed<Real>(Nbl);
  auto* const u2ba  = memory.allocate<Real>(Nba);
  auto* const vh1   = memory.allocateZeroed<Real>(historyCount);
  auto* const gh1   = memory.allocateZeroed<Real>(historyCount);
  auto* const u_out = memory.allocate<Real>(outputCount);

  queue.wait_and_throw();

  auto elapsedAir      = std::chrono::nanoseconds{0};
  auto elapsedBoundary = std::chrono::nanoseconds{0};
  auto const start     = getTime();

  for (int64_t n = 0; n < Nt; n++) {
    auto const sampleStart = getTime();

    sycl::event airStartEvent;
    if (Nba != 0) {
      // Copy last state ABCs
      airStartEvent = queue.parallel_for<CopyABCs<Real>>(sycl::range<1>(Nba), [=](sycl::id<1> id) {
        auto nb  = id[0];
        u2ba[nb] = u0[bna_ixyz[nb]];
      });
    }

    // Flip halo XY
    auto const haloStartEvent = queue.parallel_for<FlipHaloXY<Real>>(sycl::range<2>(Nx, Ny), [=](sycl::id<2> id) {
      auto const i   = id[0] * NzNy + id[1] * Nz;
      u1[i + 0]      = u1[i + 2];
      u1[i + Nz - 1] = u1[i + Nz - 3];
    });

    if (Nba == 0) {
      airStartEvent = haloStartEvent;
    }

    // Flip halo XZ
    queue.parallel_for<FlipHaloXZ<Real>>(sycl::range<2>(Nx, Nz), [=](sycl::id<2> id) {
      auto const ix = id[0];
      auto const iz = id[1];

      u1[ix * NzNy + 0 * Nz + iz]        = u1[ix * NzNy + 2 * Nz + iz];
      u1[ix * NzNy + (Ny - 1) * Nz + iz] = u1[ix * NzNy + (Ny - 3) * Nz + iz];
    });

    // Flip halo YZ
    queue.parallel_for<FlipHaloYZ<Real>>(sycl::range<2>(Ny, Nz), [=](sycl::id<2> id) {
      auto const iy = id[0];
      auto const iz = id[1];

      u1[0 * NzNy + iy * Nz + iz]        = u1[2 * NzNy + iy * Nz + iz];
      u1[(Nx - 1) * NzNy + iy * Nz + iz] = u1[(Nx - 3) * NzNy + iy * Nz + iz];
    });

    // Air update
    auto airEndEvent
        = queue.parallel_for<AirUpdateCart<Real>>(sycl::range<3>(Nx - 2, Ny - 2, Nz - 2), [=](sycl::id<3> id) {
      auto const ix = id[0] + 1;
      auto const iy = id[1] + 1;
      auto const iz = id[2] + 1;
      auto const ii = ix * NzNy + iy * Nz + iz;

      if ((GET_BIT(bn_mask[ii >> 3], ii % 8)) != 0) {
        return;
      }

      auto partial = a1 * u1[ii] - u0[ii];
      partial += a2 * u1[ii + NzNy];
      partial += a2 * u1[ii - NzNy];
      partial += a2 * u1[ii + Nz];
      partial += a2 * u1[ii - Nz];
      partial += a2 * u1[ii + 1];
      partial += a2 * u1[ii - 1];
      u0[ii] = partial;
    });

    if (Nba != 0) {
      // ABC Loss
      airEndEvent = queue.parallel_for<LossABC<Real>>(sycl::range<1>(Nba), [=](sycl::id<1> id) {
        auto const nb = id[0];
        auto const lQ = l * Q_bna[nb];
        auto const ib = bna_ixyz[nb];
        u0[ib]        = (u0[ib] + lQ * u2ba[nb]) / (Real(1) + lQ);
      });
    }

    sycl::event boundaryStartEvent;
    if (Nb != 0) {
      // Rigid update
      boundaryStartEvent = queue.parallel_for<RigidUpdateCart<Real>>(sycl::range<1>(Nb), [=](sycl::id<1> id) {
        auto const nb   = id[0];
        auto const ii   = bn_ixyz[nb];
        auto const adj  = adj_bn[nb];
        auto const Kint = sycl::popcount(adj);

        auto const _2 = static_cast<Real>(2.0);
        auto const K  = static_cast<Real>(Kint);
        auto const b2 = static_cast<Real>(a2);
        auto const b1 = (_2 - sl2 * K);

        auto partial = b1 * u1[ii] - u0[ii];
        partial += b2 * get_bit_as<Real>(adj, 0) * u1[ii + NzNy];
        partial += b2 * get_bit_as<Real>(adj, 1) * u1[ii - NzNy];
        partial += b2 * get_bit_as<Real>(adj, 2) * u1[ii + Nz];
        partial += b2 * get_bit_as<Real>(adj, 3) * u1[ii - Nz];
        partial += b2 * get_bit_as<Real>(adj, 4) * u1[ii + 1];
        partial += b2 * get_bit_as<Real>(adj, 5) * u1[ii - 1];
        u0[ii] = partial;
      });
    }

    auto boundaryEndEvent = boundaryStartEvent;
    if (Nbl != 0) {
      // Gather lossy boundary state
      queue.parallel_for<CopyToBoundary<Real>>(sycl::range<1>(Nbl), [=](sycl::id<1> id) {
        auto nb = id[0];
        u0b[nb] = u0[bnl_ixyz[nb]];
      });

      // Apply boundary loss
      queue.parallel_for<ApplyBoundaryLoss<Real>>(sycl::range<1>(Nbl), [=](sycl::id<1> id) {
        auto const nb   = static_cast<int64_t>(id[0]);
        auto const _1   = static_cast<Real>(1);
        auto const _2   = static_cast<Real>(2);
        int32_t const k = mat_bnl[nb];

        Real lo2Kbg = lo2 * ssaf_bnl[nb] * mat_beta[k];
        Real fac    = _2 * lo2 * ssaf_bnl[nb] / (_1 + lo2Kbg);

        Real u0bint = u0b[nb];
        Real u2bint = u2b[nb];

        u0bint = (u0bint + lo2Kbg * u2bint) / (_1 + lo2Kbg);

        Real vh1nb[MMb]{};
        for (int8_t m = 0; m < Mb[k]; m++) {
          int64_t const nbm = nb * MMb + m;
          int32_t const mbk = k * MMb + m;
          auto const& tm    = mat_quads[mbk];
          vh1nb[m]          = vh1[nbm];
          u0bint -= fac * (_2 * tm.bDh * vh1nb[m] - tm.bFh * gh1[nbm]);
        }

        Real du = u0bint - u2bint;

        for (int8_t m = 0; m < Mb[k]; m++) {
          int64_t const nbm = nb * MMb + m;
          int32_t const mbk = k * MMb + m;
          auto const& tm    = mat_quads[mbk];
          Real vh0nbm       = tm.b * du + tm.bd * vh1nb[m] - _2 * tm.bFh * gh1[nbm];
          gh1[nbm] += (vh0nbm + vh1nb[m]) / _2;
          vh1[nbm] = vh0nbm;
        }

        u0b[nb] = u0bint;
      });

      // Write back lossy boundary state
      boundaryEndEvent = queue.parallel_for<CopyFromBoundary<Real>>(sycl::range<1>(Nbl), [=](sycl::id<1> id) {
        auto nb          = id[0];
        u0[bnl_ixyz[nb]] = u0b[nb];
      });
    }

    if (Nr != 0) {
      // Read output
      queue.parallel_for<ReadOutput<Real>>(sycl::range<1>(Nr), [=](sycl::id<1> id) {
        auto const nr      = id[0];
        auto const ii      = out_ixyz[nr];
        u_out[nr * Nt + n] = u1[ii];
      });
    }

    if (Ns != 0) {
      // Add sources
      queue.parallel_for<AddSources<Real>>(sycl::range<1>(Ns), [=](sycl::id<1> id) {
        auto const ns = id[0];
        auto const ii = in_ixyz[ns];
        u0[ii] += in_sigs[ns * Nt + n];
      });
    }

    queue.wait_and_throw();

    std::swap(u0, u1);

    auto* const previous = u2b;
    u2b                  = u1b;
    u1b                  = u0b;
    u0b                  = previous;

    auto const now = getTime();

    auto const elapsed       = now - start;
    auto const elapsedSample = now - sampleStart;

    auto const elapsedAirSample = elapsedTime(airStartEvent, airEndEvent);
    elapsedAir += elapsedAirSample;

    auto const elapsedBoundarySample
        = Nb != 0 ? elapsedTime(boundaryStartEvent, boundaryEndEvent) : std::chrono::nanoseconds{0};
    elapsedBoundary += elapsedBoundarySample;

    print(
        ProgressReport{
            .n                     = n,
            .Nt                    = Nt,
            .Npts                  = Npts,
            .Nb                    = Nb,
            .elapsed               = elapsed,
            .elapsedSample         = elapsedSample,
            .elapsedAir            = elapsedAir,
            .elapsedSampleAir      = elapsedAirSample,
            .elapsedBoundary       = elapsedBoundary,
            .elapsedSampleBoundary = elapsedBoundarySample,
            .numWorkers            = 1,
        }
    );
  }

  if (outputCount != 0) {
    if constexpr (std::same_as<Real, double>) {
      queue.copy(u_out, sim.u_out.get(), outputCount).wait_and_throw();
    } else {
      hostOutput = std::make_unique_for_overwrite<Real[]>(outputCount);
      queue.copy(u_out, hostOutput.get(), outputCount).wait_and_throw();
      std::copy_n(hostOutput.get(), outputCount, sim.u_out.get());
    }
  }
}

} // namespace

auto EngineSYCL3D::operator()(Simulation3D const& sim) const -> void {
  switch (sim.precision) {
    case Precision::Float: run<float>(sim); return;
    case Precision::Double: run<double>(sim); return;
    default: raisef<std::invalid_argument>("invalid precision {}", static_cast<int>(sim.precision));
  }
}

} // namespace pffdtd
