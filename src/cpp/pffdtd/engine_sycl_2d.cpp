// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2024 Tobias Hienzsch

#include "engine_sycl_2d.hpp"

#include "pffdtd/exception.hpp"
#include "pffdtd/log.hpp"
#include "pffdtd/print.hpp"
#include "pffdtd/progress.hpp"
#include "pffdtd/sycl.hpp"
#include "pffdtd/time.hpp"
#include "pffdtd/utility.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace pffdtd {

namespace {

template<typename Real>
struct AirUpdate;
template<typename Real>
struct BoundaryRigid;
template<typename Real>
struct BoundaryLoss;
template<typename Real>
struct CopyInput;
template<typename Real>
struct CopyOutput;

[[nodiscard]] constexpr auto to_ixy(auto x, auto y, auto /*Nx*/, auto Ny) { return x * Ny + y; }

template<typename Real>
auto scaleInput(std::vector<double> const& buf) {
  if (buf.empty()) {
    return std::pair{std::vector<double>{}, 1.0};
  }

  static constexpr auto min_exp = static_cast<double>(std::numeric_limits<Real>::min_exponent);
  static constexpr auto max_exp = static_cast<double>(std::numeric_limits<Real>::max_exponent);
  Log::info("min_exp = {}, min_exp = {}", min_exp, max_exp);

  auto const aexp  = 0.5;
  auto const pow2  = static_cast<int>(std::round(aexp * max_exp + (1 - aexp) * min_exp));
  auto const norm1 = static_cast<double>(ipow(2, pow2));

  auto const max_in    = *std::ranges::max_element(buf, [](auto l, auto r) { return std::fabs(l) < std::fabs(r); });
  auto const inv_infac = norm1 / max_in;
  auto const infac     = 1.0 / inv_infac;

  Log::info(
      "max_in = {:.16e}, pow2 = {}, norm1 = {:.16e}, inv_infac = {:.16e}, infac = {:.16e}\n",
      max_in,
      pow2,
      norm1,
      inv_infac,
      infac
  );

  auto buf_out = buf;
  std::ranges::transform(buf_out, buf_out.begin(), [=](auto v) { return v * inv_infac; });
  return std::pair{buf_out, infac};
}

template<typename Real>
auto run(Simulation2D const& sim) {
  summary(sim);

  auto const Nx          = sim.Nx;
  auto const Ny          = sim.Ny;
  auto const Npts        = Nx * Ny;
  auto const Nb          = sim.adj_bn.size();
  auto const Nt          = sim.Nt;
  auto const Ns          = sim.in_ixy.size();
  auto const Nr          = sim.out_ixy.size();
  auto const l2          = static_cast<Real>(sim.l2);
  auto const loss_factor = static_cast<Real>(sim.loss_factor);

  // USM pointers do not establish dependencies between kernels.
  auto queue = sycl::queue{
      sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
  };
  auto device = queue.get_device();
  summary(device);

  auto const [in_sigs_scaled, infac] = scaleInput<Real>(sim.in_sigs);

  auto const outputCount = Nr * static_cast<size_t>(Nt);
  // The host destination must outlive the queue drain in SyclDeviceMemory.
  std::unique_ptr<Real[]> hostOutput;
  auto memory = SyclDeviceMemory{queue};

  auto* u0        = memory.allocateZeroed<Real>(Npts);
  auto* u1        = memory.allocateZeroed<Real>(Npts);
  auto* u2        = memory.allocateZeroed<Real>(Npts);
  auto* const out = memory.allocate<Real>(outputCount);

  auto const* in_mask = memory.upload(sim.in_mask);
  auto const* bn_ixy  = memory.upload(sim.bn_ixy);
  auto const* adj_bn  = memory.upload(sim.adj_bn);
  auto const* in_sigs = memory.upload(in_sigs_scaled);
  auto const* in_ixy  = memory.upload(sim.in_ixy);
  auto const* out_ixy = memory.upload(sim.out_ixy);

  queue.wait_and_throw();

  auto elapsedAir      = std::chrono::nanoseconds{0};
  auto elapsedBoundary = std::chrono::nanoseconds{0};
  auto const start     = getTime();

  for (int64_t n{0}; n < Nt; ++n) {
    auto const sampleStart = getTime();

    auto const airEvent = queue.parallel_for<AirUpdate<Real>>(sycl::range<2>(Nx - 2, Ny - 2), [=](sycl::id<2> id) {
      auto const x   = static_cast<int64_t>(id[0] + 1);
      auto const y   = static_cast<int64_t>(id[1] + 1);
      auto const idx = to_ixy(x, y, 0, Ny);

      if (in_mask[idx] == 0) {
        return;
      }

      auto const left      = u1[idx - 1];
      auto const right     = u1[idx + 1];
      auto const bottom    = u1[idx - Ny];
      auto const top       = u1[idx + Ny];
      auto const last      = u2[idx];
      auto const current   = u1[idx];
      auto const neighbors = left + right + bottom + top;

      u0[idx] = (Real(2) - Real(4) * l2) * current + l2 * neighbors - last;
    });

    sycl::event boundaryStartEvent;
    sycl::event boundaryEndEvent;
    if (Nb != 0) {
      boundaryStartEvent = queue.parallel_for<BoundaryRigid<Real>>(sycl::range<1>(Nb), [=](sycl::id<1> id) {
        auto const ib = bn_ixy[id[0]];
        auto const K  = static_cast<Real>(adj_bn[id[0]]);

        auto const last1 = u1[ib];
        auto const last2 = u2[ib];

        auto const left      = u1[ib - 1];
        auto const right     = u1[ib + 1];
        auto const bottom    = u1[ib - Ny];
        auto const top       = u1[ib + Ny];
        auto const neighbors = left + right + top + bottom;

        u0[ib] = (Real(2) - l2 * K) * last1 + l2 * neighbors - last2;
      });

      boundaryEndEvent = queue.parallel_for<BoundaryLoss<Real>>(sycl::range<1>(Nb), [=](sycl::id<1> id) {
        auto const ib      = bn_ixy[id[0]];
        auto const K       = adj_bn[id[0]];
        auto const current = u0[ib];
        auto const prev    = u2[ib];
        auto const K4      = static_cast<Real>(4 - K);

        u0[ib] = (current + loss_factor * K4 * prev) / (Real(1) + loss_factor * K4);
      });
    }

    if (Ns != 0) {
      queue.parallel_for<CopyInput<Real>>(sycl::range<1>(Ns), [=](sycl::id<1> id) {
        auto src_ixy = to_ixy(id[0], n, Ns, Nt);
        u0[in_ixy[id[0]]] += static_cast<Real>(in_sigs[src_ixy]);
      });
    }

    if (Nr != 0) {
      queue.parallel_for<CopyOutput<Real>>(sycl::range<1>(Nr), [=](sycl::id<1> id) {
        auto const r    = id[0];
        out[r * Nt + n] = u0[out_ixy[r]];
      });
    }

    queue.wait_and_throw();

    auto* const previous = u2;
    u2                   = u1;
    u1                   = u0;
    u0                   = previous;

    auto const now = getTime();

    auto const elapsed       = now - start;
    auto const elapsedSample = now - sampleStart;

    auto const elapsedAirSample = elapsedTime(airEvent);
    elapsedAir += elapsedAirSample;

    auto const elapsedBoundarySample
        = Nb != 0 ? elapsedTime(boundaryStartEvent, boundaryEndEvent) : std::chrono::nanoseconds{0};
    elapsedBoundary += elapsedBoundarySample;

    print(
        ProgressReport{
            .n                     = n,
            .Nt                    = Nt,
            .Npts                  = Npts,
            .Nb                    = static_cast<int64_t>(Nb),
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

  auto outputs = stdex::mdarray<double, stdex::dextents<size_t, 2>>(Nr, Nt);
  if (outputCount != 0) {
    hostOutput = std::make_unique_for_overwrite<Real[]>(outputCount);
    queue.copy(out, hostOutput.get(), outputCount).wait_and_throw();
    for (auto ir{0UL}; ir < Nr; ++ir) {
      for (auto it{0UL}; std::cmp_less(it, Nt); ++it) {
        outputs(ir, it) = static_cast<double>(hostOutput[ir * Nt + it]) * infac;
      }
    }
  }

  stdex::println("");

  return outputs;
}

} // namespace

auto EngineSYCL2D::operator()(Simulation2D const& sim, Precision precision) const
    -> stdex::mdarray<double, stdex::dextents<size_t, 2>> {
  switch (precision) {
    case Precision::Float: return run<float>(sim);
    case Precision::Double: return run<double>(sim);
    default: raisef<std::invalid_argument>("invalid precision {}", static_cast<int>(precision));
  }
}
} // namespace pffdtd
