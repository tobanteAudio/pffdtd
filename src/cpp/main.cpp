// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2024 Tobias Hienzsch

#include "pffdtd/backend_availability.hpp"
#include "pffdtd/engine_cpu_2d.hpp"
#include "pffdtd/engine_cpu_3d.hpp"
#include "pffdtd/hdf.hpp"
#include "pffdtd/log.hpp"
#include "pffdtd/precision.hpp"
#include "pffdtd/print.hpp"
#include "pffdtd/simulation_2d.hpp"
#include "pffdtd/simulation_3d.hpp"
#include "pffdtd/time.hpp"

#if defined(PFFDTD_HAS_CUDA)
  #include "pffdtd/engine_cuda_3d.hpp"
#endif

#if defined(PFFDTD_HAS_METAL)
  #include "pffdtd/engine_metal_2d.hpp"
  #include "pffdtd/engine_metal_3d.hpp"
#endif

#if defined(PFFDTD_HAS_SYCL)
  #include "pffdtd/engine_sycl_2d.hpp"
  #include "pffdtd/engine_sycl_3d.hpp"
#endif

#include <CLI/CLI.hpp>

#include <cstdlib>
#include <filesystem>
#include <string>

namespace {

[[nodiscard]] auto precisionOptions() {
  using pffdtd::Precision;
  return std::map<std::string, Precision>{
      {"32",  Precision::Float},
      {"64", Precision::Double},
  };
}

[[nodiscard]] auto toString(pffdtd::Precision precision) -> std::string {
  for (auto const& p : precisionOptions()) {
    if (p.second == precision) {
      return p.first;
    }
  }
  return "";
}

[[nodiscard]] auto getEngines2D() {
  using namespace pffdtd;
  using Callback = std::function<stdex::mdarray<double, stdex::dextents<size_t, 2>>(Simulation2D const&, Precision)>;
  auto engines   = std::map<std::string, Callback>{};
  engines["cpu"] = EngineCPU2D{};
#if defined(PFFDTD_HAS_METAL)
  engines["metal"] = EngineMETAL2D{};
#endif
#if defined(PFFDTD_HAS_SYCL)
  engines["sycl"] = EngineSYCL2D{};
#endif
  return engines;
}

[[nodiscard]] auto getEngines3D() {
  using namespace pffdtd;
  auto engines   = std::map<std::string, std::function<void(Simulation3D const&)>>{};
  engines["cpu"] = EngineCPU3D{};
#if defined(PFFDTD_HAS_CUDA)
  engines["cuda"] = EngineCUDA3D{};
#endif
#if defined(PFFDTD_HAS_METAL)
  engines["metal"] = EngineMETAL3D{};
#endif
#if defined(PFFDTD_HAS_SYCL)
  engines["sycl"] = EngineSYCL3D{};
#endif
  return engines;
}

[[nodiscard]] auto toLower(std::string str) -> std::string {
  std::ranges::transform(str, str.begin(), [](auto ch) { return static_cast<char>(std::tolower(ch)); });
  return str;
}

[[nodiscard]] auto toUpper(std::string str) -> std::string {
  std::ranges::transform(str, str.begin(), [](auto ch) { return static_cast<char>(std::toupper(ch)); });
  return str;
}

struct Arguments {
  struct Sim2D {
    std::string simDir;
    std::string engine{"cpu"};
    std::string out{"out.h5"};
    pffdtd::Precision precision{pffdtd::Precision::Double};
  };

  struct Sim3D {
    std::string simDir;
    std::string engine{"cpu"};
    pffdtd::Precision precision{pffdtd::Precision::Double};
  };

  struct Check {
    std::string engine;
    pffdtd::Precision precision{pffdtd::Precision::Double};
  };

  Sim2D sim2d;
  Sim3D sim3d;
  Check check;
};

auto run2D(Arguments::Sim2D const& args) {
  using namespace pffdtd;
  Log::info("Running: {} on {} with precision {}", args.simDir, toUpper(args.engine), toString(args.precision));
  auto const engines = getEngines2D();
  auto const& engine = engines.at(args.engine);

  auto const start  = pffdtd::getTime();
  auto const simDir = std::filesystem::path{args.simDir};
  auto const sim    = pffdtd::loadSimulation2D(simDir);
  auto const out    = engine(sim, args.precision);

  auto const results = pffdtd::HDF5Writer{simDir / args.out};
  results.write("out", out);

  auto const stop = pffdtd::getTime();
  auto const sec  = pffdtd::Seconds(stop - start);
  Log::info("Simulation time: {} s", sec.count());
}

auto run3D(Arguments::Sim3D const& args) {
  using namespace pffdtd;
  Log::info("Running: {} on {} with precision {}", args.simDir, toUpper(args.engine), toString(args.precision));

  auto const engines = getEngines3D();
  auto const& engine = engines.at(args.engine);

  auto const simDir = std::filesystem::path{args.simDir};
  auto const start  = getTime();

  auto sim = loadSimulation3D(simDir, args.precision);
  scaleInput(sim);
  engine(sim);
  rescaleOutput(sim);
  writeOutputs(sim, simDir);
  printLastSample(sim);

  auto const stop = getTime();
  auto const sec  = Seconds(stop - start);
  Log::info("Simulation time: {} s", sec.count());
}

} // namespace

auto main(int argc, char* const* argv) -> int {
  auto app  = CLI::App{"pffdtd-engine"};
  auto args = Arguments{};

  auto* sim2d = app.add_subcommand("sim2d", "Run 2D simulation");
  sim2d->add_option("-s,--sim_dir", args.sim2d.simDir)->required()->check(CLI::ExistingDirectory);
  sim2d->add_option("-e,--engine", args.sim2d.engine)->transform(toLower);
  sim2d->add_option("-o,--out", args.sim2d.out);
  sim2d->add_option("-p,--precision", args.sim2d.precision)
      ->required()
      ->transform(CLI::CheckedTransformer(precisionOptions(), CLI::ignore_case));

  auto* sim3d = app.add_subcommand("sim3d", "Run 3D simulation");
  sim3d->add_option("-s,--sim_dir", args.sim3d.simDir)->required()->check(CLI::ExistingDirectory);
  sim3d->add_option("-e,--engine", args.sim3d.engine)->required()->transform(toLower);
  sim3d->add_option("-p,--precision", args.sim3d.precision)
      ->required()
      ->transform(CLI::CheckedTransformer(precisionOptions(), CLI::ignore_case));

  using namespace pffdtd;
  auto const backendChecks = std::map<std::string, bool (*)(Precision)>{
      {  "cpu",   cpuAvailable},
      { "cuda",  cudaAvailable},
      {"metal", metalAvailable},
      { "sycl",  syclAvailable},
  };
  auto* check = app.add_subcommand("check", "Check runtime availability of an engine and precision");
  check->excludes(sim2d)->excludes(sim3d);
  check->add_option("-e,--engine", args.check.engine)
      ->required()
      ->transform(toLower)
      ->check(CLI::IsMember(backendChecks));
  check->add_option("-p,--precision", args.check.precision)
      ->required()
      ->transform(CLI::CheckedTransformer(precisionOptions(), CLI::ignore_case));

  CLI11_PARSE(app, argc, argv);

  if (*check) {
    auto const available = backendChecks.at(args.check.engine)(args.check.precision);
    stdex::println("{}", available ? "available" : "unavailable");
    return available ? EXIT_SUCCESS : EXIT_FAILURE;
  }

  if (*sim2d) {
    run2D(args.sim2d);
  }

  if (*sim3d) {
    run3D(args.sim3d);
  }

  return EXIT_SUCCESS;
}
