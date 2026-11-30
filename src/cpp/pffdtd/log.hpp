// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2024 Tobias Hienzsch

#pragma once

#include "pffdtd/print.hpp"

namespace pffdtd {

struct Log {
  template<typename... Args>
  static auto info(stdex::format_string<Args...> str, Args&&... args) -> void {
    stdex::println("--SIM-ENGINE: {}", stdex::format(str, std::forward<Args>(args)...));
  }
};

} // namespace pffdtd
