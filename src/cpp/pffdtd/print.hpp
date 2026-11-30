// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 Tobias Hienzsch

#pragma once

#include "pffdtd/format.hpp"

namespace stdex {

using fmt::print;

template<typename... T>
void println(stdex::format_string<T...> fmt, T&&... args) {
  stdex::print(fmt, std::forward<T>(args)...);
  stdex::print("\n");
}

template<typename... T>
void println(std::FILE* f, stdex::format_string<T...> fmt, T&&... args) {
  stdex::print(f, fmt, std::forward<T>(args)...);
  stdex::print(f, "\n");
}

} // namespace stdex
