#pragma once

#include <cstddef>
#include <cmath>

namespace campus {

struct CsrGraph {
  const int* indptr = nullptr;
  const int* indices = nullptr;
  std::size_t indptr_size = 0;
  std::size_t indices_size = 0;
  int n = 0;

  CsrGraph(const int* indptr_in,
           std::size_t indptr_size_in,
           const int* indices_in,
           std::size_t indices_size_in)
      : indptr(indptr_in),
        indices(indices_in),
        indptr_size(indptr_size_in),
        indices_size(indices_size_in),
        n(indptr_size_in > 0 ? static_cast<int>(indptr_size_in) - 1 : 0) {}
};

inline double share_probability(double participation, double interaction, double delta_t) {
  const double z = -3.5 + 3.0 * participation / 10.0 + 2.0 * interaction / 25.0 - 0.08 * delta_t;
  return 1.0 / (1.0 + std::exp(-z));
}

inline double next_seen_time(double current_time, int slot_hour, int start_clock_hour) {
  if (slot_hour == 0) {
    return current_time;
  }
  const double absolute = static_cast<double>(start_clock_hour) + current_time;
  double day = std::floor(absolute / 24.0);
  double candidate = day * 24.0 + static_cast<double>(slot_hour);
  if (candidate < absolute - 1e-9) {
    candidate += 24.0;
  }
  return candidate - static_cast<double>(start_clock_hour);
}

}  // namespace campus
