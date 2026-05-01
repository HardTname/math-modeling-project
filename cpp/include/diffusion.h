#pragma once

#include "native_arrays.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace campus {

struct SimulationAggregate {
  std::vector<double> mean_reached_by_hour;
  std::vector<double> mean_unique_sharers_by_hour;
  std::vector<double> mean_share_events_by_hour;
  std::vector<double> mean_exposure_events_by_hour;
  std::vector<int> final_reached_counts;
  std::vector<int> final_unique_sharer_counts;
  std::vector<int> final_share_event_counts;
  std::vector<int> final_exposure_event_counts;
  double mean_final_reached = 0.0;
};

SimulationAggregate run_monte_carlo(const int* indptr,
                                    std::size_t indptr_size,
                                    const int* indices,
                                    std::size_t indices_size,
                                    const double* participation,
                                    std::size_t participation_size,
                                    const double* interaction,
                                    std::size_t interaction_size,
                                    const int* active_slot,
                                    std::size_t active_slot_size,
                                    const int* seed_users,
                                    std::size_t seed_user_count,
                                    const double* push_times,
                                    std::size_t push_times_size,
                                    const int* push_users,
                                    std::size_t push_users_size,
                                    double horizon_hours,
                                    int iterations,
                                    std::uint64_t seed,
                                    int start_clock_hour);

pybind11::dict simulate_diffusion_cpp(IntArray indptr,
                                      IntArray indices,
                                      DoubleArray participation,
                                      DoubleArray interaction,
                                      IntArray active_slot,
                                      IntArray seed_users,
                                      DoubleArray push_times,
                                      IntArray push_users,
                                      double horizon_hours,
                                      int iterations,
                                      std::uint64_t seed,
                                      int start_clock_hour);

}  // namespace campus
