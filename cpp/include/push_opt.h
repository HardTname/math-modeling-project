#pragma once

#include "native_arrays.h"

#include <cstdint>
#include <vector>

namespace campus {

std::vector<double> evaluate_push_marginals(IntArray indptr,
                                            IntArray indices,
                                            DoubleArray participation,
                                            DoubleArray interaction,
                                            IntArray active_slot,
                                            IntArray seed_users,
                                            DoubleArray base_push_times,
                                            IntArray base_push_users,
                                            DoubleArray candidate_push_times,
                                            IntArray candidate_push_users,
                                            double horizon_hours,
                                            int iterations,
                                            std::uint64_t seed,
                                            int start_clock_hour);

}  // namespace campus
