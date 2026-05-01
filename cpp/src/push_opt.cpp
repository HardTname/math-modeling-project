#include "push_opt.h"

#include "diffusion.h"

#include <algorithm>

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
                                            int start_clock_hour) {
  const int* indptr_data = indptr.data();
  const std::size_t indptr_size = checked_1d_size(indptr, "indptr");
  const int* indices_data = indices.data();
  const std::size_t indices_size = checked_1d_size(indices, "indices");
  const double* participation_data = participation.data();
  const std::size_t participation_size = checked_1d_size(participation, "participation");
  const double* interaction_data = interaction.data();
  const std::size_t interaction_size = checked_1d_size(interaction, "interaction");
  const int* active_slot_data = active_slot.data();
  const std::size_t active_slot_size = checked_1d_size(active_slot, "active_slot");
  const int* seed_users_data = seed_users.data();
  const std::size_t seed_user_count = checked_1d_size(seed_users, "seed_users");
  const double* base_push_times_data = base_push_times.data();
  const std::size_t base_push_times_size = checked_1d_size(base_push_times, "base_push_times");
  const int* base_push_users_data = base_push_users.data();
  const std::size_t base_push_users_size = checked_1d_size(base_push_users, "base_push_users");
  const double* candidate_push_times_data = candidate_push_times.data();
  const std::size_t candidate_push_times_size = checked_1d_size(candidate_push_times, "candidate_push_times");
  const int* candidate_push_users_data = candidate_push_users.data();
  const std::size_t candidate_push_users_size = checked_1d_size(candidate_push_users, "candidate_push_users");

  const std::size_t count = std::min(candidate_push_times_size, candidate_push_users_size);
  std::vector<double> values(count, 0.0);

  pybind11::gil_scoped_release release;
#if defined(CAMPUS_SOCIAL_OPENMP)
#pragma omp parallel for
#endif
  for (int i = 0; i < static_cast<int>(count); ++i) {
    std::vector<double> push_times;
    std::vector<int> push_users;
    push_times.reserve(base_push_times_size + 1);
    push_users.reserve(base_push_users_size + 1);
    if (base_push_times_size > 0) {
      push_times.assign(base_push_times_data, base_push_times_data + base_push_times_size);
    }
    if (base_push_users_size > 0) {
      push_users.assign(base_push_users_data, base_push_users_data + base_push_users_size);
    }
    push_times.push_back(candidate_push_times_data[static_cast<std::size_t>(i)]);
    push_users.push_back(candidate_push_users_data[static_cast<std::size_t>(i)]);
    SimulationAggregate aggregate = run_monte_carlo(indptr_data,
                                                    indptr_size,
                                                    indices_data,
                                                    indices_size,
                                                    participation_data,
                                                    participation_size,
                                                    interaction_data,
                                                    interaction_size,
                                                    active_slot_data,
                                                    active_slot_size,
                                                    seed_users_data,
                                                    seed_user_count,
                                                    push_times.data(),
                                                    push_times.size(),
                                                    push_users.data(),
                                                    push_users.size(),
                                                    horizon_hours,
                                                    iterations,
                                                    seed,
                                                    start_clock_hour);
    values[static_cast<std::size_t>(i)] = aggregate.mean_final_reached;
  }
  return values;
}

}  // namespace campus
