#include "diffusion.h"

#include "csr_graph.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_set>

namespace py = pybind11;

namespace campus {
namespace {

struct Event {
  double time;
  int order;
  int user;
};

struct EventCompare {
  bool operator()(const Event& a, const Event& b) const {
    if (a.time == b.time) {
      return a.order > b.order;
    }
    return a.time > b.time;
  }
};

struct IterationResult {
  std::vector<double> reached_by_hour;
  std::vector<double> unique_sharers_by_hour;
  std::vector<double> share_events_by_hour;
  std::vector<double> exposure_events_by_hour;
  int final_reached = 0;
  int final_unique_sharers = 0;
  int final_share_events = 0;
  int final_exposure_events = 0;
};

struct ExposureKey {
  int user;
  long long time_bucket;

  bool operator==(const ExposureKey& other) const {
    return user == other.user && time_bucket == other.time_bucket;
  }
};

struct ExposureKeyHash {
  std::size_t operator()(const ExposureKey& key) const {
    const auto user_hash = std::hash<int>{}(key.user);
    const auto time_hash = std::hash<long long>{}(key.time_bucket);
    return user_hash ^ (time_hash + 0x9e3779b9U + (user_hash << 6U) + (user_hash >> 2U));
  }
};

ExposureKey exposure_key(int user, double time) {
  return ExposureKey{user, static_cast<long long>(std::llround(time * 1000000000.0))};
}

std::vector<double> event_counts_by_hour(std::vector<double> event_times, int hours) {
  std::vector<double> counts(static_cast<std::size_t>(hours), 0.0);
  std::sort(event_times.begin(), event_times.end());
  for (int h = 0; h < hours; ++h) {
    const double cutoff = static_cast<double>(h) + 1e-9;
    counts[static_cast<std::size_t>(h)] =
        static_cast<double>(std::upper_bound(event_times.begin(), event_times.end(), cutoff) - event_times.begin());
  }
  return counts;
}

IterationResult simulate_once(const CsrGraph& graph,
                              const double* participation,
                              const double* interaction,
                              const int* active_slot,
                              const int* seed_users,
                              std::size_t seed_user_count,
                              const double* push_times,
                              std::size_t push_times_size,
                              const int* push_users,
                              std::size_t push_users_size,
                              double horizon_hours,
                              std::uint64_t seed,
                              int start_clock_hour) {
  const int n = graph.n;
  const int hours = static_cast<int>(std::floor(horizon_hours)) + 1;
  std::vector<unsigned char> reached(static_cast<std::size_t>(n), 0);
  std::vector<unsigned char> unique_sharer(static_cast<std::size_t>(n), 0);
  std::vector<double> first_seen(static_cast<std::size_t>(n), std::numeric_limits<double>::infinity());
  std::vector<double> first_share_time(static_cast<std::size_t>(n), std::numeric_limits<double>::infinity());
  std::vector<double> exposure_event_times;
  std::vector<double> share_event_times;
  std::priority_queue<Event, std::vector<Event>, EventCompare> events;
  std::unordered_set<ExposureKey, ExposureKeyHash> queued_exposures;
  std::unordered_set<int> source_users;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  int event_order = 0;

  auto enqueue = [&](double time, int user) {
    if (user >= 0 && user < n && time >= 0.0 && time < horizon_hours) {
      const auto key = exposure_key(user, time);
      if (queued_exposures.find(key) != queued_exposures.end()) {
        return;
      }
      queued_exposures.insert(key);
      events.push(Event{time, event_order++, user});
    }
  };

  auto record_exposure = [&](int user, double time) {
    const std::size_t idx = static_cast<std::size_t>(user);
    exposure_event_times.push_back(time);
    if (!reached[idx]) {
      reached[idx] = 1;
      first_seen[idx] = time;
    } else if (time < first_seen[idx]) {
      first_seen[idx] = time;
    }
  };

  auto spread_from = [&](int user, double time) {
    for (int ptr = graph.indptr[static_cast<std::size_t>(user)];
         ptr < graph.indptr[static_cast<std::size_t>(user + 1)];
         ++ptr) {
      const int neighbor = graph.indices[static_cast<std::size_t>(ptr)];
      const double seen_time = next_seen_time(time, active_slot[static_cast<std::size_t>(neighbor)], start_clock_hour);
      enqueue(seen_time, neighbor);
    }
  };

  auto record_share_event = [&](int user, double time) {
    const std::size_t idx = static_cast<std::size_t>(user);
    share_event_times.push_back(time);
    if (!unique_sharer[idx]) {
      unique_sharer[idx] = 1;
      first_share_time[idx] = time;
    } else if (time < first_share_time[idx]) {
      first_share_time[idx] = time;
    }
    spread_from(user, time);
  };

  for (std::size_t seed_idx = 0; seed_idx < seed_user_count; ++seed_idx) {
    const int user = seed_users[seed_idx];
    if (user >= 0 && user < n) {
      const auto key = exposure_key(user, 0.0);
      if (queued_exposures.find(key) != queued_exposures.end()) {
        continue;
      }
      queued_exposures.insert(key);
      source_users.insert(user);
      record_exposure(user, 0.0);
      spread_from(user, 0.0);
    }
  }

  const std::size_t push_count = std::min(push_times_size, push_users_size);
  for (std::size_t i = 0; i < push_count; ++i) {
    enqueue(push_times[i], push_users[i]);
  }

  while (!events.empty()) {
    Event event = events.top();
    events.pop();
    if (event.time >= horizon_hours || event.user < 0 || event.user >= n) {
      continue;
    }
    record_exposure(event.user, event.time);
    if (source_users.find(event.user) != source_users.end()) {
      continue;
    }
    const std::size_t user_index = static_cast<std::size_t>(event.user);
    const double p = share_probability(participation[user_index], interaction[user_index], event.time);
    if (uniform(rng) < p) {
      record_share_event(event.user, event.time);
    }
  }

  IterationResult result;
  result.reached_by_hour.assign(static_cast<std::size_t>(hours), 0.0);
  result.unique_sharers_by_hour.assign(static_cast<std::size_t>(hours), 0.0);
  for (int user = 0; user < n; ++user) {
    const std::size_t idx = static_cast<std::size_t>(user);
    if (reached[idx]) {
      result.final_reached += 1;
    }
    if (unique_sharer[idx]) {
      result.final_unique_sharers += 1;
    }
    for (int h = 0; h < hours; ++h) {
      if (first_seen[idx] <= static_cast<double>(h) + 1e-9) {
        result.reached_by_hour[static_cast<std::size_t>(h)] += 1.0;
      }
      if (first_share_time[idx] <= static_cast<double>(h) + 1e-9) {
        result.unique_sharers_by_hour[static_cast<std::size_t>(h)] += 1.0;
      }
    }
  }
  result.share_events_by_hour = event_counts_by_hour(share_event_times, hours);
  result.exposure_events_by_hour = event_counts_by_hour(exposure_event_times, hours);
  result.final_share_events = static_cast<int>(share_event_times.size());
  result.final_exposure_events = static_cast<int>(exposure_event_times.size());
  return result;
}

void validate_monte_carlo_inputs(const int* indptr,
                                 std::size_t indptr_size,
                                 const int* indices,
                                 std::size_t indices_size,
                                 const double* participation,
                                 std::size_t participation_size,
                                 const double* interaction,
                                 std::size_t interaction_size,
                                 const int* active_slot,
                                 std::size_t active_slot_size) {
  if (indptr_size == 0) {
    throw std::invalid_argument("indptr must contain at least one value");
  }
  if (indptr == nullptr) {
    throw std::invalid_argument("indptr data pointer is null");
  }
  if (indices_size > 0 && indices == nullptr) {
    throw std::invalid_argument("indices data pointer is null");
  }

  const int node_count = static_cast<int>(indptr_size) - 1;
  if (node_count < 0) {
    throw std::invalid_argument("indptr must describe a non-negative node count");
  }
  if (node_count > 0 && (participation == nullptr || interaction == nullptr || active_slot == nullptr)) {
    throw std::invalid_argument("node feature arrays must not be null for a non-empty graph");
  }
  if (participation_size < static_cast<std::size_t>(node_count) ||
      interaction_size < static_cast<std::size_t>(node_count) ||
      active_slot_size < static_cast<std::size_t>(node_count)) {
    throw std::invalid_argument("node feature arrays must have at least indptr.size() - 1 elements");
  }
  if (indptr[indptr_size - 1] < 0 ||
      static_cast<std::size_t>(indptr[indptr_size - 1]) > indices_size) {
    throw std::invalid_argument("indptr terminal edge count exceeds indices size");
  }
}

}  // namespace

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
                                    int start_clock_hour) {
  validate_monte_carlo_inputs(indptr,
                              indptr_size,
                              indices,
                              indices_size,
                              participation,
                              participation_size,
                              interaction,
                              interaction_size,
                              active_slot,
                              active_slot_size);

  CsrGraph graph(indptr, indptr_size, indices, indices_size);
  const int safe_iterations = std::max(1, iterations);
  const int hours = static_cast<int>(std::floor(horizon_hours)) + 1;
  const std::size_t time_series_size =
      static_cast<std::size_t>(safe_iterations) * static_cast<std::size_t>(hours);
  std::vector<double> reached_by_iteration(time_series_size, 0.0);
  std::vector<double> sharers_by_iteration(time_series_size, 0.0);
  std::vector<double> share_events_by_iteration(time_series_size, 0.0);
  std::vector<double> exposure_events_by_iteration(time_series_size, 0.0);

  SimulationAggregate aggregate;
  aggregate.mean_reached_by_hour.assign(static_cast<std::size_t>(hours), 0.0);
  aggregate.mean_unique_sharers_by_hour.assign(static_cast<std::size_t>(hours), 0.0);
  aggregate.mean_share_events_by_hour.assign(static_cast<std::size_t>(hours), 0.0);
  aggregate.mean_exposure_events_by_hour.assign(static_cast<std::size_t>(hours), 0.0);
  aggregate.final_reached_counts.assign(static_cast<std::size_t>(safe_iterations), 0);
  aggregate.final_unique_sharer_counts.assign(static_cast<std::size_t>(safe_iterations), 0);
  aggregate.final_share_event_counts.assign(static_cast<std::size_t>(safe_iterations), 0);
  aggregate.final_exposure_event_counts.assign(static_cast<std::size_t>(safe_iterations), 0);

#if defined(CAMPUS_SOCIAL_OPENMP)
#pragma omp parallel for
#endif
  for (int i = 0; i < safe_iterations; ++i) {
    IterationResult one = simulate_once(graph,
                                        participation,
                                        interaction,
                                        active_slot,
                                        seed_users,
                                        seed_user_count,
                                        push_times,
                                        push_times_size,
                                        push_users,
                                        push_users_size,
                                        horizon_hours,
                                        seed + static_cast<std::uint64_t>(i) * 7919ULL,
                                        start_clock_hour);
    const std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(hours);
    for (int h = 0; h < hours; ++h) {
      const std::size_t offset = base + static_cast<std::size_t>(h);
      reached_by_iteration[offset] = one.reached_by_hour[static_cast<std::size_t>(h)];
      sharers_by_iteration[offset] = one.unique_sharers_by_hour[static_cast<std::size_t>(h)];
      share_events_by_iteration[offset] = one.share_events_by_hour[static_cast<std::size_t>(h)];
      exposure_events_by_iteration[offset] = one.exposure_events_by_hour[static_cast<std::size_t>(h)];
    }
    aggregate.final_reached_counts[static_cast<std::size_t>(i)] = one.final_reached;
    aggregate.final_unique_sharer_counts[static_cast<std::size_t>(i)] = one.final_unique_sharers;
    aggregate.final_share_event_counts[static_cast<std::size_t>(i)] = one.final_share_events;
    aggregate.final_exposure_event_counts[static_cast<std::size_t>(i)] = one.final_exposure_events;
  }

  for (int i = 0; i < safe_iterations; ++i) {
    const std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(hours);
    for (int h = 0; h < hours; ++h) {
      const std::size_t offset = base + static_cast<std::size_t>(h);
      aggregate.mean_reached_by_hour[static_cast<std::size_t>(h)] += reached_by_iteration[offset];
      aggregate.mean_unique_sharers_by_hour[static_cast<std::size_t>(h)] += sharers_by_iteration[offset];
      aggregate.mean_share_events_by_hour[static_cast<std::size_t>(h)] += share_events_by_iteration[offset];
      aggregate.mean_exposure_events_by_hour[static_cast<std::size_t>(h)] += exposure_events_by_iteration[offset];
    }
  }

  for (int h = 0; h < hours; ++h) {
    aggregate.mean_reached_by_hour[static_cast<std::size_t>(h)] /= static_cast<double>(safe_iterations);
    aggregate.mean_unique_sharers_by_hour[static_cast<std::size_t>(h)] /= static_cast<double>(safe_iterations);
    aggregate.mean_share_events_by_hour[static_cast<std::size_t>(h)] /= static_cast<double>(safe_iterations);
    aggregate.mean_exposure_events_by_hour[static_cast<std::size_t>(h)] /= static_cast<double>(safe_iterations);
  }
  aggregate.mean_final_reached =
      std::accumulate(aggregate.final_reached_counts.begin(), aggregate.final_reached_counts.end(), 0.0) /
      static_cast<double>(safe_iterations);
  return aggregate;
}

py::dict simulate_diffusion_cpp(IntArray indptr,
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
  const double* push_times_data = push_times.data();
  const std::size_t push_times_size = checked_1d_size(push_times, "push_times");
  const int* push_users_data = push_users.data();
  const std::size_t push_users_size = checked_1d_size(push_users, "push_users");

  SimulationAggregate aggregate;
  {
    py::gil_scoped_release release;
    aggregate = run_monte_carlo(indptr_data,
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
                                push_times_data,
                                push_times_size,
                                push_users_data,
                                push_users_size,
                                horizon_hours,
                                iterations,
                                seed,
                                start_clock_hour);
  }
  py::dict out;
  out["mean_reached_by_hour"] = aggregate.mean_reached_by_hour;
  out["mean_unique_sharers_by_hour"] = aggregate.mean_unique_sharers_by_hour;
  out["mean_share_events_by_hour"] = aggregate.mean_share_events_by_hour;
  out["mean_exposure_events_by_hour"] = aggregate.mean_exposure_events_by_hour;
  out["final_reached_counts"] = aggregate.final_reached_counts;
  out["final_unique_sharer_counts"] = aggregate.final_unique_sharer_counts;
  out["final_share_event_counts"] = aggregate.final_share_event_counts;
  out["final_exposure_event_counts"] = aggregate.final_exposure_event_counts;
  out["mean_sharers_by_hour"] = aggregate.mean_unique_sharers_by_hour;
  out["final_sharer_counts"] = aggregate.final_unique_sharer_counts;
  return out;
}

}  // namespace campus
