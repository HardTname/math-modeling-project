#include "recommend.h"

#include <algorithm>

namespace campus {

std::vector<double> score_candidates(const std::vector<std::vector<double>>& features,
                                     const std::vector<double>& weights) {
  std::vector<double> scores(features.size(), 0.0);

#if defined(CAMPUS_SOCIAL_OPENMP)
#pragma omp parallel for
#endif
  for (int i = 0; i < static_cast<int>(features.size()); ++i) {
    const auto& row = features[static_cast<std::size_t>(i)];
    const std::size_t width = std::min(row.size(), weights.size());
    double score = 0.0;
    for (std::size_t j = 0; j < width; ++j) {
      score += row[j] * weights[j];
    }
    scores[static_cast<std::size_t>(i)] = score;
  }
  return scores;
}

}  // namespace campus
