#pragma once

#include <vector>

namespace campus {

std::vector<double> score_candidates(const std::vector<std::vector<double>>& features,
                                     const std::vector<double>& weights);

}  // namespace campus
