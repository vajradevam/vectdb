#pragma once

#include "vectdb/vector_database.hpp"

#include <cstddef>
#include <vector>

namespace vectdb {

float similarity_score(Metric metric, const std::vector<float>& a, const std::vector<float>& b);
float distance_for_ordering(Metric metric, const std::vector<float>& a, const std::vector<float>& b);
void normalize_if_needed(Metric metric, std::vector<float>& vector);
void validate_dimension(std::size_t expected, const std::vector<float>& vector);

}  // namespace vectdb

