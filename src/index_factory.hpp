#pragma once

#include "vectdb/vector_database.hpp"

#include <memory>

namespace vectdb {

std::unique_ptr<VectorIndex> make_index(const CollectionConfig& config);
std::unique_ptr<VectorIndex> make_hnsw_index(const CollectionConfig& config);

}  // namespace vectdb
