#pragma once

#include "vectdb/vector_database.hpp"

#include <string>

namespace vectdb {

class Persistence {
public:
    static void save_collection(const Collection& collection, const std::string& path);
    static Collection load_collection(const std::string& path);
};

}  // namespace vectdb

