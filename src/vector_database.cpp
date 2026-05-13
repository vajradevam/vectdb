#include "vectdb/vector_database.hpp"

#include <algorithm>
#include <filesystem>
#include <mutex>
#include <stdexcept>

namespace vectdb {

Collection& VectorDatabase::create_collection(CollectionConfig config) {
    std::unique_lock lock(mutex_);
    if (config.name.empty()) {
        throw std::invalid_argument("collection name must not be empty");
    }
    if (collections_.find(config.name) != collections_.end()) {
        throw std::invalid_argument("collection already exists: " + config.name);
    }
    auto collection = std::make_unique<Collection>(std::move(config));
    auto& ref = *collection;
    collections_[collection->config().name] = std::move(collection);
    return ref;
}

bool VectorDatabase::drop_collection(const std::string& name) {
    std::unique_lock lock(mutex_);
    return collections_.erase(name) > 0;
}

bool VectorDatabase::has_collection(const std::string& name) const {
    std::shared_lock lock(mutex_);
    return collections_.find(name) != collections_.end();
}

Collection& VectorDatabase::collection(const std::string& name) {
    std::shared_lock lock(mutex_);
    const auto found = collections_.find(name);
    if (found == collections_.end()) {
        throw std::out_of_range("collection not found: " + name);
    }
    return *found->second;
}

const Collection& VectorDatabase::collection(const std::string& name) const {
    std::shared_lock lock(mutex_);
    const auto found = collections_.find(name);
    if (found == collections_.end()) {
        throw std::out_of_range("collection not found: " + name);
    }
    return *found->second;
}

std::vector<std::string> VectorDatabase::list_collections() const {
    std::shared_lock lock(mutex_);
    std::vector<std::string> names;
    names.reserve(collections_.size());
    for (const auto& item : collections_) {
        names.push_back(item.first);
    }
    std::sort(names.begin(), names.end());
    return names;
}

void VectorDatabase::save(const std::string& directory) const {
    std::filesystem::create_directories(directory);
    std::shared_lock lock(mutex_);
    for (const auto& item : collections_) {
        item.second->save((std::filesystem::path(directory) / (item.first + ".vdb")).string());
    }
}

void VectorDatabase::load(const std::string& directory) {
    std::unique_lock lock(mutex_);
    collections_.clear();
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".vdb") {
            continue;
        }
        auto collection = std::make_unique<Collection>(Collection::load(entry.path().string()));
        collections_[collection->config().name] = std::move(collection);
    }
}

}  // namespace vectdb
