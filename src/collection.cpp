#include "vectdb/vector_database.hpp"

#include "distance.hpp"
#include "index_factory.hpp"
#include "persistence.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>

namespace vectdb {

Collection::Collection(CollectionConfig config) : config_(std::move(config)), index_(make_index(config_)) {
    if (config_.name.empty()) {
        throw std::invalid_argument("collection name must not be empty");
    }
    if (config_.dimension == 0) {
        throw std::invalid_argument("collection dimension must be greater than zero");
    }
    if (config_.hnsw_ef_construction == 0 || config_.hnsw_ef_search == 0) {
        throw std::invalid_argument("hnsw ef values must be greater than zero");
    }
}

Collection::Collection(Collection&& other) noexcept {
    std::unique_lock lock(other.mutex_);
    config_ = std::move(other.config_);
    index_ = std::move(other.index_);
    documents_ = std::move(other.documents_);
    alive_ = std::move(other.alive_);
    id_to_internal_ = std::move(other.id_to_internal_);
    next_internal_id_ = other.next_internal_id_;
}

Collection& Collection::operator=(Collection&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    std::unique_lock lock_this(mutex_, std::defer_lock);
    std::unique_lock lock_other(other.mutex_, std::defer_lock);
    std::lock(lock_this, lock_other);
    config_ = std::move(other.config_);
    index_ = std::move(other.index_);
    documents_ = std::move(other.documents_);
    alive_ = std::move(other.alive_);
    id_to_internal_ = std::move(other.id_to_internal_);
    next_internal_id_ = other.next_internal_id_;
    return *this;
}

const CollectionConfig& Collection::config() const {
    return config_;
}

CollectionStats Collection::stats() const {
    std::shared_lock lock(mutex_);
    CollectionStats stats;
    stats.name = config_.name;
    stats.dimension = config_.dimension;
    stats.index_kind = config_.index_kind;
    stats.size = 0;
    for (bool alive : alive_) {
        if (alive) {
            ++stats.size;
        }
    }
    return stats;
}

void Collection::upsert(const Document& document) {
    upsert_batch({document});
}

void Collection::upsert_batch(const std::vector<Document>& documents) {
    std::unique_lock lock(mutex_);
    std::vector<Document> normalized_documents;
    normalized_documents.reserve(documents.size());
    for (const auto& document : documents) {
        validate_document(document);
        normalized_documents.push_back(document);
        normalize_if_needed(config_.metric, normalized_documents.back().vector);
    }

    bool requires_rebuild = false;
    for (Document& document : normalized_documents) {
        auto found = id_to_internal_.find(document.id);
        if (found != id_to_internal_.end()) {
            const std::uint32_t internal_id = found->second;
            documents_.at(internal_id) = std::move(document);
            alive_.at(internal_id) = true;
            requires_rebuild = true;
            continue;
        }

        const std::uint32_t internal_id = allocate_internal_id_unlocked();
        id_to_internal_[document.id] = internal_id;
        documents_[internal_id] = std::move(document);
        alive_[internal_id] = true;
        index_->add(internal_id, documents_[internal_id].vector);
    }

    if (requires_rebuild) {
        rebuild_index_unlocked();
    }
}

bool Collection::erase(const std::string& id) {
    std::unique_lock lock(mutex_);
    const auto found = id_to_internal_.find(id);
    if (found == id_to_internal_.end()) {
        return false;
    }
    alive_.at(found->second) = false;
    id_to_internal_.erase(found);
    rebuild_index_unlocked();
    return true;
}

std::optional<Document> Collection::get(const std::string& id) const {
    std::shared_lock lock(mutex_);
    const auto found = id_to_internal_.find(id);
    if (found == id_to_internal_.end() || !alive_.at(found->second)) {
        return std::nullopt;
    }
    return documents_.at(found->second);
}

std::vector<SearchResult> Collection::search(const SearchQuery& query) const {
    validate_query(query);
    std::vector<float> normalized_query = query.vector;
    normalize_if_needed(config_.metric, normalized_query);

    std::shared_lock lock(mutex_);
    if (!query.filter.empty()) {
        std::vector<std::pair<std::uint32_t, float>> scored;
        for (std::uint32_t id = 0; id < documents_.size(); ++id) {
            if (alive_.at(id) && matches_filter_unlocked(id, query.filter)) {
                scored.emplace_back(id, similarity_score(config_.metric, normalized_query, documents_.at(id).vector));
            }
        }
        const auto limit = std::min(query.k, scored.size());
        std::partial_sort(
            scored.begin(),
            scored.begin() + static_cast<std::ptrdiff_t>(limit),
            scored.end(),
            [](const auto& left, const auto& right) { return left.second > right.second; });

        std::vector<SearchResult> results;
        results.reserve(limit);
        for (std::size_t i = 0; i < limit; ++i) {
            const auto& document = documents_.at(scored[i].first);
            results.push_back({document.id, scored[i].second, document.metadata, document.text});
        }
        return results;
    }

    const std::size_t ef = query.ef_search.value_or(config_.hnsw_ef_search);
    auto candidates = index_->search(normalized_query, query.k, ef);

    std::vector<SearchResult> results;
    results.reserve(std::min(query.k, candidates.size()));
    for (const auto& candidate : candidates) {
        if (candidate.first >= alive_.size() || !alive_.at(candidate.first)) {
            continue;
        }
        const auto& document = documents_.at(candidate.first);
        results.push_back({document.id, candidate.second, document.metadata, document.text});
        if (results.size() == query.k) {
            break;
        }
    }
    return results;
}

void Collection::save(const std::string& path) const {
    Persistence::save_collection(*this, path);
}

Collection Collection::load(const std::string& path) {
    return Persistence::load_collection(path);
}

void Collection::validate_document(const Document& document) const {
    if (document.id.empty()) {
        throw std::invalid_argument("document id must not be empty");
    }
    validate_dimension(config_.dimension, document.vector);
}

void Collection::validate_query(const SearchQuery& query) const {
    if (query.k == 0) {
        throw std::invalid_argument("search k must be greater than zero");
    }
    validate_dimension(config_.dimension, query.vector);
}

void Collection::rebuild_index_unlocked() {
    std::vector<std::pair<std::uint32_t, std::vector<float>>> vectors;
    for (std::uint32_t id = 0; id < documents_.size(); ++id) {
        if (alive_.at(id)) {
            vectors.emplace_back(id, documents_.at(id).vector);
        }
    }
    index_->rebuild(vectors);
}

std::uint32_t Collection::allocate_internal_id_unlocked() {
    const std::uint32_t id = next_internal_id_++;
    if (documents_.size() <= id) {
        documents_.resize(static_cast<std::size_t>(id) + 1);
        alive_.resize(static_cast<std::size_t>(id) + 1, false);
    }
    return id;
}

bool Collection::matches_filter_unlocked(std::uint32_t internal_id, const Metadata& filter) const {
    const auto& metadata = documents_.at(internal_id).metadata;
    for (const auto& item : filter) {
        const auto found = metadata.find(item.first);
        if (found == metadata.end() || found->second != item.second) {
            return false;
        }
    }
    return true;
}

}  // namespace vectdb
