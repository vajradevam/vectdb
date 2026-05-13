#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace vectdb {

using Metadata = std::unordered_map<std::string, std::string>;

enum class Metric {
    Cosine,
    L2,
    InnerProduct,
};

enum class IndexKind {
    Flat,
    Hnsw,
};

struct CollectionConfig {
    std::string name;
    std::size_t dimension = 0;
    Metric metric = Metric::Cosine;
    IndexKind index_kind = IndexKind::Hnsw;
    std::size_t hnsw_m = 16;
    std::size_t hnsw_ef_construction = 128;
    std::size_t hnsw_ef_search = 64;
};

struct Document {
    std::string id;
    std::vector<float> vector;
    Metadata metadata;
    std::string text;
};

struct SearchQuery {
    std::vector<float> vector;
    std::size_t k = 10;
    Metadata filter;
    std::optional<std::size_t> ef_search;
};

struct SearchResult {
    std::string id;
    float score = 0.0F;
    Metadata metadata;
    std::string text;
};

struct CollectionStats {
    std::string name;
    std::size_t dimension = 0;
    std::size_t size = 0;
    IndexKind index_kind = IndexKind::Flat;
};

class VectorIndex {
public:
    virtual ~VectorIndex() = default;
    virtual void add(std::uint32_t internal_id, const std::vector<float>& vector) = 0;
    virtual void rebuild(const std::vector<std::pair<std::uint32_t, std::vector<float>>>& vectors) = 0;
    virtual std::vector<std::pair<std::uint32_t, float>> search(
        const std::vector<float>& query,
        std::size_t k,
        std::size_t ef_search) const = 0;
};

class Collection {
public:
    explicit Collection(CollectionConfig config);
    Collection(Collection&& other) noexcept;
    Collection& operator=(Collection&& other) noexcept;
    Collection(const Collection&) = delete;
    Collection& operator=(const Collection&) = delete;

    const CollectionConfig& config() const;
    CollectionStats stats() const;

    void upsert(const Document& document);
    void upsert_batch(const std::vector<Document>& documents);
    bool erase(const std::string& id);
    std::optional<Document> get(const std::string& id) const;
    std::vector<SearchResult> search(const SearchQuery& query) const;

    void save(const std::string& path) const;
    static Collection load(const std::string& path);

private:
    friend class Persistence;

    void validate_document(const Document& document) const;
    void validate_query(const SearchQuery& query) const;
    void rebuild_index_unlocked();
    std::uint32_t allocate_internal_id_unlocked();
    bool matches_filter_unlocked(std::uint32_t internal_id, const Metadata& filter) const;

    CollectionConfig config_;
    std::unique_ptr<VectorIndex> index_;
    std::vector<Document> documents_;
    std::vector<bool> alive_;
    std::unordered_map<std::string, std::uint32_t> id_to_internal_;
    std::uint32_t next_internal_id_ = 0;
    mutable std::shared_mutex mutex_;
};

class VectorDatabase {
public:
    Collection& create_collection(CollectionConfig config);
    bool drop_collection(const std::string& name);
    bool has_collection(const std::string& name) const;
    Collection& collection(const std::string& name);
    const Collection& collection(const std::string& name) const;
    std::vector<std::string> list_collections() const;

    void save(const std::string& directory) const;
    void load(const std::string& directory);

private:
    std::unordered_map<std::string, std::unique_ptr<Collection>> collections_;
    mutable std::shared_mutex mutex_;
};

std::string to_string(Metric metric);
std::string to_string(IndexKind kind);
Metric metric_from_string(const std::string& value);
IndexKind index_kind_from_string(const std::string& value);

}  // namespace vectdb
