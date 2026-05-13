#include "distance.hpp"
#include "index_factory.hpp"

#include <algorithm>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace vectdb {
namespace {

class FlatIndex final : public VectorIndex {
public:
    explicit FlatIndex(Metric metric) : metric_(metric) {}

    void add(std::uint32_t internal_id, const std::vector<float>& vector) override {
        vectors_[internal_id] = vector;
    }

    void rebuild(const std::vector<std::pair<std::uint32_t, std::vector<float>>>& vectors) override {
        vectors_.clear();
        for (const auto& item : vectors) {
            vectors_[item.first] = item.second;
        }
    }

    std::vector<std::pair<std::uint32_t, float>> search(
        const std::vector<float>& query,
        std::size_t k,
        std::size_t /*ef_search*/) const override {
        std::vector<std::pair<std::uint32_t, float>> scored;
        scored.reserve(vectors_.size());
        for (const auto& item : vectors_) {
            scored.emplace_back(item.first, similarity_score(metric_, query, item.second));
        }
        const auto limit = std::min(k, scored.size());
        std::partial_sort(
            scored.begin(),
            scored.begin() + static_cast<std::ptrdiff_t>(limit),
            scored.end(),
            [](const auto& left, const auto& right) { return left.second > right.second; });
        scored.resize(limit);
        return scored;
    }

private:
    Metric metric_;
    std::unordered_map<std::uint32_t, std::vector<float>> vectors_;
};

}  // namespace

std::unique_ptr<VectorIndex> make_index(const CollectionConfig& config) {
    if (config.index_kind == IndexKind::Flat) {
        return std::make_unique<FlatIndex>(config.metric);
    }
    if (config.index_kind == IndexKind::Hnsw) {
        return make_hnsw_index(config);
    }
    throw std::invalid_argument("unsupported index kind");
}

}  // namespace vectdb

