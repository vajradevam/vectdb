#include "hnsw_index.hpp"

#include "distance.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace vectdb {
namespace {

struct Node {
    std::uint32_t id = 0;
    std::vector<float> vector;
    std::vector<std::vector<std::uint32_t>> neighbors;
};

class HnswIndex final : public VectorIndex {
public:
    explicit HnswIndex(CollectionConfig config)
        : config_(std::move(config)),
          rng_(42),
          level_distribution_(1.0 / std::log(static_cast<double>(std::max<std::size_t>(2, config_.hnsw_m)))) {
        if (config_.hnsw_m == 0) {
            throw std::invalid_argument("hnsw_m must be greater than zero");
        }
    }

    void add(std::uint32_t internal_id, const std::vector<float>& vector) override {
        if (nodes_.find(internal_id) != nodes_.end()) {
            rebuild_with_replacement(internal_id, vector);
            return;
        }

        Node node;
        node.id = internal_id;
        node.vector = vector;
        const std::size_t level = random_level();
        node.neighbors.resize(level + 1);
        nodes_.emplace(internal_id, std::move(node));

        if (!entrypoint_) {
            entrypoint_ = internal_id;
            max_level_ = level;
            return;
        }

        std::uint32_t current = *entrypoint_;
        float current_distance = dist(vector, nodes_.at(current).vector);

        for (std::size_t layer = max_level_ + 1; layer-- > level + 1;) {
            bool changed = true;
            while (changed) {
                changed = false;
                for (std::uint32_t neighbor : neighbors(current, layer)) {
                    const float candidate_distance = dist(vector, nodes_.at(neighbor).vector);
                    if (candidate_distance < current_distance) {
                        current = neighbor;
                        current_distance = candidate_distance;
                        changed = true;
                    }
                }
            }
        }

        const std::size_t top = std::min(level, max_level_);
        for (std::size_t layer = top + 1; layer-- > 0;) {
            auto candidates = search_layer(vector, current, config_.hnsw_ef_construction, layer);
            connect_new_node(internal_id, candidates, layer);
            if (!candidates.empty()) {
                current = candidates.front().first;
            }
        }

        if (level > max_level_) {
            entrypoint_ = internal_id;
            max_level_ = level;
        }
    }

    void rebuild(const std::vector<std::pair<std::uint32_t, std::vector<float>>>& vectors) override {
        nodes_.clear();
        entrypoint_.reset();
        max_level_ = 0;
        rng_.seed(42);
        for (const auto& item : vectors) {
            add(item.first, item.second);
        }
    }

    std::vector<std::pair<std::uint32_t, float>> search(
        const std::vector<float>& query,
        std::size_t k,
        std::size_t ef_search) const override {
        if (!entrypoint_ || k == 0) {
            return {};
        }

        std::uint32_t current = *entrypoint_;
        float current_distance = dist(query, nodes_.at(current).vector);

        for (std::size_t layer = max_level_ + 1; layer-- > 1;) {
            bool changed = true;
            while (changed) {
                changed = false;
                for (std::uint32_t neighbor : neighbors(current, layer - 1)) {
                    const float candidate_distance = dist(query, nodes_.at(neighbor).vector);
                    if (candidate_distance < current_distance) {
                        current = neighbor;
                        current_distance = candidate_distance;
                        changed = true;
                    }
                }
            }
        }

        auto candidates = search_layer(query, current, std::max(ef_search, k), 0);
        std::vector<std::pair<std::uint32_t, float>> results;
        results.reserve(std::min(k, candidates.size()));
        for (const auto& candidate : candidates) {
            results.emplace_back(candidate.first, similarity_score(config_.metric, query, nodes_.at(candidate.first).vector));
            if (results.size() == k) {
                break;
            }
        }
        return results;
    }

private:
    float dist(const std::vector<float>& left, const std::vector<float>& right) const {
        return distance_for_ordering(config_.metric, left, right);
    }

    std::size_t random_level() {
        const double sample = level_distribution_(rng_);
        return static_cast<std::size_t>(sample);
    }

    const std::vector<std::uint32_t>& neighbors(std::uint32_t id, std::size_t layer) const {
        static const std::vector<std::uint32_t> empty;
        const auto found = nodes_.find(id);
        if (found == nodes_.end() || layer >= found->second.neighbors.size()) {
            return empty;
        }
        return found->second.neighbors[layer];
    }

    std::vector<std::pair<std::uint32_t, float>> search_layer(
        const std::vector<float>& query,
        std::uint32_t entry,
        std::size_t ef,
        std::size_t layer) const {
        using Candidate = std::pair<float, std::uint32_t>;
        auto nearest_first = [](const Candidate& left, const Candidate& right) { return left.first > right.first; };
        auto farthest_first = [](const Candidate& left, const Candidate& right) { return left.first < right.first; };

        std::priority_queue<Candidate, std::vector<Candidate>, decltype(nearest_first)> candidates(nearest_first);
        std::priority_queue<Candidate, std::vector<Candidate>, decltype(farthest_first)> best(farthest_first);
        std::unordered_set<std::uint32_t> visited;

        const float entry_distance = dist(query, nodes_.at(entry).vector);
        candidates.emplace(entry_distance, entry);
        best.emplace(entry_distance, entry);
        visited.insert(entry);

        while (!candidates.empty()) {
            const auto current = candidates.top();
            candidates.pop();
            if (!best.empty() && current.first > best.top().first) {
                break;
            }
            for (std::uint32_t neighbor : neighbors(current.second, layer)) {
                if (!visited.insert(neighbor).second) {
                    continue;
                }
                const float candidate_distance = dist(query, nodes_.at(neighbor).vector);
                if (best.size() < ef || candidate_distance < best.top().first) {
                    candidates.emplace(candidate_distance, neighbor);
                    best.emplace(candidate_distance, neighbor);
                    if (best.size() > ef) {
                        best.pop();
                    }
                }
            }
        }

        std::vector<std::pair<std::uint32_t, float>> result;
        while (!best.empty()) {
            result.emplace_back(best.top().second, best.top().first);
            best.pop();
        }
        std::sort(result.begin(), result.end(), [](const auto& left, const auto& right) {
            return left.second < right.second;
        });
        return result;
    }

    void connect_new_node(
        std::uint32_t id,
        const std::vector<std::pair<std::uint32_t, float>>& candidates,
        std::size_t layer) {
        auto& node = nodes_.at(id);
        if (node.neighbors.size() <= layer) {
            node.neighbors.resize(layer + 1);
        }

        const std::size_t m = config_.hnsw_m;
        for (const auto& candidate : candidates) {
            if (candidate.first == id) {
                continue;
            }
            node.neighbors[layer].push_back(candidate.first);
            auto& peer = nodes_.at(candidate.first);
            if (peer.neighbors.size() <= layer) {
                peer.neighbors.resize(layer + 1);
            }
            peer.neighbors[layer].push_back(id);
            prune(peer.neighbors[layer], peer.vector, m);
            if (node.neighbors[layer].size() == m) {
                break;
            }
        }
        prune(node.neighbors[layer], node.vector, m);
    }

    void prune(std::vector<std::uint32_t>& items, const std::vector<float>& origin, std::size_t limit) {
        std::sort(items.begin(), items.end());
        items.erase(std::unique(items.begin(), items.end()), items.end());
        std::sort(items.begin(), items.end(), [&](std::uint32_t left, std::uint32_t right) {
            return dist(origin, nodes_.at(left).vector) < dist(origin, nodes_.at(right).vector);
        });
        if (items.size() > limit) {
            items.resize(limit);
        }
    }

    void rebuild_with_replacement(std::uint32_t internal_id, const std::vector<float>& vector) {
        std::vector<std::pair<std::uint32_t, std::vector<float>>> vectors;
        vectors.reserve(nodes_.size());
        for (const auto& item : nodes_) {
            vectors.emplace_back(item.first, item.first == internal_id ? vector : item.second.vector);
        }
        rebuild(vectors);
    }

    CollectionConfig config_;
    std::unordered_map<std::uint32_t, Node> nodes_;
    std::optional<std::uint32_t> entrypoint_;
    std::size_t max_level_ = 0;
    std::mt19937 rng_;
    std::exponential_distribution<double> level_distribution_;
};

}  // namespace

std::unique_ptr<VectorIndex> make_hnsw_index(const CollectionConfig& config) {
    return std::make_unique<HnswIndex>(config);
}

}  // namespace vectdb

