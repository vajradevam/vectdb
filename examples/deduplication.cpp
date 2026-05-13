#include "vectdb/vector_database.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

std::vector<float> random_vector(std::size_t dim, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> vec(dim);
    for (auto& v : vec) v = dist(rng);
    float norm = 0.0F;
    for (auto v : vec) norm += v * v;
    norm = std::sqrt(norm);
    for (auto& v : vec) v /= norm;
    return vec;
}

int main() {
    constexpr std::size_t dim = 32;
    constexpr float similarity_threshold = 0.85F;
    std::mt19937 rng(42);

    vectdb::VectorDatabase db;
    auto& collection = db.create_collection({
        "docs", dim,
        vectdb::Metric::Cosine,
        vectdb::IndexKind::Flat,
    });

    std::vector<vectdb::Document> docs;
    for (std::size_t i = 0; i < 50; ++i) {
        auto vec = random_vector(dim, rng);
        docs.push_back({"original-" + std::to_string(i), vec, {}, "Original " + std::to_string(i)});
    }

    for (std::size_t i = 0; i < 20; ++i) {
        auto base = docs[i % 50].vector;
        for (auto& v : base) v += static_cast<float>(i % 3) * 0.02F;
        float norm = 0.0F;
        for (auto v : base) norm += v * v;
        norm = std::sqrt(norm);
        for (auto& v : base) v /= norm;
        docs.push_back({"dup-" + std::to_string(i), base, {}, "Near-dup of " + docs[i % 50].id});
    }

    collection.upsert_batch(docs);
    std::cout << "Indexed " << collection.stats().size << " documents\n\n";

    std::cout << "=== Deduplication (threshold: " << similarity_threshold << ") ===\n";
    int dups_found = 0;
    for (std::size_t i = 0; i < docs.size(); ++i) {
        vectdb::SearchQuery query;
        query.vector = docs[i].vector;
        query.k = 5;
        auto results = collection.search(query);

        for (std::size_t j = 1; j < results.size(); ++j) {
            if (results[j].score >= similarity_threshold) {
                std::cout << docs[i].id << " ~ " << results[j].id
                          << " score=" << results[j].score << '\n';
                ++dups_found;
            }
        }
    }
    std::cout << "Found " << dups_found << " near-duplicate pairs\n";

    return 0;
}
