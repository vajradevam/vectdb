#include "vectdb/vector_database.hpp"

#include <algorithm>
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
    constexpr std::size_t dim = 64;
    constexpr std::size_t n_queries = 5;
    constexpr std::size_t k = 10;
    constexpr std::size_t hard_negatives = 3;

    std::mt19937 rng(42);

    vectdb::VectorDatabase db;
    auto& corpus = db.create_collection({
        "corpus", dim,
        vectdb::Metric::Cosine,
        vectdb::IndexKind::Hnsw, 16, 128, 128,
    });

    std::vector<vectdb::Document> docs;
    for (std::size_t i = 0; i < 200; ++i) {
        auto vec = random_vector(dim, rng);
        docs.push_back({
            "doc-" + std::to_string(i),
            vec,
            {{"source", i < 150 ? "wiki" : "books"}},
            "Document " + std::to_string(i) + " content",
        });
    }
    corpus.upsert_batch(docs);
    std::cout << "Indexed " << corpus.stats().size << " documents\n\n";

    std::cout << "=== Hard Negative Mining ===\n";
    for (std::size_t q = 0; q < n_queries; ++q) {
        auto query_vec = random_vector(dim, rng);

        vectdb::SearchQuery query;
        query.vector = query_vec;
        query.k = k;
        auto results = corpus.search(query);

        std::cout << "Query " << (q + 1) << " top-" << k << " results:\n";
        for (std::size_t i = 0; i < results.size(); ++i) {
            auto& r = results[i];
            std::cout << "  " << (i + 1) << ". " << r.id
                      << " score=" << r.score << '\n';
        }

        std::cout << "  Hard negatives (bottom " << hard_negatives
                  << " among top " << k << "):\n";
        for (std::size_t i = k - hard_negatives; i < results.size(); ++i) {
            auto& r = results[i];
            std::cout << "    " << r.id << " score=" << r.score << '\n';
        }
        std::cout << '\n';
    }

    return 0;
}
