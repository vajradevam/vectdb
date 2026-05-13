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
    std::mt19937 rng(42);

    vectdb::VectorDatabase db;

    auto& documents = db.create_collection({
        "documents", 128,
        vectdb::Metric::Cosine,
        vectdb::IndexKind::Hnsw, 16, 128, 64,
    });

    auto& images = db.create_collection({
        "images", 512,
        vectdb::Metric::L2,
        vectdb::IndexKind::Flat,
    });

    auto& audio = db.create_collection({
        "audio", 64,
        vectdb::Metric::InnerProduct,
        vectdb::IndexKind::Hnsw, 8, 64, 64,
    });

    std::vector<vectdb::Document> doc_docs;
    for (std::size_t i = 0; i < 50; ++i) {
        doc_docs.push_back({
            "doc-" + std::to_string(i),
            random_vector(128, rng),
            {{"type", "text"}, {"lang", i % 2 == 0 ? "en" : "fr"}},
            "Document " + std::to_string(i) + " full text here",
        });
    }
    documents.upsert_batch(doc_docs);

    std::vector<vectdb::Document> img_docs;
    for (std::size_t i = 0; i < 30; ++i) {
        img_docs.push_back({
            "img-" + std::to_string(i),
            random_vector(512, rng),
            {{"type", "image"}, {"format", i % 2 == 0 ? "png" : "jpg"}},
            "",
        });
    }
    images.upsert_batch(img_docs);

    std::vector<vectdb::Document> aud_docs;
    for (std::size_t i = 0; i < 20; ++i) {
        aud_docs.push_back({
            "aud-" + std::to_string(i),
            random_vector(64, rng),
            {{"type", "audio"}, {"duration_ms", std::to_string(1000 + i * 500)}},
            "",
        });
    }
    audio.upsert_batch(aud_docs);

    std::cout << "=== Multi-Collection Vector Database ===\n\n";

    for (const auto& name : db.list_collections()) {
        const auto& coll = db.collection(name);
        auto stats = coll.stats();
        std::cout << "Collection: " << name << '\n';
        std::cout << "  Dimension: " << stats.dimension << '\n';
        std::cout << "  Size: " << stats.size << '\n';
        std::cout << "  Index: " << vectdb::to_string(stats.index_kind) << '\n';
    }

    std::cout << "\n=== Cross-Collection Search ===\n";

    auto query_doc = random_vector(128, rng);
    auto query_img = random_vector(512, rng);
    auto query_aud = random_vector(64, rng);

    auto doc_results = documents.search({query_doc, 3, {}});
    std::cout << "Documents top-3:\n";
    for (auto& r : doc_results)
        std::cout << "  " << r.id << " score=" << r.score << '\n';

    auto img_results = images.search({query_img, 3, {{"format", "png"}}});
    std::cout << "Images (png only) top-3:\n";
    for (auto& r : img_results)
        std::cout << "  " << r.id << " score=" << r.score << '\n';

    auto aud_results = audio.search({query_aud, 3, {}});
    std::cout << "Audio top-3:\n";
    for (auto& r : aud_results)
        std::cout << "  " << r.id << " score=" << r.score << '\n';

    std::cout << "\n=== Persistence ===\n";
    db.save("multi_collection_db");
    std::cout << "Saved to multi_collection_db/\n";

    vectdb::VectorDatabase reloaded;
    reloaded.load("multi_collection_db");
    std::cout << "Reloaded " << reloaded.list_collections().size() << " collections\n";
    for (const auto& name : reloaded.list_collections()) {
        std::cout << "  " << name << ": " << reloaded.collection(name).stats().size << " items\n";
    }

    return 0;
}
