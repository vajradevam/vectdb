#include "vectdb/vector_database.hpp"

#include <iostream>

int main() {
    vectdb::VectorDatabase db;
    auto& chunks = db.create_collection({
        "training_chunks",
        4,
        vectdb::Metric::Cosine,
        vectdb::IndexKind::Hnsw,
    });

    chunks.upsert_batch({
        {"doc-001", {0.91F, 0.11F, 0.02F, 0.01F}, {{"split", "train"}, {"source", "manual"}}, "Transformer pretraining uses tokenized corpora."},
        {"doc-002", {0.02F, 0.88F, 0.09F, 0.01F}, {{"split", "eval"}, {"source", "manual"}}, "Evaluation data should stay isolated from training."},
        {"doc-003", {0.84F, 0.16F, 0.04F, 0.02F}, {{"split", "train"}, {"source", "notes"}}, "Embedding indexes help retrieve semantically close chunks."},
    });

    vectdb::SearchQuery query;
    query.vector = {0.9F, 0.1F, 0.0F, 0.0F};
    query.k = 2;
    query.filter = {{"split", "train"}};

    for (const auto& result : chunks.search(query)) {
        std::cout << result.id << " score=" << result.score << " text=" << result.text << '\n';
    }

    chunks.save("training_chunks.vdb");
    auto reloaded = vectdb::Collection::load("training_chunks.vdb");
    std::cout << "reloaded size=" << reloaded.stats().size << '\n';
}

