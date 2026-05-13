#include "vectdb/vector_database.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

using TestFn = std::function<void()>;

struct TestCase {
    std::string name;
    TestFn run;
};

int g_failed = 0;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_close(float actual, float expected, float epsilon, const std::string& message) {
    if (std::fabs(actual - expected) > epsilon) {
        throw std::runtime_error(message + ": expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }
}

template <typename Exception, typename Fn>
void require_throws(Fn&& fn, const std::string& message) {
    try {
        fn();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

std::vector<float> unit_vector(std::size_t dimension, std::size_t active) {
    std::vector<float> vector(dimension, 0.0F);
    vector.at(active) = 1.0F;
    return vector;
}

std::vector<vectdb::Document> make_grid_documents(std::size_t count, std::size_t dimension) {
    std::vector<vectdb::Document> documents;
    documents.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        std::vector<float> vector(dimension, 0.0F);
        vector[i % dimension] = 1.0F + static_cast<float>(i) * 0.001F;
        vector[(i + 1) % dimension] = static_cast<float>(i % 7) * 0.01F;
        documents.push_back({
            "doc-" + std::to_string(i),
            vector,
            {{"split", i % 2 == 0 ? "train" : "eval"}, {"bucket", std::to_string(i % 5)}},
            "text-" + std::to_string(i),
        });
    }
    return documents;
}

// ============================================================
// Basic search correctness for all metrics x index kinds
// ============================================================

void test_flat_cosine_search_orders_by_similarity() {
    vectdb::Collection collection({"cosine", 3, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert_batch({
        {"x", {10.0F, 0.0F, 0.0F}, {{"split", "train"}}, "x text"},
        {"y", {0.0F, 2.0F, 0.0F}, {{"split", "train"}}, "y text"},
        {"near", {3.0F, 1.0F, 0.0F}, {{"split", "train"}}, "near text"},
    });

    const auto results = collection.search({{1.0F, 0.0F, 0.0F}, 3, {}});
    require(results.size() == 3, "expected three cosine results");
    require(results[0].id == "x", "cosine should normalize stored vectors before ranking");
    require(results[1].id == "near", "cosine should rank angular neighbor second");
    require_close(results[0].score, 1.0F, 0.0001F, "cosine score for identical direction");
}

void test_hnsw_cosine_search_orders_by_similarity() {
    vectdb::Collection collection({"cosine-hnsw", 3, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw});
    collection.upsert_batch({
        {"x", {10.0F, 0.0F, 0.0F}, {{"split", "train"}}, "x text"},
        {"y", {0.0F, 2.0F, 0.0F}, {{"split", "train"}}, "y text"},
        {"near", {3.0F, 1.0F, 0.0F}, {{"split", "train"}}, "near text"},
    });

    const auto results = collection.search({{1.0F, 0.0F, 0.0F}, 3, {}});
    require(results.size() == 3, "expected three hnsw cosine results");
    require(results[0].id == "x", "hnsw cosine should find closest");
    require(results[1].id == "near", "hnsw cosine should rank angular neighbor second");
}

void test_l2_search_orders_by_negative_distance() {
    vectdb::Collection collection({"l2", 2, vectdb::Metric::L2, vectdb::IndexKind::Flat});
    collection.upsert_batch({
        {"far", {10.0F, 10.0F}, {}, "far"},
        {"exact", {2.0F, 3.0F}, {}, "exact"},
        {"near", {3.0F, 3.0F}, {}, "near"},
    });

    const auto results = collection.search({{2.0F, 3.0F}, 3, {}});
    require(results.size() == 3, "expected three l2 results");
    require(results[0].id == "exact", "l2 exact match should rank first");
    require(results[1].id == "near", "l2 nearest non-exact should rank second");
    require_close(results[0].score, -0.0F, 0.0001F, "l2 exact score should be negative zero distance");
    require(results[2].score < results[1].score, "l2 scores should decrease as distance increases");
}

void test_hnsw_l2_search_orders_by_negative_distance() {
    vectdb::Collection collection({"l2-hnsw", 2, vectdb::Metric::L2, vectdb::IndexKind::Hnsw});
    collection.upsert_batch({
        {"far", {10.0F, 10.0F}, {}, "far"},
        {"exact", {2.0F, 3.0F}, {}, "exact"},
        {"near", {3.0F, 3.0F}, {}, "near"},
    });

    const auto results = collection.search({{2.0F, 3.0F}, 3, {}});
    require(results.size() == 3, "expected three hnsw l2 results");
    require(results[0].id == "exact", "hnsw l2 exact match should rank first");
    require(results[1].id == "near", "hnsw l2 nearest non-exact should rank second");
}

void test_inner_product_search_orders_by_dot_product() {
    vectdb::Collection collection({"ip", 3, vectdb::Metric::InnerProduct, vectdb::IndexKind::Flat});
    collection.upsert_batch({
        {"small", {1.0F, 0.0F, 0.0F}, {}, "small"},
        {"large", {5.0F, 0.0F, 0.0F}, {}, "large"},
        {"opposite", {-5.0F, 0.0F, 0.0F}, {}, "opposite"},
    });

    const auto results = collection.search({{1.0F, 0.0F, 0.0F}, 3, {}});
    require(results[0].id == "large", "inner product should rank highest dot first");
    require(results[2].id == "opposite", "negative dot product should rank last");
}

void test_hnsw_inner_product_search_orders_by_dot_product() {
    vectdb::Collection collection({"ip-hnsw", 3, vectdb::Metric::InnerProduct, vectdb::IndexKind::Hnsw});
    collection.upsert_batch({
        {"small", {1.0F, 0.0F, 0.0F}, {}, "small"},
        {"large", {5.0F, 0.0F, 0.0F}, {}, "large"},
        {"opposite", {-5.0F, 0.0F, 0.0F}, {}, "opposite"},
    });

    const auto results = collection.search({{1.0F, 0.0F, 0.0F}, 3, {}});
    require(results[0].id == "large", "hnsw inner product should rank highest dot first");
    require(results[2].id == "opposite", "hnsw inner product negative dot should rank last");
}

// ============================================================
// Edge cases
// ============================================================

void test_empty_collection_search() {
    for (const auto kind : {vectdb::IndexKind::Flat, vectdb::IndexKind::Hnsw}) {
        vectdb::Collection collection({"empty", 2, vectdb::Metric::Cosine, kind});
        require(collection.search({{1.0F, 0.0F}, 5, {}}).empty(), "empty collection search should be empty");
    }
}

void test_single_element_search() {
    for (const auto kind : {vectdb::IndexKind::Flat, vectdb::IndexKind::Hnsw}) {
        vectdb::Collection collection({"single", 2, vectdb::Metric::Cosine, kind});
        collection.upsert({"only", {1.0F, 0.0F}, {}, "only"});
        const auto results = collection.search({{0.0F, 1.0F}, 10, {}});
        require(results.size() == 1, "single element should return one result");
        require(results[0].id == "only", "single element should be returned");
    }
}

void test_k_larger_than_collection() {
    vectdb::Collection collection({"k-big", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert_batch({
        {"a", {1.0F, 0.0F}, {}, ""},
        {"b", {0.0F, 1.0F}, {}, ""},
    });
    const auto many = collection.search({{1.0F, 0.0F}, 100, {}});
    require(many.size() == 2, "k larger than collection should return all records");
}

void test_k_equals_one() {
    vectdb::Collection collection({"k-one", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert_batch({
        {"a", {1.0F, 0.0F}, {}, ""},
        {"b", {0.0F, 1.0F}, {}, ""},
    });
    const auto one = collection.search({{1.0F, 0.0F}, 1, {}});
    require(one.size() == 1, "k=1 should return one result");
    require(one[0].id == "a", "k=1 should return the closest");
}

void test_l2_zero_vector() {
    vectdb::Collection collection({"l2-zero", 3, vectdb::Metric::L2, vectdb::IndexKind::Flat});
    collection.upsert({"zero", {0.0F, 0.0F, 0.0F}, {}, "zero"});
    collection.upsert({"one", {1.0F, 1.0F, 1.0F}, {}, "one"});
    const auto results = collection.search({{0.0F, 0.0F, 0.0F}, 2, {}});
    require(results.size() == 2, "l2 zero vector should be searchable");
    require(results[0].id == "zero", "l2 zero vector should match itself");
}

void test_inner_product_negative_vectors() {
    vectdb::Collection collection({"ip-neg", 2, vectdb::Metric::InnerProduct, vectdb::IndexKind::Flat});
    collection.upsert_batch({
        {"pos", {1.0F, 1.0F}, {}, "pos"},
        {"neg", {-1.0F, -1.0F}, {}, "neg"},
    });
    const auto results = collection.search({{1.0F, 1.0F}, 2, {}});
    require(results[0].id == "pos", "inner product should prefer same direction");
    require(results[1].id == "neg", "inner product should include negative dot products");
}

// ============================================================
// Upsert
// ============================================================

void test_upsert_replaces_without_growing() {
    vectdb::Collection collection({"upsert", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert({"same", {1.0F, 0.0F}, {{"version", "1"}}, "old"});
    collection.upsert({"same", {0.0F, 1.0F}, {{"version", "2"}}, "new"});

    require(collection.stats().size == 1, "upserting same id should not grow collection");
    const auto document = collection.get("same");
    require(document.has_value(), "upserted document should exist");
    require(document->metadata.at("version") == "2", "upsert should replace metadata");
    require(document->text == "new", "upsert should replace text");

    const auto results = collection.search({{0.0F, 1.0F}, 1, {}});
    require(results.size() == 1 && results[0].id == "same", "index should reflect replaced vector");
}

void test_upsert_batch_replaces_multiple() {
    vectdb::Collection collection({"upsert-batch", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert_batch({
        {"a", {1.0F, 0.0F}, {}, "a-old"},
        {"b", {0.0F, 1.0F}, {}, "b-old"},
    });
    collection.upsert_batch({
        {"a", {0.0F, 1.0F}, {{"updated", "true"}}, "a-new"},
        {"b", {1.0F, 0.0F}, {{"updated", "true"}}, "b-new"},
        {"c", {0.5F, 0.5F}, {}, "c-new"},
    });
    require(collection.stats().size == 3, "batch upsert with mix of new/existing should work");
    require(collection.get("a")->text == "a-new", "batch upsert should replace text");
    require(collection.get("b")->text == "b-new", "batch upsert should replace text");
    require(collection.get("c")->text == "c-new", "batch upsert should add new docs");
}

void test_upsert_empty_metadata() {
    vectdb::Collection collection({"empty-meta", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert({"no-meta", {1.0F, 0.0F}, {}, "no metadata"});
    const auto doc = collection.get("no-meta");
    require(doc.has_value(), "document with empty metadata should exist");
    require(doc->metadata.empty(), "metadata should be empty");
}

void test_upsert_empty_text() {
    vectdb::Collection collection({"empty-text", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert({"no-text", {1.0F, 0.0F}, {}, ""});
    const auto doc = collection.get("no-text");
    require(doc.has_value(), "document with empty text should exist");
    require(doc->text.empty(), "text should be empty");
}

// ============================================================
// Delete
// ============================================================

void test_delete_single() {
    for (const auto kind : {vectdb::IndexKind::Flat, vectdb::IndexKind::Hnsw}) {
        vectdb::Collection collection({"delete-single", 2, vectdb::Metric::Cosine, kind});
        collection.upsert_batch({
            {"remove", {1.0F, 0.0F}, {}, ""},
            {"keep", {0.9F, 0.1F}, {}, ""},
        });
        require(collection.erase("remove"), "erase should report deleted id");
        require(!collection.erase("remove"), "erase should report missing id after delete");
        const auto results = collection.search({{1.0F, 0.0F}, 5, {}});
        require(results.size() == 1, "deleted document should not be returned");
        require(results[0].id == "keep", "remaining document should still be searchable");
    }
}

void test_delete_all_documents() {
    for (const auto kind : {vectdb::IndexKind::Flat, vectdb::IndexKind::Hnsw}) {
        vectdb::Collection collection({"delete-all", 2, vectdb::Metric::Cosine, kind});
        collection.upsert_batch({
            {"a", {1.0F, 0.0F}, {}, ""},
            {"b", {0.0F, 1.0F}, {}, ""},
        });
        require(collection.erase("a"), "erase a");
        require(collection.erase("b"), "erase b");
        require(collection.stats().size == 0, "all documents should be deleted");
        require(collection.search({{1.0F, 0.0F}, 5, {}}).empty(), "search after delete all should be empty");
    }
}

void test_delete_non_existent() {
    vectdb::Collection collection({"delete-missing", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    require(!collection.erase("non-existent"), "erasing non-existent id should return false");
}

void test_delete_then_upsert() {
    vectdb::Collection collection({"delete-upsert", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert({"x", {1.0F, 0.0F}, {}, "original"});
    collection.erase("x");
    collection.upsert({"x", {0.0F, 1.0F}, {}, "reinserted"});
    require(collection.stats().size == 1, "delete+upsert should result in one document");
    const auto results = collection.search({{0.0F, 1.0F}, 1, {}});
    require(results[0].id == "x", "reinserted document should be searchable");
}

// ============================================================
// Metadata filtering
// ============================================================

void test_metadata_filter_is_exact() {
    vectdb::Collection collection({"filters", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw});
    collection.upsert_batch({
        {"train-far", {0.0F, 1.0F}, {{"split", "train"}, {"source", "a"}}, "train-far"},
        {"eval-near", {1.0F, 0.0F}, {{"split", "eval"}, {"source", "a"}}, "eval-near"},
        {"train-near", {0.9F, 0.1F}, {{"split", "train"}, {"source", "a"}}, "train-near"},
        {"train-other-source", {1.0F, 0.0F}, {{"split", "train"}, {"source", "b"}}, "train-other-source"},
    });

    const auto results = collection.search({{1.0F, 0.0F}, 10, {{"split", "train"}, {"source", "a"}}});
    require(results.size() == 2, "filter should match all requested metadata keys exactly");
    require(results[0].id == "train-near", "filtered results should still be sorted by score");
    require(results[1].id == "train-far", "filtered search should include lower-scoring matching records");

    const auto empty = collection.search({{1.0F, 0.0F}, 10, {{"split", "missing"}}});
    require(empty.empty(), "non-matching filter should return no results");
}

void test_metadata_filter_single_key() {
    vectdb::Collection collection({"filter-single", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert_batch({
        {"a", {1.0F, 0.0F}, {{"color", "red"}}, ""},
        {"b", {0.0F, 1.0F}, {{"color", "blue"}}, ""},
        {"c", {0.5F, 0.5F}, {{"color", "red"}}, ""},
    });
    const auto results = collection.search({{1.0F, 0.0F}, 10, {{"color", "red"}}});
    require(results.size() == 2, "filter single key should match 2 of 3");
    require(results[0].id == "a", "filtered results should be sorted by score");
    require(results[1].id == "c", "second result should be c");
}

void test_metadata_filter_no_filter_dict() {
    vectdb::Collection collection({"filter-none", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert_batch({
        {"a", {1.0F, 0.0F}, {}, ""},
        {"b", {0.0F, 1.0F}, {}, ""},
    });
    const auto results = collection.search({{1.0F, 0.0F}, 10, {}});
    require(results.size() == 2, "empty filter should match all");
}

void test_metadata_filter_with_hnsw_mixed() {
    vectdb::Collection collection({"filter-hnsw", 4, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw});
    std::vector<vectdb::Document> docs;
    for (std::size_t i = 0; i < 20; ++i) {
        std::vector<float> vec(4, 0.0F);
        vec[i % 4] = 1.0F;
        docs.push_back({"d" + std::to_string(i), vec, {{"group", std::to_string(i % 3)}, {"even", i % 2 == 0 ? "yes" : "no"}}, ""});
    }
    collection.upsert_batch(docs);

    const auto results = collection.search({{1.0F, 0.0F, 0.0F, 0.0F}, 10, {{"group", "0"}, {"even", "yes"}}});
    for (const auto& r : results) {
        require(r.metadata.at("group") == "0", "filter group should match");
        require(r.metadata.at("even") == "yes", "filter even should match");
    }
}

// ============================================================
// Validation and error handling
// ============================================================

void test_validation_errors() {
    require_throws<std::invalid_argument>(
        [] { vectdb::Collection bad({"", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat}); },
        "empty collection name should throw");
    require_throws<std::invalid_argument>(
        [] { vectdb::Collection bad({"bad", 0, vectdb::Metric::Cosine, vectdb::IndexKind::Flat}); },
        "zero dimension should throw");
    require_throws<std::invalid_argument>(
        [] { vectdb::Collection bad({"bad", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw, 0}); },
        "zero hnsw_m should throw");
    require_throws<std::invalid_argument>(
        [] { vectdb::Collection bad({"bad", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw, 4, 0, 64}); },
        "zero hnsw_ef_construction should throw");
    require_throws<std::invalid_argument>(
        [] { vectdb::Collection bad({"bad", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw, 4, 128, 0}); },
        "zero hnsw_ef_search should throw");

    vectdb::Collection collection({"validation", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    require_throws<std::invalid_argument>(
        [&] { collection.upsert({"", {1.0F, 0.0F}, {}, ""}); },
        "empty document id should throw");
    require_throws<std::invalid_argument>(
        [&] { collection.upsert({"bad-dim", {1.0F}, {}, ""}); },
        "bad document dimension should throw");
    require_throws<std::invalid_argument>(
        [&] { collection.upsert({"nan", {std::numeric_limits<float>::quiet_NaN(), 1.0F}, {}, ""}); },
        "non-finite vector should throw");
    require_throws<std::invalid_argument>(
        [&] { collection.upsert({"inf", {std::numeric_limits<float>::infinity(), 1.0F}, {}, ""}); },
        "infinity should throw");
    require_throws<std::invalid_argument>(
        [&] { collection.upsert({"zero", {0.0F, 0.0F}, {}, ""}); },
        "zero cosine vector should throw");
    require_throws<std::invalid_argument>(
        [&] { collection.search({{1.0F, 0.0F}, 0, {}}); },
        "zero search k should throw");
    require_throws<std::invalid_argument>(
        [&] { collection.search({{1.0F}, 1, {}}); },
        "bad query dimension should throw");
    require_throws<std::invalid_argument>(
        [&] { collection.search({{std::numeric_limits<float>::quiet_NaN(), 1.0F}, 1, {}}); },
        "nan query should throw");
}

void test_invalid_batch_is_atomic() {
    vectdb::Collection collection({"atomic", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    require_throws<std::invalid_argument>(
        [&] {
            collection.upsert_batch({
                {"good", {1.0F, 0.0F}, {}, ""},
                {"bad", {0.0F, 0.0F}, {}, ""},
            });
        },
        "invalid batch should throw");
    require(collection.stats().size == 0, "invalid batch should not partially mutate collection");
    require(!collection.get("good").has_value(), "valid document from invalid batch should not be inserted");
}

void test_invalid_batch_wrong_dimension_is_atomic() {
    vectdb::Collection collection({"atomic-dim", 3, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    require_throws<std::invalid_argument>(
        [&] {
            collection.upsert_batch({
                {"a", {1.0F, 0.0F, 0.0F}, {}, "a"},
                {"b", {1.0F, 0.0F}, {}, "b"},
            });
        },
        "wrong dim in batch should throw atomically");
    require(!collection.get("a").has_value(), "valid dim doc from invalid batch should not be inserted");
}

// ============================================================
// HNSW specific
// ============================================================

void test_hnsw_finds_known_neighbors() {
    vectdb::Collection collection({"hnsw", 8, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw, 8, 64, 64});
    std::vector<vectdb::Document> documents;
    for (std::size_t i = 0; i < 8; ++i) {
        documents.push_back({"basis-" + std::to_string(i), unit_vector(8, i), {{"kind", "basis"}}, ""});
    }
    documents.push_back({"target", {0.95F, 0.0F, 0.0F, 0.3F, 0.0F, 0.0F, 0.0F, 0.0F}, {{"kind", "target"}}, ""});
    documents.push_back({"opposite", {-1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F}, {{"kind", "opposite"}}, ""});
    collection.upsert_batch(documents);

    const auto results = collection.search({unit_vector(8, 0), 3, {}, 128});
    require(results.size() == 3, "hnsw should return requested neighbor count");
    require(results[0].id == "basis-0", "hnsw should find the exact seeded unit vector");
    require(results[1].id == "target", "hnsw should rank the next closest vector second");
}

void test_hnsw_replacement_rebuilds_graph() {
    vectdb::Collection collection({"hnsw-replace", 4, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw, 8, 64, 64});
    collection.upsert_batch({
        {"a", {1.0F, 0.0F, 0.0F, 0.0F}, {}, ""},
        {"b", {0.0F, 1.0F, 0.0F, 0.0F}, {}, ""},
        {"c", {0.0F, 0.0F, 1.0F, 0.0F}, {}, ""},
    });
    collection.upsert({"b", {1.0F, 0.0F, 0.0F, 0.0F}, {{"updated", "true"}}, "updated"});

    const auto results = collection.search({{1.0F, 0.0F, 0.0F, 0.0F}, 2, {{"updated", "true"}}});
    require(results.size() == 1, "filtered hnsw replacement should find updated record");
    require(results[0].id == "b", "replacement should update searchable vector and metadata");
}

void test_hnsw_varying_m() {
    for (std::size_t m : {4, 8, 16}) {
        vectdb::Collection collection({"hnsw-m", 4, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw, m, 64, 64});
        collection.upsert_batch(make_grid_documents(20, 4));
        const auto results = collection.search({{1.0F, 0.0F, 0.0F, 0.0F}, 5, {}});
        require(!results.empty(), "hnsw with m=" + std::to_string(m) + " should return results");
        require(results.size() <= 5, "hnsw should respect k limit");
    }
}

void test_hnsw_ef_search_override() {
    vectdb::Collection collection({"hnsw-ef", 4, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw, 8, 64, 32});
    collection.upsert_batch(make_grid_documents(32, 4));

    const auto default_results = collection.search({{1.0F, 0.0F, 0.0F, 0.0F}, 5, {}});
    const auto override_results = collection.search({{1.0F, 0.0F, 0.0F, 0.0F}, 5, {}, 128});
    require(default_results.size() == 5, "default ef search should return k results");
    require(override_results.size() == 5, "overridden ef search should return k results");
}

void test_flat_larger_dataset() {
    vectdb::Collection collection({"flat-large", 16, vectdb::Metric::L2, vectdb::IndexKind::Flat});
    std::vector<vectdb::Document> docs;
    for (std::size_t i = 0; i < 200; ++i) {
        std::vector<float> vec(16, 0.0F);
        vec[0] = 1.0F + static_cast<float>(i) * 0.1F;
        vec[1] = static_cast<float>(i) * 0.01F;
        docs.push_back({"doc-" + std::to_string(i), vec, {}, ""});
    }
    collection.upsert_batch(docs);

    const std::vector<float> query = {1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    const auto results = collection.search({query, 10, {}});
    require(results.size() == 10, "flat large dataset should return k results");
    require(results[0].id == "doc-0", "flat exact search should find closest vector");
}

void test_hnsw_finds_reasonable_results() {
    vectdb::Collection collection({"hnsw-reasonable", 8, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw, 8, 64, 64});
    std::vector<vectdb::Document> docs;
    for (std::size_t i = 0; i < 50; ++i) {
        std::vector<float> vec(8, 0.0F);
        vec[i % 8] = 1.0F;
        docs.push_back({"doc-" + std::to_string(i), vec, {}, ""});
    }
    collection.upsert_batch(docs);

    const auto results = collection.search({unit_vector(8, 0), 5, {}, 128});
    require(results.size() == 5, "hnsw reasonable dataset should return k results");
}

void test_hnsw_l2_scoring_consistency() {
    vectdb::Collection flat({"flat-l2", 4, vectdb::Metric::L2, vectdb::IndexKind::Flat});
    vectdb::Collection hnsw({"hnsw-l2", 4, vectdb::Metric::L2, vectdb::IndexKind::Hnsw, 8, 64, 128});
    auto docs = make_grid_documents(20, 4);
    flat.upsert_batch(docs);
    hnsw.upsert_batch(docs);

    const std::vector<float> query = {1.0F, 0.0F, 0.0F, 0.0F};
    const auto flat_results = flat.search({query, 5, {}});
    const auto hnsw_results = hnsw.search({query, 5, {}, 128});

    require(flat_results.size() == hnsw_results.size(), "flat and hnsw should return same count");
    require(flat_results[0].id == hnsw_results[0].id, "flat and hnsw top-1 should agree for L2");
}

// ============================================================
// Collection stats
// ============================================================

void test_collection_stats() {
    vectdb::Collection collection({"stats", 4, vectdb::Metric::L2, vectdb::IndexKind::Flat});
    auto stats = collection.stats();
    require(stats.name == "stats", "stats name should match");
    require(stats.dimension == 4, "stats dimension should match");
    require(stats.size == 0, "stats size should be 0 for empty");
    require(stats.index_kind == vectdb::IndexKind::Flat, "stats index kind should match");

    collection.upsert_batch(make_grid_documents(10, 4));
    stats = collection.stats();
    require(stats.size == 10, "stats size should reflect upserted count");
}

void test_collection_stats_after_delete() {
    vectdb::Collection collection({"stats-del", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert_batch({
        {"a", {1.0F, 0.0F}, {}, ""},
        {"b", {0.0F, 1.0F}, {}, ""},
        {"c", {0.5F, 0.5F}, {}, ""},
    });
    collection.erase("b");
    require(collection.stats().size == 2, "stats after delete should reflect remaining docs");
}

void test_collection_config() {
    vectdb::CollectionConfig config{"my_collection", 128, vectdb::Metric::InnerProduct, vectdb::IndexKind::Hnsw, 32, 256, 128};
    vectdb::Collection collection(config);
    const auto& retrieved = collection.config();
    require(retrieved.name == "my_collection", "config name should match");
    require(retrieved.dimension == 128, "config dimension should match");
    require(retrieved.metric == vectdb::Metric::InnerProduct, "config metric should match");
    require(retrieved.index_kind == vectdb::IndexKind::Hnsw, "config index kind should match");
    require(retrieved.hnsw_m == 32, "config hnsw_m should match");
    require(retrieved.hnsw_ef_construction == 256, "config hnsw_ef_construction should match");
    require(retrieved.hnsw_ef_search == 128, "config hnsw_ef_search should match");
}

// ============================================================
// Persistence
// ============================================================

void test_collection_persistence_round_trip() {
    const std::filesystem::path path = "vectdb_test_collection_roundtrip.vdb";
    std::filesystem::remove(path);
    {
        vectdb::Collection collection({"persisted", 3, vectdb::Metric::InnerProduct, vectdb::IndexKind::Hnsw});
        collection.upsert_batch({
            {"p1", {1.0F, 0.0F, 0.0F}, {{"source", "train"}, {"lang", "en"}}, "one"},
            {"p2", {0.0F, 1.0F, 0.0F}, {{"source", "eval"}, {"lang", "fr"}}, "two"},
        });
        collection.save(path.string());
    }

    auto loaded = vectdb::Collection::load(path.string());
    require(loaded.config().name == "persisted", "loaded collection name should match");
    require(loaded.config().dimension == 3, "loaded collection dimension should match");
    require(loaded.config().metric == vectdb::Metric::InnerProduct, "loaded metric should match");
    require(loaded.stats().size == 2, "loaded collection size should match");
    const auto document = loaded.get("p2");
    require(document.has_value() && document->metadata.at("lang") == "fr", "loaded metadata should match");
    require(document->text == "two", "loaded text should match");
    const auto results = loaded.search({{1.0F, 0.0F, 0.0F}, 1, {}});
    require(results.size() == 1 && results[0].id == "p1", "loaded index should be searchable");
    std::filesystem::remove(path);
}

void test_persistence_all_metrics_and_indexes() {
    const std::vector<std::pair<vectdb::Metric, vectdb::IndexKind>> combos = {
        {vectdb::Metric::Cosine, vectdb::IndexKind::Flat},
        {vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw},
        {vectdb::Metric::L2, vectdb::IndexKind::Flat},
        {vectdb::Metric::L2, vectdb::IndexKind::Hnsw},
        {vectdb::Metric::InnerProduct, vectdb::IndexKind::Flat},
        {vectdb::Metric::InnerProduct, vectdb::IndexKind::Hnsw},
    };

    for (const auto& [metric, kind] : combos) {
        const std::string name = "combo_" + vectdb::to_string(metric) + "_" + vectdb::to_string(kind);
        const std::filesystem::path path = name + ".vdb";
        std::filesystem::remove(path);

        {
            vectdb::Collection collection({name, 4, metric, kind});
            collection.upsert_batch(make_grid_documents(8, 4));
            collection.save(path.string());
        }

        auto loaded = vectdb::Collection::load(path.string());
        require(loaded.config().name == name, "loaded name should match for " + name);
        require(loaded.config().metric == metric, "loaded metric should match for " + name);
        require(loaded.config().index_kind == kind, "loaded index kind should match for " + name);
        require(loaded.stats().size == 8, "loaded size should match for " + name);
        require(loaded.get("doc-0").has_value(), "loaded doc should exist for " + name);

        std::filesystem::remove(path);
    }
}

void test_persist_empty_collection() {
    const std::filesystem::path path = "vectdb_empty.vdb";
    std::filesystem::remove(path);
    {
        vectdb::Collection collection({"empty", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
        collection.save(path.string());
    }
    auto loaded = vectdb::Collection::load(path.string());
    require(loaded.stats().size == 0, "loaded empty collection should be empty");
    require(loaded.search({{1.0F, 0.0F}, 5, {}}).empty(), "loaded empty search should be empty");
    std::filesystem::remove(path);
}

void test_persist_and_search_after_load() {
    const std::filesystem::path path = "vectdb_search_after_load.vdb";
    std::filesystem::remove(path);
    {
        vectdb::Collection collection({"searchable", 3, vectdb::Metric::L2, vectdb::IndexKind::Flat});
        collection.upsert_batch({
            {"a", {1.0F, 0.0F, 0.0F}, {}, ""},
            {"b", {0.0F, 1.0F, 0.0F}, {}, ""},
        });
        collection.save(path.string());
    }
    auto loaded = vectdb::Collection::load(path.string());
    const auto results = loaded.search({{1.0F, 0.0F, 0.0F}, 5, {}});
    require(results.size() == 2, "loaded collection should be searchable");
    require(results[0].id == "a", "loaded search should return correct order");
    std::filesystem::remove(path);
}

void test_collection_load_rejects_invalid_file() {
    const std::filesystem::path path = "vectdb_invalid_file.vdb";
    {
        std::ofstream out(path, std::ios::binary);
        out << "not-vectdb";
    }
    require_throws<std::runtime_error>(
        [&] { static_cast<void>(vectdb::Collection::load(path.string())); },
        "invalid persistence file should throw");
    std::filesystem::remove(path);
}

void test_collection_load_rejects_wrong_version() {
    const std::filesystem::path path = "vectdb_wrong_version.vdb";
    {
        std::ofstream out(path, std::ios::binary);
        const std::uint32_t magic = 0x56444231;
        const std::uint32_t version = 999;
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    }
    require_throws<std::runtime_error>(
        [&] { static_cast<void>(vectdb::Collection::load(path.string())); },
        "wrong version should throw");
    std::filesystem::remove(path);
}

void test_persist_rejects_bad_path() {
    vectdb::Collection collection({"bad-path", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert({"x", {1.0F, 0.0F}, {}, ""});
    require_throws<std::runtime_error>(
        [&] { collection.save("/nonexistent_dir/collection.vdb"); },
        "saving to bad path should throw");
}

// ============================================================
// VectorDatabase management
// ============================================================

void test_vector_database_create_and_drop() {
    vectdb::VectorDatabase db;
    auto& a = db.create_collection({"a", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    auto& b = db.create_collection({"b", 2, vectdb::Metric::L2, vectdb::IndexKind::Flat});
    a.upsert({"a1", {1.0F, 0.0F}, {}, "a1"});
    b.upsert({"b1", {2.0F, 2.0F}, {}, "b1"});

    require(db.has_collection("a"), "database should report existing collection");
    require(db.has_collection("b"), "database should report existing collection");
    require(!db.has_collection("missing"), "database should report missing collection");
    require_throws<std::invalid_argument>(
        [&] { db.create_collection({"a", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat}); },
        "duplicate collection should throw");

    const auto names = db.list_collections();
    require((names == std::vector<std::string>{"a", "b"}), "collection names should be sorted");

    require(db.drop_collection("b"), "drop existing collection should return true");
    require(!db.drop_collection("b"), "drop missing collection should return false");
    require_throws<std::out_of_range>(
        [&] { static_cast<void>(db.collection("b")); },
        "accessing dropped collection should throw");
}

void test_vector_database_persistence() {
    const std::filesystem::path dir = "vectdb_test_db";
    std::filesystem::remove_all(dir);

    {
        vectdb::VectorDatabase db;
        auto& a = db.create_collection({"alpha", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
        auto& b = db.create_collection({"beta", 2, vectdb::Metric::L2, vectdb::IndexKind::Flat});
        a.upsert({"a1", {1.0F, 0.0F}, {}, "a1"});
        b.upsert({"b1", {2.0F, 2.0F}, {}, "b1"});
        db.save(dir.string());
    }

    vectdb::VectorDatabase loaded;
    loaded.load(dir.string());
    require(loaded.has_collection("alpha") && loaded.has_collection("beta"), "loaded database should contain saved collections");
    require(loaded.collection("alpha").get("a1").has_value(), "loaded database should preserve collection contents");
    require(loaded.collection("alpha").config().metric == vectdb::Metric::Cosine, "loaded metric should match");

    std::filesystem::remove_all(dir);
}

void test_database_load_ignores_non_collection_files() {
    const std::filesystem::path dir = "vectdb_test_mixed_dir";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "notes.txt");
        out << "ignore me";
    }

    vectdb::Collection collection({"only", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert({"x", {1.0F, 0.0F}, {}, ""});
    collection.save((dir / "only.vdb").string());

    vectdb::VectorDatabase db;
    db.load(dir.string());
    require(db.list_collections() == std::vector<std::string>{"only"}, "load should ignore non-vdb files");
    std::filesystem::remove_all(dir);
}

void test_database_load_empty_directory() {
    const std::filesystem::path dir = "vectdb_empty_dir";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    vectdb::VectorDatabase db;
    db.load(dir.string());
    require(db.list_collections().empty(), "load empty directory should result in no collections");
    std::filesystem::remove_all(dir);
}

void test_database_load_nonexistent_directory() {
    const std::filesystem::path dir = "vectdb_nonexistent_dir";
    std::filesystem::remove_all(dir);

    vectdb::VectorDatabase db;
    require_throws<std::runtime_error>(
        [&] { db.load(dir.string()); },
        "loading nonexistent directory should throw");
}

void test_database_collection_const_access() {
    vectdb::VectorDatabase db;
    db.create_collection({"x", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    const auto& cdb = db;
    const auto& collection = cdb.collection("x");
    require(collection.config().name == "x", "const access should work");
}

void test_database_multiple_collections_independent() {
    vectdb::VectorDatabase db;
    auto& c1 = db.create_collection({"c1", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    auto& c2 = db.create_collection({"c2", 3, vectdb::Metric::L2, vectdb::IndexKind::Hnsw});

    c1.upsert({"a", {1.0F, 0.0F}, {}, "a"});
    c2.upsert({"b", {1.0F, 0.0F, 0.0F}, {}, "b"});

    require(c1.stats().size == 1, "collections should be independent");
    require(c2.stats().size == 1, "collections should be independent");
    require(c1.config().dimension == 2, "dimensions should differ per collection");
    require(c2.config().dimension == 3, "dimensions should differ per collection");
}

// ============================================================
// Move semantics
// ============================================================

void test_collection_move_constructor() {
    vectdb::Collection original({"movable", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    original.upsert({"x", {1.0F, 0.0F}, {}, "x"});
    original.upsert({"y", {0.0F, 1.0F}, {}, "y"});

    vectdb::Collection moved(std::move(original));
    require(moved.config().name == "movable", "moved collection should retain name");
    require(moved.stats().size == 2, "moved collection should retain data");
    const auto doc = moved.get("x");
    require(doc.has_value() && doc->text == "x", "moved collection should have documents");
}

void test_collection_move_assignment() {
    vectdb::Collection a({"a", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    vectdb::Collection b({"b", 3, vectdb::Metric::L2, vectdb::IndexKind::Hnsw});
    a.upsert({"a1", {1.0F, 0.0F}, {}, "a1"});
    b.upsert({"b1", {1.0F, 0.0F, 0.0F}, {}, "b1"});

    a = std::move(b);
    require(a.config().name == "b", "move-assigned collection should take source name");
    require(a.stats().size == 1, "move-assigned collection should have source data");
    const auto doc = a.get("b1");
    require(doc.has_value() && doc->text == "b1", "move-assigned should have source docs");
}

// ============================================================
// String conversions
// ============================================================

void test_metric_and_index_string_round_trips() {
    require(vectdb::metric_from_string(vectdb::to_string(vectdb::Metric::Cosine)) == vectdb::Metric::Cosine, "cosine string round trip");
    require(vectdb::metric_from_string(vectdb::to_string(vectdb::Metric::L2)) == vectdb::Metric::L2, "l2 string round trip");
    require(vectdb::metric_from_string(vectdb::to_string(vectdb::Metric::InnerProduct)) == vectdb::Metric::InnerProduct, "inner product string round trip");
    require(vectdb::index_kind_from_string(vectdb::to_string(vectdb::IndexKind::Flat)) == vectdb::IndexKind::Flat, "flat string round trip");
    require(vectdb::index_kind_from_string(vectdb::to_string(vectdb::IndexKind::Hnsw)) == vectdb::IndexKind::Hnsw, "hnsw string round trip");

    require_throws<std::invalid_argument>([] { static_cast<void>(vectdb::metric_from_string("unknown")); }, "unknown metric should throw");
    require_throws<std::invalid_argument>([] { static_cast<void>(vectdb::metric_from_string("")); }, "empty metric should throw");
    require_throws<std::invalid_argument>([] { static_cast<void>(vectdb::index_kind_from_string("unknown")); }, "unknown index kind should throw");
    require_throws<std::invalid_argument>([] { static_cast<void>(vectdb::index_kind_from_string("")); }, "empty index kind should throw");
}

// ============================================================
// Large batch operations
// ============================================================

void test_large_batch_upsert() {
    vectdb::Collection collection({"large-batch", 8, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    std::vector<vectdb::Document> docs;
    for (std::size_t i = 0; i < 1000; ++i) {
        std::vector<float> vec(8, 0.0F);
        vec[i % 8] = 1.0F;
        docs.push_back({"large-" + std::to_string(i), vec, {{"idx", std::to_string(i)}}, "text-" + std::to_string(i)});
    }
    collection.upsert_batch(docs);
    require(collection.stats().size == 1000, "large batch should insert all documents");
    const auto results = collection.search({{1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F}, 5, {}});
    require(results.size() == 5, "large batch search should return k results");
}

void test_large_batch_hnsw() {
    vectdb::Collection collection({"large-hnsw", 8, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw, 16, 128, 128});
    std::vector<vectdb::Document> docs;
    for (std::size_t i = 0; i < 500; ++i) {
        std::vector<float> vec(8, 0.0F);
        vec[i % 8] = 1.0F + static_cast<float>(i) * 0.0001F;
        docs.push_back({"hnsw-" + std::to_string(i), vec, {}, ""});
    }
    collection.upsert_batch(docs);
    require(collection.stats().size == 500, "hnsw large batch should insert all");
    const auto results = collection.search({{1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F}, 10, {}});
    require(results.size() == 10, "hnsw large batch search should work");
}

// ============================================================
// Concurrent access
// ============================================================

void test_concurrent_readers_and_writer_do_not_corrupt_state() {
    vectdb::Collection collection({"concurrent", 4, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert_batch(make_grid_documents(64, 4));

    std::atomic<bool> stop{false};
    std::atomic<int> failures{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&] {
            while (!stop.load()) {
                try {
                    const auto results = collection.search({unit_vector(4, 0), 3, {}});
                    if (results.empty() || results.size() > 3) {
                        ++failures;
                    }
                } catch (...) {
                    ++failures;
                }
            }
        });
    }

    for (std::size_t i = 0; i < 32; ++i) {
        collection.upsert({"new-" + std::to_string(i), unit_vector(4, i % 4), {{"split", "train"}}, "new"});
    }
    stop = true;
    for (auto& reader : readers) {
        reader.join();
    }

    require(failures.load() == 0, "concurrent readers should not observe invalid state or exceptions");
    require(collection.stats().size == 96, "writer should insert all new records");
}

void test_concurrent_readers_only() {
    vectdb::Collection collection({"concurrent-ro", 4, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert_batch(make_grid_documents(32, 4));

    std::atomic<int> successes{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 8; ++t) {
        readers.emplace_back([&] {
            for (int i = 0; i < 50; ++i) {
                try {
                    const auto results = collection.search({unit_vector(4, 0), 3, {}});
                    if (!results.empty() && results.size() <= 3) {
                        successes.fetch_add(1);
                    }
                } catch (...) {
                }
            }
        });
    }
    for (auto& reader : readers) {
        reader.join();
    }
    require(successes.load() == 8 * 50, "all concurrent reads should succeed");
}

void test_concurrent_writers() {
    vectdb::Collection collection({"concurrent-writers", 4, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});

    std::atomic<int> write_failures{0};
    std::vector<std::thread> writers;
    for (int t = 0; t < 4; ++t) {
        writers.emplace_back([&, t] {
            for (int i = 0; i < 25; ++i) {
                try {
                    collection.upsert({"w" + std::to_string(t) + "-" + std::to_string(i), unit_vector(4, (t + i) % 4), {}, ""});
                } catch (...) {
                    write_failures.fetch_add(1);
                }
            }
        });
    }
    for (auto& writer : writers) {
        writer.join();
    }
    require(write_failures.load() == 0, "concurrent writers should not fail");
    require(collection.stats().size == 100, "concurrent writers should insert all records");
}

void test_concurrent_read_write_mixed() {
    vectdb::Collection collection({"mixed", 4, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert_batch(make_grid_documents(20, 4));

    std::atomic<bool> stop{false};
    std::atomic<int> read_failures{0};
    std::atomic<int> write_failures{0};

    std::thread reader([&] {
        while (!stop.load()) {
            try {
                collection.search({unit_vector(4, 0), 3, {}});
            } catch (...) {
                read_failures.fetch_add(1);
            }
        }
    });

    std::thread writer([&] {
        for (std::size_t i = 0; i < 50; ++i) {
            try {
                collection.upsert({"mix-" + std::to_string(i), unit_vector(4, i % 4), {}, ""});
            } catch (...) {
                write_failures.fetch_add(1);
            }
        }
        stop = true;
    });

    writer.join();
    reader.join();

    require(read_failures.load() == 0, "mixed concurrent reads should not fail");
    require(write_failures.load() == 0, "mixed concurrent writes should not fail");
}

// ============================================================
// Scoring correctness
// ============================================================

void test_cosine_score_is_dot_of_unit_vectors() {
    vectdb::Collection collection({"cosine-score", 4, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert_batch({
        {"a", {2.0F, 0.0F, 0.0F, 0.0F}, {}, ""},
        {"b", {1.0F, 1.0F, 0.0F, 0.0F}, {}, ""},
    });

    const auto results = collection.search({{3.0F, 0.0F, 0.0F, 0.0F}, 2, {}});
    require_close(results[0].score, 1.0F, 0.0001F, "cosine of identical direction should be 1");
    require_close(results[1].score, 0.7071F, 0.01F, "cosine of 45-degree angle should be ~0.707");
}

void test_l2_score_is_negative_distance() {
    vectdb::Collection collection({"l2-score", 2, vectdb::Metric::L2, vectdb::IndexKind::Flat});
    collection.upsert({"p", {3.0F, 4.0F}, {}, ""});

    const auto results = collection.search({{0.0F, 0.0F}, 1, {}});
    require_close(results[0].score, -5.0F, 0.0001F, "l2 distance from (0,0) to (3,4) should be -5");
}

void test_inner_product_score_is_raw_dot() {
    vectdb::Collection collection({"ip-score", 3, vectdb::Metric::InnerProduct, vectdb::IndexKind::Flat});
    collection.upsert({"p", {1.0F, 2.0F, 3.0F}, {}, ""});

    const auto results = collection.search({{4.0F, 5.0F, 6.0F}, 1, {}});
    require_close(results[0].score, 32.0F, 0.0001F, "dot product 1*4+2*5+3*6 = 32");
}

void test_cosine_query_is_normalized() {
    vectdb::Collection collection({"cosine-query", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert({"x", {1.0F, 0.0F}, {}, ""});
    const auto results = collection.search({{5.0F, 0.0F}, 1, {}});
    require_close(results[0].score, 1.0F, 0.0001F, "query normalization should make direction match score 1");
}

// ============================================================
// Get document
// ============================================================

void test_get_existing_document() {
    vectdb::Collection collection({"get-test", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert({"x", {1.0F, 0.0F}, {{"key", "val"}}, "hello"});
    const auto doc = collection.get("x");
    require(doc.has_value(), "get should return existing document");
    require(doc->id == "x", "get should return correct id");
    require(doc->text == "hello", "get should return correct text");
    require(doc->metadata.at("key") == "val", "get should return correct metadata");
}

void test_get_nonexistent_document() {
    vectdb::Collection collection({"get-missing", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    const auto doc = collection.get("nonexistent");
    require(!doc.has_value(), "get should return nullopt for missing document");
}

void test_get_after_delete() {
    vectdb::Collection collection({"get-after-del", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    collection.upsert({"gone", {1.0F, 0.0F}, {}, "gone"});
    collection.erase("gone");
    const auto doc = collection.get("gone");
    require(!doc.has_value(), "get should return nullopt after delete");
}

// ============================================================
// HNSW with various ef values
// ============================================================

void test_hnsw_ef_construction_variations() {
    for (std::size_t ef : {32, 64, 128}) {
        vectdb::Collection collection({"hnsw-ef-c", 4, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw, 8, ef, 64});
        collection.upsert_batch(make_grid_documents(30, 4));
        const auto results = collection.search({{1.0F, 0.0F, 0.0F, 0.0F}, 5, {}});
        require(!results.empty(), "hnsw with ef_construction=" + std::to_string(ef) + " should work");
    }
}

void test_hnsw_search_with_ef_override_various() {
    vectdb::Collection collection({"hnsw-ef-override", 4, vectdb::Metric::Cosine, vectdb::IndexKind::Hnsw, 8, 64, 32});
    collection.upsert_batch(make_grid_documents(40, 4));

    for (std::size_t ef : {16, 32, 64, 128}) {
        const auto results = collection.search({{1.0F, 0.0F, 0.0F, 0.0F}, 5, {}, ef});
        require(results.size() == 5, "hnsw ef=" + std::to_string(ef) + " should return k results");
    }
}

// ============================================================
// Negative cosine vectors (allowed with non-cosine metrics)
// ============================================================

void test_l2_with_negative_vectors() {
    vectdb::Collection collection({"l2-neg", 2, vectdb::Metric::L2, vectdb::IndexKind::Flat});
    collection.upsert({"neg", {-1.0F, -1.0F}, {}, "negative"});
    const auto results = collection.search({{1.0F, 1.0F}, 1, {}});
    require(results.size() == 1, "l2 with negative vectors should work");
    require_close(results[0].score, -std::sqrt(8.0F), 0.0001F, "l2 distance should be correct");
}

// ============================================================
// Multiple deletes and upserts interleaved
// ============================================================

void test_interleaved_delete_upsert() {
    vectdb::Collection collection({"interleave", 2, vectdb::Metric::Cosine, vectdb::IndexKind::Flat});
    for (int i = 0; i < 10; ++i) {
        collection.upsert({"x-" + std::to_string(i), {1.0F, 0.0F}, {}, ""});
    }
    for (int i = 0; i < 10; i += 2) {
        collection.erase("x-" + std::to_string(i));
    }
    for (int i = 0; i < 5; ++i) {
        collection.upsert({"x-" + std::to_string(i), {0.0F, 1.0F}, {}, "replaced"});
    }
    require(collection.stats().size == 8, "interleaved delete+upsert should stabilize");
    const auto doc = collection.get("x-0");
    require(doc.has_value() && doc->text == "replaced", "re-upserted doc should have new text");
}

}  // namespace

int main() {
    const std::vector<TestCase> tests = {
        // Basic search correctness for all metrics x index kinds
        {"flat cosine search orders by similarity", test_flat_cosine_search_orders_by_similarity},
        {"hnsw cosine search orders by similarity", test_hnsw_cosine_search_orders_by_similarity},
        {"l2 search orders by negative distance", test_l2_search_orders_by_negative_distance},
        {"hnsw l2 search orders by negative distance", test_hnsw_l2_search_orders_by_negative_distance},
        {"inner product search orders by dot product", test_inner_product_search_orders_by_dot_product},
        {"hnsw inner product search orders by dot product", test_hnsw_inner_product_search_orders_by_dot_product},

        // Edge cases
        {"empty collection search", test_empty_collection_search},
        {"single element search", test_single_element_search},
        {"k larger than collection", test_k_larger_than_collection},
        {"k equals one", test_k_equals_one},
        {"l2 zero vector", test_l2_zero_vector},
        {"inner product negative vectors", test_inner_product_negative_vectors},

        // Upsert
        {"upsert replaces without growing", test_upsert_replaces_without_growing},
        {"batch upsert replaces multiple", test_upsert_batch_replaces_multiple},
        {"upsert empty metadata", test_upsert_empty_metadata},
        {"upsert empty text", test_upsert_empty_text},

        // Delete
        {"delete single (flat + hnsw)", test_delete_single},
        {"delete all documents", test_delete_all_documents},
        {"delete non-existent", test_delete_non_existent},
        {"delete then upsert", test_delete_then_upsert},

        // Metadata filtering
        {"metadata filter is exact", test_metadata_filter_is_exact},
        {"metadata filter single key", test_metadata_filter_single_key},
        {"metadata filter no filter dict", test_metadata_filter_no_filter_dict},
        {"metadata filter with hnsw mixed", test_metadata_filter_with_hnsw_mixed},

        // Validation and error handling
        {"validation errors", test_validation_errors},
        {"invalid batch is atomic", test_invalid_batch_is_atomic},
        {"invalid batch wrong dimension is atomic", test_invalid_batch_wrong_dimension_is_atomic},

        // HNSW specific
        {"hnsw finds known neighbors", test_hnsw_finds_known_neighbors},
        {"hnsw replacement rebuilds graph", test_hnsw_replacement_rebuilds_graph},
        {"hnsw varying m", test_hnsw_varying_m},
        {"hnsw ef search override", test_hnsw_ef_search_override},
        {"flat larger dataset", test_flat_larger_dataset},
        {"hnsw finds reasonable results", test_hnsw_finds_reasonable_results},
        {"hnsw l2 scoring consistency with flat", test_hnsw_l2_scoring_consistency},
        {"hnsw ef construction variations", test_hnsw_ef_construction_variations},
        {"hnsw search with ef override various", test_hnsw_search_with_ef_override_various},

        // Collection stats
        {"collection stats", test_collection_stats},
        {"collection stats after delete", test_collection_stats_after_delete},
        {"collection config", test_collection_config},

        // Persistence
        {"collection persistence round trip", test_collection_persistence_round_trip},
        {"persistence all metrics and indexes", test_persistence_all_metrics_and_indexes},
        {"persist empty collection", test_persist_empty_collection},
        {"persist and search after load", test_persist_and_search_after_load},
        {"collection load rejects invalid file", test_collection_load_rejects_invalid_file},
        {"collection load rejects wrong version", test_collection_load_rejects_wrong_version},
        {"persist rejects bad path", test_persist_rejects_bad_path},

        // VectorDatabase management
        {"vector database create and drop", test_vector_database_create_and_drop},
        {"vector database persistence", test_vector_database_persistence},
        {"database load ignores non-collection files", test_database_load_ignores_non_collection_files},
        {"database load empty directory", test_database_load_empty_directory},
        {"database load nonexistent directory", test_database_load_nonexistent_directory},
        {"database collection const access", test_database_collection_const_access},
        {"database multiple collections independent", test_database_multiple_collections_independent},

        // Move semantics
        {"collection move constructor", test_collection_move_constructor},
        {"collection move assignment", test_collection_move_assignment},

        // String conversions
        {"metric and index string round trips", test_metric_and_index_string_round_trips},

        // Large batch operations
        {"large batch upsert", test_large_batch_upsert},
        {"large batch hnsw", test_large_batch_hnsw},

        // Concurrent access
        {"concurrent readers and writer do not corrupt state", test_concurrent_readers_and_writer_do_not_corrupt_state},
        {"concurrent readers only", test_concurrent_readers_only},
        {"concurrent writers", test_concurrent_writers},
        {"concurrent read write mixed", test_concurrent_read_write_mixed},

        // Scoring correctness
        {"cosine score is dot of unit vectors", test_cosine_score_is_dot_of_unit_vectors},
        {"l2 score is negative distance", test_l2_score_is_negative_distance},
        {"inner product score is raw dot", test_inner_product_score_is_raw_dot},
        {"cosine query is normalized", test_cosine_query_is_normalized},

        // Get document
        {"get existing document", test_get_existing_document},
        {"get nonexistent document", test_get_nonexistent_document},
        {"get after delete", test_get_after_delete},

        // Negative cosine vectors (allowed with non-cosine metrics)
        {"l2 with negative vectors", test_l2_with_negative_vectors},

        // Multiple deletes and upserts interleaved
        {"interleaved delete upsert", test_interleaved_delete_upsert},
    };

    int failed = 0;
    int total = 0;
    for (const auto& test : tests) {
        ++total;
        try {
            test.run();
            std::cout << "[PASS] " << test.name << '\n';
        } catch (const std::exception& error) {
            ++failed;
            std::cerr << "[FAIL] " << test.name << ": " << error.what() << '\n';
        } catch (...) {
            ++failed;
            std::cerr << "[FAIL] " << test.name << ": unknown exception\n";
        }
    }

    if (failed != 0) {
        std::cerr << failed << "/" << total << " test(s) failed\n";
        return 1;
    }
    std::cout << total << "/" << total << " test(s) passed\n";
    return 0;
}
