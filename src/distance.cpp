#include "distance.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vectdb {
namespace {

float dot_product(const std::vector<float>& a, const std::vector<float>& b) {
    float sum = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float squared_l2(const std::vector<float>& a, const std::vector<float>& b) {
    float sum = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

}  // namespace

float similarity_score(Metric metric, const std::vector<float>& a, const std::vector<float>& b) {
    switch (metric) {
        case Metric::Cosine:
        case Metric::InnerProduct:
            return dot_product(a, b);
        case Metric::L2:
            return -std::sqrt(squared_l2(a, b));
    }
    throw std::invalid_argument("unknown metric");
}

float distance_for_ordering(Metric metric, const std::vector<float>& a, const std::vector<float>& b) {
    switch (metric) {
        case Metric::Cosine:
        case Metric::InnerProduct:
            return -dot_product(a, b);
        case Metric::L2:
            return squared_l2(a, b);
    }
    throw std::invalid_argument("unknown metric");
}

void normalize_if_needed(Metric metric, std::vector<float>& vector) {
    if (metric != Metric::Cosine) {
        return;
    }

    float norm = 0.0F;
    for (float value : vector) {
        norm += value * value;
    }
    norm = std::sqrt(norm);
    if (norm == 0.0F) {
        throw std::invalid_argument("cosine vectors must not be zero vectors");
    }
    for (float& value : vector) {
        value /= norm;
    }
}

void validate_dimension(std::size_t expected, const std::vector<float>& vector) {
    if (expected == 0) {
        throw std::invalid_argument("collection dimension must be greater than zero");
    }
    if (vector.size() != expected) {
        throw std::invalid_argument("vector dimension does not match collection dimension");
    }
    if (!std::all_of(vector.begin(), vector.end(), [](float value) { return std::isfinite(value); })) {
        throw std::invalid_argument("vector contains non-finite values");
    }
}

std::string to_string(Metric metric) {
    switch (metric) {
        case Metric::Cosine:
            return "cosine";
        case Metric::L2:
            return "l2";
        case Metric::InnerProduct:
            return "inner_product";
    }
    throw std::invalid_argument("unknown metric");
}

std::string to_string(IndexKind kind) {
    switch (kind) {
        case IndexKind::Flat:
            return "flat";
        case IndexKind::Hnsw:
            return "hnsw";
    }
    throw std::invalid_argument("unknown index kind");
}

Metric metric_from_string(const std::string& value) {
    if (value == "cosine") {
        return Metric::Cosine;
    }
    if (value == "l2") {
        return Metric::L2;
    }
    if (value == "inner_product") {
        return Metric::InnerProduct;
    }
    throw std::invalid_argument("unknown metric: " + value);
}

IndexKind index_kind_from_string(const std::string& value) {
    if (value == "flat") {
        return IndexKind::Flat;
    }
    if (value == "hnsw") {
        return IndexKind::Hnsw;
    }
    throw std::invalid_argument("unknown index kind: " + value);
}

}  // namespace vectdb

