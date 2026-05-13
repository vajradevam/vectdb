#include "persistence.hpp"

#include "index_factory.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace vectdb {
namespace {

constexpr std::uint32_t kMagic = 0x56444231;  // VDB1
constexpr std::uint32_t kVersion = 1;

template <typename T>
void write_pod(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!out) {
        throw std::runtime_error("failed to write collection file");
    }
}

template <typename T>
T read_pod(std::istream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        throw std::runtime_error("failed to read collection file");
    }
    return value;
}

void write_string(std::ostream& out, const std::string& value) {
    write_pod<std::uint64_t>(out, value.size());
    out.write(value.data(), static_cast<std::streamsize>(value.size()));
    if (!out) {
        throw std::runtime_error("failed to write string");
    }
}

std::string read_string(std::istream& in) {
    const auto size = read_pod<std::uint64_t>(in);
    std::string value(size, '\0');
    in.read(value.data(), static_cast<std::streamsize>(size));
    if (!in) {
        throw std::runtime_error("failed to read string");
    }
    return value;
}

void write_metadata(std::ostream& out, const Metadata& metadata) {
    write_pod<std::uint64_t>(out, metadata.size());
    for (const auto& item : metadata) {
        write_string(out, item.first);
        write_string(out, item.second);
    }
}

Metadata read_metadata(std::istream& in) {
    const auto size = read_pod<std::uint64_t>(in);
    Metadata metadata;
    for (std::uint64_t i = 0; i < size; ++i) {
        const auto key = read_string(in);
        const auto value = read_string(in);
        metadata.emplace(key, value);
    }
    return metadata;
}

}  // namespace

void Persistence::save_collection(const Collection& collection, const std::string& path) {
    std::shared_lock lock(collection.mutex_);
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to open collection file for writing: " + path);
    }

    write_pod(out, kMagic);
    write_pod(out, kVersion);
    write_string(out, collection.config_.name);
    write_pod<std::uint64_t>(out, collection.config_.dimension);
    write_string(out, to_string(collection.config_.metric));
    write_string(out, to_string(collection.config_.index_kind));
    write_pod<std::uint64_t>(out, collection.config_.hnsw_m);
    write_pod<std::uint64_t>(out, collection.config_.hnsw_ef_construction);
    write_pod<std::uint64_t>(out, collection.config_.hnsw_ef_search);

    std::uint64_t live_count = 0;
    for (bool alive : collection.alive_) {
        if (alive) {
            ++live_count;
        }
    }
    write_pod(out, live_count);

    for (std::size_t i = 0; i < collection.documents_.size(); ++i) {
        if (!collection.alive_.at(i)) {
            continue;
        }
        const auto& document = collection.documents_.at(i);
        write_string(out, document.id);
        write_pod<std::uint64_t>(out, document.vector.size());
        for (float value : document.vector) {
            write_pod(out, value);
        }
        write_metadata(out, document.metadata);
        write_string(out, document.text);
    }
}

Collection Persistence::load_collection(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open collection file for reading: " + path);
    }

    if (read_pod<std::uint32_t>(in) != kMagic) {
        throw std::runtime_error("not a vectdb collection file: " + path);
    }
    if (read_pod<std::uint32_t>(in) != kVersion) {
        throw std::runtime_error("unsupported vectdb collection file version");
    }

    CollectionConfig config;
    config.name = read_string(in);
    config.dimension = read_pod<std::uint64_t>(in);
    config.metric = metric_from_string(read_string(in));
    config.index_kind = index_kind_from_string(read_string(in));
    config.hnsw_m = read_pod<std::uint64_t>(in);
    config.hnsw_ef_construction = read_pod<std::uint64_t>(in);
    config.hnsw_ef_search = read_pod<std::uint64_t>(in);

    Collection collection(config);
    const auto live_count = read_pod<std::uint64_t>(in);
    std::vector<Document> documents;
    documents.reserve(live_count);
    for (std::uint64_t i = 0; i < live_count; ++i) {
        Document document;
        document.id = read_string(in);
        const auto dimension = read_pod<std::uint64_t>(in);
        document.vector.resize(dimension);
        for (float& value : document.vector) {
            value = read_pod<float>(in);
        }
        document.metadata = read_metadata(in);
        document.text = read_string(in);
        documents.push_back(std::move(document));
    }
    collection.upsert_batch(documents);
    return collection;
}

}  // namespace vectdb
