#include "vectdb/vector_database.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <string>
#include <vector>

namespace py = pybind11;
namespace vdb = vectdb;

PYBIND11_MODULE(vectdb, m) {
    m.doc() = "vectdb - C++17 vector database for LLM pipelines";

    py::enum_<vdb::Metric>(m, "Metric")
        .value("Cosine", vdb::Metric::Cosine)
        .value("L2", vdb::Metric::L2)
        .value("InnerProduct", vdb::Metric::InnerProduct)
        .export_values();

    py::enum_<vdb::IndexKind>(m, "IndexKind")
        .value("Flat", vdb::IndexKind::Flat)
        .value("Hnsw", vdb::IndexKind::Hnsw)
        .export_values();

    py::class_<vdb::CollectionConfig>(m, "CollectionConfig")
        .def(py::init<>())
        .def(py::init<std::string, std::size_t, vdb::Metric, vdb::IndexKind, std::size_t, std::size_t, std::size_t>(),
             py::arg("name") = "", py::arg("dimension") = 0, py::arg("metric") = vdb::Metric::Cosine,
             py::arg("index_kind") = vdb::IndexKind::Hnsw, py::arg("hnsw_m") = 16,
             py::arg("hnsw_ef_construction") = 128, py::arg("hnsw_ef_search") = 64)
        .def_readwrite("name", &vdb::CollectionConfig::name)
        .def_readwrite("dimension", &vdb::CollectionConfig::dimension)
        .def_readwrite("metric", &vdb::CollectionConfig::metric)
        .def_readwrite("index_kind", &vdb::CollectionConfig::index_kind)
        .def_readwrite("hnsw_m", &vdb::CollectionConfig::hnsw_m)
        .def_readwrite("hnsw_ef_construction", &vdb::CollectionConfig::hnsw_ef_construction)
        .def_readwrite("hnsw_ef_search", &vdb::CollectionConfig::hnsw_ef_search)
        .def("__repr__", [](const vdb::CollectionConfig& c) {
            return "<CollectionConfig '" + c.name + "' dim=" + std::to_string(c.dimension) + ">";
        });

    py::class_<vdb::Document>(m, "Document")
        .def(py::init<>())
        .def_readwrite("id", &vdb::Document::id)
        .def_readwrite("vector", &vdb::Document::vector)
        .def_readwrite("metadata", &vdb::Document::metadata)
        .def_readwrite("text", &vdb::Document::text)
        .def(py::init<std::string, std::vector<float>, vdb::Metadata, std::string>(),
             py::arg("id"), py::arg("vector"), py::arg("metadata"), py::arg("text"))
        .def("__repr__", [](const vdb::Document& d) {
            return "<Document '" + d.id + "' dim=" + std::to_string(d.vector.size()) + ">";
        });

    py::class_<vdb::SearchQuery>(m, "SearchQuery")
        .def(py::init<>())
        .def(py::init<std::vector<float>, std::size_t, vdb::Metadata, std::optional<std::size_t>>(),
             py::arg("vector"), py::arg("k") = 10, py::arg("filter") = vdb::Metadata{},
             py::arg("ef_search") = py::none())
        .def_readwrite("vector", &vdb::SearchQuery::vector)
        .def_readwrite("k", &vdb::SearchQuery::k)
        .def_readwrite("filter", &vdb::SearchQuery::filter)
        .def_property("ef_search",
            [](const vdb::SearchQuery& q) -> py::object {
                if (q.ef_search.has_value()) return py::int_(q.ef_search.value());
                return py::none();
            },
            [](vdb::SearchQuery& q, py::object val) {
                if (val.is_none()) q.ef_search.reset();
                else q.ef_search = val.cast<std::size_t>();
            });

    py::class_<vdb::SearchResult>(m, "SearchResult")
        .def_readonly("id", &vdb::SearchResult::id)
        .def_readonly("score", &vdb::SearchResult::score)
        .def_readonly("metadata", &vdb::SearchResult::metadata)
        .def_readonly("text", &vdb::SearchResult::text)
        .def("__repr__", [](const vdb::SearchResult& r) {
            return "<SearchResult '" + r.id + "' score=" + std::to_string(r.score) + ">";
        });

    py::class_<vdb::CollectionStats>(m, "CollectionStats")
        .def_readonly("name", &vdb::CollectionStats::name)
        .def_readonly("dimension", &vdb::CollectionStats::dimension)
        .def_readonly("size", &vdb::CollectionStats::size)
        .def_readonly("index_kind", &vdb::CollectionStats::index_kind)
        .def("__repr__", [](const vdb::CollectionStats& s) {
            return "<CollectionStats '" + s.name + "' size=" + std::to_string(s.size) + ">";
        });

    py::class_<vdb::Collection>(m, "Collection")
        .def(py::init<vdb::CollectionConfig>(), py::arg("config"))
        .def("config", &vdb::Collection::config, py::return_value_policy::reference)
        .def("stats", &vdb::Collection::stats)
        .def("upsert", &vdb::Collection::upsert, py::arg("document"))
        .def("upsert_batch", &vdb::Collection::upsert_batch, py::arg("documents"))
        .def("erase", &vdb::Collection::erase, py::arg("id"))
        .def("get", &vdb::Collection::get, py::arg("id"))
        .def("search", &vdb::Collection::search, py::arg("query"))
        .def("save", &vdb::Collection::save, py::arg("path"))
        .def_static("load", &vdb::Collection::load, py::arg("path"));

    py::class_<vdb::VectorDatabase>(m, "VectorDatabase")
        .def(py::init<>())
        .def("create_collection", &vdb::VectorDatabase::create_collection,
             py::arg("config"), py::return_value_policy::reference)
        .def("drop_collection", &vdb::VectorDatabase::drop_collection, py::arg("name"))
        .def("has_collection", &vdb::VectorDatabase::has_collection, py::arg("name"))
        .def("collection", py::overload_cast<const std::string&>(&vdb::VectorDatabase::collection),
             py::arg("name"), py::return_value_policy::reference)
        .def("list_collections", &vdb::VectorDatabase::list_collections)
        .def("save", &vdb::VectorDatabase::save, py::arg("directory"))
        .def("load", &vdb::VectorDatabase::load, py::arg("directory"));

    m.def("metric_to_string", py::overload_cast<vdb::Metric>(&vdb::to_string), py::arg("metric"));
    m.def("index_kind_to_string", py::overload_cast<vdb::IndexKind>(&vdb::to_string), py::arg("kind"));
    m.def("metric_from_string", &vdb::metric_from_string, py::arg("value"));
    m.def("index_kind_from_string", &vdb::index_kind_from_string, py::arg("value"));
}
