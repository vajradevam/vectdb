#!/usr/bin/env python3
"""Python demo using vectdb bindings."""

import sys
import os
import math
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'build', 'python'))
import vectdb


def demo_basic_usage():
    """Basic search with metadata filtering."""
    print("=== Basic Usage ===")
    db = vectdb.VectorDatabase()
    coll = db.create_collection(vectdb.CollectionConfig(
        name="docs",
        dimension=4,
        metric=vectdb.Metric.Cosine,
        index_kind=vectdb.IndexKind.Flat,
    ))

    coll.upsert_batch([
        vectdb.Document("x", [10, 0, 0, 0], {"split": "train"}, "x text"),
        vectdb.Document("y", [0, 2, 0, 0], {"split": "eval"}, "y text"),
        vectdb.Document("near", [3, 1, 0, 0], {"split": "train"}, "near text"),
    ])

    query = vectdb.SearchQuery()
    query.vector = [1.0, 0.0, 0.0, 0.0]
    query.k = 2
    query.filter = {"split": "train"}

    results = coll.search(query)
    for r in results:
        print(f"  {r.id} score={r.score:.4f} text={r.text}")

    stats = coll.stats()
    print(f"  Collection size: {stats.size}")
    print()


def demo_hnsw_search():
    """HNSW approximate search."""
    print("=== HNSW Search ===")
    db = vectdb.VectorDatabase()
    config = vectdb.CollectionConfig(
        name="hnsw_docs",
        dimension=8,
        metric=vectdb.Metric.Cosine,
        index_kind=vectdb.IndexKind.Hnsw,
        hnsw_m=8,
        hnsw_ef_construction=64,
        hnsw_ef_search=64,
    )
    coll = db.create_collection(config)

    docs = []
    for i in range(50):
        vec = [0.0] * 8
        vec[i % 8] = 1.0
        docs.append(vectdb.Document(f"doc-{i}", vec, {}, ""))
    coll.upsert_batch(docs)

    query = vectdb.SearchQuery()
    query.vector = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    query.k = 3
    query.ef_search = 128

    results = coll.search(query)
    for r in results:
        print(f"  {r.id} score={r.score:.4f}")
    print()


def demo_l2_search():
    """L2 distance search."""
    print("=== L2 Search ===")
    coll = vectdb.Collection(vectdb.CollectionConfig(
        name="l2_docs",
        dimension=2,
        metric=vectdb.Metric.L2,
        index_kind=vectdb.IndexKind.Flat,
    ))

    coll.upsert_batch([
        vectdb.Document("far", [10, 10], {}, "far"),
        vectdb.Document("near", [3, 3], {}, "near"),
        vectdb.Document("exact", [2, 3], {}, "exact"),
    ])

    query = vectdb.SearchQuery()
    query.vector = [2.0, 3.0]
    query.k = 3

    results = coll.search(query)
    for r in results:
        print(f"  {r.id} score={r.score:.4f} text={r.text}")
    print()


def demo_persistence():
    """Save and load a collection."""
    print("=== Persistence ===")
    path = "/tmp/vectdb_python_demo.vdb"
    if os.path.exists(path):
        os.remove(path)

    coll = vectdb.Collection(vectdb.CollectionConfig(
        name="persisted",
        dimension=3,
        metric=vectdb.Metric.InnerProduct,
        index_kind=vectdb.IndexKind.Flat,
    ))
    coll.upsert_batch([
        vectdb.Document("a", [1, 0, 0], {"source": "train"}, "text a"),
        vectdb.Document("b", [0, 1, 0], {"source": "eval"}, "text b"),
    ])
    coll.save(path)
    print(f"  Saved {coll.stats().size} docs")

    loaded = vectdb.Collection.load(path)
    print(f"  Loaded: {loaded.config().name} size={loaded.stats().size}")

    doc = loaded.get("a")
    print(f"  Got doc 'a': text={doc.text} metadata={dict(doc.metadata)}")

    os.remove(path)
    print()


def demo_database_management():
    """VectorDatabase with multiple collections."""
    print("=== Database Management ===")
    db = vectdb.VectorDatabase()
    db.create_collection(vectdb.CollectionConfig("alpha", 2, vectdb.Metric.Cosine, vectdb.IndexKind.Flat))
    db.create_collection(vectdb.CollectionConfig("beta", 4, vectdb.Metric.L2, vectdb.IndexKind.Hnsw))

    print(f"  Collections: {db.list_collections()}")
    print(f"  Has alpha: {db.has_collection('alpha')}")
    print(f"  Has gamma: {db.has_collection('gamma')}")

    db.drop_collection("beta")
    print(f"  After drop: {db.list_collections()}")
    print()


def demo_string_helpers():
    """String conversion utilities."""
    print("=== String Helpers ===")
    print(f"  Cosine -> {vectdb.metric_to_string(vectdb.Metric.Cosine)}")
    print(f"  HNSW -> {vectdb.index_kind_to_string(vectdb.IndexKind.Hnsw)}")
    print(f"  'l2' -> {vectdb.metric_from_string('l2')}")
    print()


if __name__ == "__main__":
    demo_basic_usage()
    demo_hnsw_search()
    demo_l2_search()
    demo_persistence()
    demo_database_management()
    demo_string_helpers()
    print("All demos completed successfully.")
