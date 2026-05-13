#!/usr/bin/env python3
"""Hard negative mining and deduplication using vectdb from Python."""

import sys
import os
import math
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'build', 'python'))
import vectdb


def random_vector(dim, rng):
    vec = [rng.gauss(0, 1) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def hard_negative_mining():
    """Simulate hard negative mining for LLM training."""
    print("=== Hard Negative Mining ===")

    rng = random.Random(42)
    dim = 64

    corpus = vectdb.Collection(vectdb.CollectionConfig(
        name="corpus",
        dimension=dim,
        metric=vectdb.Metric.Cosine,
        index_kind=vectdb.IndexKind.Hnsw,
        hnsw_m=16,
        hnsw_ef_construction=128,
        hnsw_ef_search=128,
    ))

    docs = []
    for i in range(200):
        vec = random_vector(dim, rng)
        docs.append(vectdb.Document(
            f"doc-{i}", vec,
            {"source": "wiki" if i < 150 else "books"},
            f"Document {i} content text here."
        ))
    corpus.upsert_batch(docs)
    print(f"  Indexed {corpus.stats().size} documents\n")

    for q in range(3):
        query_vec = random_vector(dim, rng)
        query = vectdb.SearchQuery()
        query.vector = query_vec
        query.k = 10
        query.ef_search = 128

        results = corpus.search(query)
        print(f"  Query {q+1} top-10:")
        for i, r in enumerate(results):
            print(f"    {i+1}. {r.id} score={r.score:.4f}")
        print()


def deduplication():
    """Find near-duplicate documents."""
    print("=== Deduplication ===")

    rng = random.Random(42)
    dim = 32
    threshold = 0.85

    coll = vectdb.Collection(vectdb.CollectionConfig(
        name="docs",
        dimension=dim,
        metric=vectdb.Metric.Cosine,
        index_kind=vectdb.IndexKind.Flat,
    ))

    docs = []
    for i in range(50):
        vec = random_vector(dim, rng)
        docs.append(vectdb.Document(f"orig-{i}", vec, {}, f"Original {i}"))

    for i in range(20):
        base = docs[i % 50].vector[:]
        for j in range(len(base)):
            base[j] += (i % 3) * 0.02
        norm = math.sqrt(sum(v * v for v in base))
        base = [v / norm for v in base]
        docs.append(vectdb.Document(f"dup-{i}", base, {}, f"Near-dup of orig-{i % 50}"))

    coll.upsert_batch(docs)
    print(f"  Indexed {coll.stats().size} documents\n")

    print(f"  Near-duplicates (score >= {threshold}):")
    count = 0
    for i in range(len(docs)):
        query = vectdb.SearchQuery()
        query.vector = docs[i].vector
        query.k = 5
        results = coll.search(query)

        for j in range(1, len(results)):
            if results[j].score >= threshold:
                print(f"    {docs[i].id} ~ {results[j].id} score={results[j].score:.4f}")
                count += 1

    print(f"  Found {count} pairs\n")


if __name__ == "__main__":
    hard_negative_mining()
    deduplication()
    print("Python demos completed successfully.")
