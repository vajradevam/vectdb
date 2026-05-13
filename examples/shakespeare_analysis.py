#!/usr/bin/env python3
"""
Advanced Shakespeare analysis with vectdb.

Demonstrates:
  - Hard negative mining for RAG training data
  - Passage deduplication
  - VectorDatabase persistence and reload
  - Multi-metric comparison (Cosine vs L2 vs InnerProduct)
  - Theme-based collection creation
"""

import sys, os, math, textwrap, random
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'build', 'python'))
import vectdb
from shakespeare_passages import SHAKESPEARE_PASSAGES

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


def embed_passages(passages, max_features=256):
    texts = [p["text"] for p in passages]
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english", sublinear_tf=True)
    tfidf = vectorizer.fit_transform(texts)
    vectors = tfidf.toarray()
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms
    return vectors, vectorizer


def index_passages(passages, vectors, name="shakespeare", metric=vectdb.Metric.Cosine, kind=vectdb.IndexKind.Flat):
    coll = vectdb.Collection(vectdb.CollectionConfig(name=name, dimension=vectors.shape[1], metric=metric, index_kind=kind))
    for i, (p, vec) in enumerate(zip(passages, vectors)):
        metadata = {
            "play": p["play"],
            "act": str(p["act"]),
            "scene": str(p["scene"]),
            "speaker": p["speaker"],
            "themes": ",".join(p["themes"]),
        }
        coll.upsert(vectdb.Document(p["id"], vec.tolist(), metadata, p["text"]))
    return coll


def demo_hard_negative_mining():
    """Simulate hard negative mining for RAG training data."""
    print("=" * 60)
    print("HARD NEGATIVE MINING FOR RAG TRAINING")
    print("=" * 60)

    passages = SHAKESPEARE_PASSAGES
    vectors, vectorizer = embed_passages(passages)
    coll = index_passages(passages, vectors, "rag-corpus", vectdb.Metric.Cosine, vectdb.IndexKind.Hnsw)

    queries = [
        ("death and mortality", "Prepare a passage about life's fleeting nature for a training batch"),
        ("love across boundaries", "Find examples of star-crossed or forbidden love"),
        ("ambition and its cost", "Retrieve passages about the hunger for power"),
    ]

    for query_text, desc in queries:
        query_vec = vectorizer.transform([query_text]).toarray()[0]
        n = np.linalg.norm(query_vec)
        if n > 0:
            query_vec = query_vec / n

        sq = vectdb.SearchQuery()
        sq.vector = query_vec.tolist()
        sq.k = 6
        sq.filter = {}

        results = coll.search(sq)

        print(f"\n  Query: {desc}")
        print(f"  Top-6 results (top-3 = positives, bottom-3 = hard negatives):")
        for i, r in enumerate(results):
            tag = "POSITIVE      " if i < 3 else "HARD NEGATIVE"
            loc = f"{r.metadata['play']} {r.metadata['act']}.{r.metadata['scene']}" if r.metadata['act'] != '0' else r.metadata['play']
            print(f"  [{i+1}] {tag} | {r.id} score={r.score:.4f} | {loc}")
            excerpt = textwrap.shorten(r.text, width=80, placeholder="...")
            print(f"       {excerpt}")

    print()


def demo_deduplication():
    """Find and flag near-duplicate passages within the corpus."""
    print("=" * 60)
    print("NEAR-DUPLICATE DETECTION WITHIN THE CORPUS")
    print("=" * 60)

    passages = SHAKESPEARE_PASSAGES
    vectors, vectorizer = embed_passages(passages)
    coll = index_passages(passages, vectors, "dedup", vectdb.Metric.Cosine, vectdb.IndexKind.Flat)

    threshold = 0.70
    dups_found = 0
    examined = set()

    print(f"\n  Similarity threshold: {threshold}")
    for i, p in enumerate(passages):
        sq = vectdb.SearchQuery()
        sq.vector = vectors[i].tolist()
        sq.k = 5
        results = coll.search(sq)

        for r in results:
            if r.id == p["id"] or r.id in examined:
                continue
            if r.score >= threshold:
                pair = tuple(sorted([p["id"], r.id]))
                if pair not in examined:
                    print(f"\n  {p['id']} <-> {r.id}  score={r.score:.4f}")
                    print(f"    A: {textwrap.shorten(p['text'], width=72, placeholder='...')}")
                    print(f"    B: {textwrap.shorten(r.text, width=72, placeholder='...')}")
                    examined.add(pair)
                    dups_found += 1

    print(f"\n  Found {dups_found} near-duplicate pairs above {threshold}")
    print()


def demo_persistence_workflow():
    """Save a VectorDatabase to disk and reload it across sessions."""
    print("=" * 60)
    print("PERSISTENCE WORKFLOW — save & reload")
    print("=" * 60)

    save_dir = "/tmp/vectdb_shakespeare"

    import shutil
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)

    passages = SHAKESPEARE_PASSAGES
    vectors, vectorizer = embed_passages(passages)

    # Session 1: create collections, index, save
    print("\n  Session 1: Creating and indexing...")
    db = vectdb.VectorDatabase()
    db.create_collection(vectdb.CollectionConfig(
        name="tragedies", dimension=vectors.shape[1],
        metric=vectdb.Metric.Cosine, index_kind=vectdb.IndexKind.Flat,
    ))
    db.create_collection(vectdb.CollectionConfig(
        name="comedies", dimension=vectors.shape[1],
        metric=vectdb.Metric.Cosine, index_kind=vectdb.IndexKind.Hnsw,
    ))
    db.create_collection(vectdb.CollectionConfig(
        name="histories", dimension=vectors.shape[1],
        metric=vectdb.Metric.L2, index_kind=vectdb.IndexKind.Flat,
    ))

    for p, vec in zip(passages, vectors):
        meta = {"play": p["play"], "speaker": p["speaker"], "themes": ",".join(p["themes"])}

        if p["play"] in ("Hamlet", "Macbeth", "Romeo and Juliet", "King Lear", "Othello"):
            target = "tragedies"
        elif p["play"] in ("Henry V", "Richard III", "Julius Caesar"):
            target = "histories"
        else:
            target = "comedies"

        db.collection(target).upsert(vectdb.Document(p["id"], vec.tolist(), meta, p["text"]))

    db.save(save_dir)
    for name in db.list_collections():
        print(f"    Saved '{name}': {db.collection(name).stats().size} passages")

    # Session 2: reload and search
    print("\n  Session 2: Reloading from disk...")
    db2 = vectdb.VectorDatabase()
    db2.load(save_dir)
    for name in db2.list_collections():
        print(f"    Loaded '{name}': {db2.collection(name).stats().size} passages")

    # Search across reloaded collections
    sq = vectdb.SearchQuery()
    sq.vector = vectors[0].tolist()
    sq.k = 3

    for name in db2.list_collections():
        results = db2.collection(name).search(sq)
        print(f"\n    Searching '{name}' with passage '{passages[0]['id']}' as query:")
        for r in results:
            print(f"      {r.id} score={r.score:.4f}")

    shutil.rmtree(save_dir)
    print()


def demo_multi_metric():
    """Compare search results across Cosine, L2, and InnerProduct."""
    print("=" * 60)
    print("MULTI-METRIC COMPARISON")
    print("=" * 60)

    passages = SHAKESPEARE_PASSAGES
    vectors, vectorizer = embed_passages(passages)

    metrics = [
        ("Cosine (normalized dot)", vectdb.Metric.Cosine),
        ("L2 (negative distance)", vectdb.Metric.L2),
        ("InnerProduct (raw dot)", vectdb.Metric.InnerProduct),
    ]

    collections = {}
    for name, metric in metrics:
        collections[name] = index_passages(passages, vectors, name, metric, vectdb.IndexKind.Flat)

    query = "suffering and death in tragedy"
    query_vec = vectorizer.transform([query]).toarray()[0]
    n = np.linalg.norm(query_vec)
    if n > 0:
        query_vec = query_vec / n

    print(f"\n  Query: \"{query}\"\n")
    for metric_name, _ in metrics:
        sq = vectdb.SearchQuery()
        sq.vector = query_vec.tolist()
        sq.k = 5
        results = collections[metric_name].search(sq)
        print(f"  [{metric_name}]")
        for r in results:
            loc = f"{r.metadata['play']} {r.metadata['act']}.{r.metadata['scene']}" if r.metadata['act'] != '0' else r.metadata['play']
            print(f"    {r.id:20s} score={r.score:8.4f}  ({loc})")
        print()


def demo_theme_collections():
    """Create theme-specific collections for targeted retrieval."""
    print("=" * 60)
    print("THEME-SPECIFIC COLLECTIONS")
    print("=" * 60)

    passages = SHAKESPEARE_PASSAGES
    vectors, vectorizer = embed_passages(passages)

    theme_map = {
        "death-and-mortality": ["death", "mortality", "grief"],
        "love-and-romance": ["love", "romance", "beauty"],
        "power-and-ambition": ["ambition", "power", "kingship"],
        "madness-and-dreams": ["madness", "dreams", "hallucination"],
    }

    db = vectdb.VectorDatabase()
    theme_collections = {}

    for theme_name, keywords in theme_map.items():
        coll = db.create_collection(vectdb.CollectionConfig(
            name=theme_name, dimension=vectors.shape[1],
            metric=vectdb.Metric.Cosine, index_kind=vectdb.IndexKind.Flat,
        ))
        theme_collections[theme_name] = coll

    for p, vec in zip(passages, vectors):
        meta = {"play": p["play"], "speaker": p["speaker"], "themes": ",".join(p["themes"])}
        doc = vectdb.Document(p["id"], vec.tolist(), meta, p["text"])

        for theme_name, keywords in theme_map.items():
            if any(k in p["themes"] for k in keywords):
                theme_collections[theme_name].upsert(doc)

    for theme_name, coll in theme_collections.items():
        keywords = ", ".join(theme_map[theme_name])
        print(f"\n  [{theme_name}]  ({coll.stats().size} passages, keywords: {keywords})")
        sq = vectdb.SearchQuery()
        sq.vector = vectors[0].tolist()
        sq.k = 5
        for r in coll.search(sq):
            print(f"    {r.id:20s} score={r.score:.4f}")

    # Cross-theme query
    print(f"\n  Cross-theme query: \"betrayal and conspiracy\"")
    query_vec = vectorizer.transform(["betrayal and conspiracy"]).toarray()[0]
    n = np.linalg.norm(query_vec)
    if n > 0:
        query_vec = query_vec / n
    dim = vectors.shape[1]
    if np.all(query_vec == 0):
        query_vec = np.full(dim, 1.0 / np.sqrt(dim))

    for theme_name, coll in theme_collections.items():
        sq = vectdb.SearchQuery()
        sq.vector = query_vec.tolist()
        sq.k = 2
        results = coll.search(sq)
        if results:
            print(f"    [{theme_name}] best: {results[0].id} ({results[0].score:.4f})")
        else:
            print(f"    [{theme_name}] no results")
    print()


def main():
    demo_hard_negative_mining()
    demo_deduplication()
    demo_persistence_workflow()
    demo_multi_metric()
    demo_theme_collections()

    print("=" * 60)
    print("All Shakespeare analysis demos completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
