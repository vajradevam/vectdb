#!/usr/bin/env python3
"""
Shakespeare Semantic Search with vectdb.

Indexes real Shakespeare passages by TF-IDF embedding, then demonstrates:
  - Full-text semantic search
  - Metadata-filtered search (by play, speaker, theme)
  - Similar passage discovery
  - Cross-play similarity analysis
"""

import sys, os, math, json, textwrap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'build', 'python'))
import vectdb
from shakespeare_passages import SHAKESPEARE_PASSAGES

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


def embed_passages(passages):
    """Convert passage texts into normalized TF-IDF vectors."""
    texts = [p["text"] for p in passages]
    vectorizer = TfidfVectorizer(
        max_features=256,
        stop_words="english",
        sublinear_tf=True,
    )
    tfidf = vectorizer.fit_transform(texts)
    vectors = tfidf.toarray()
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms
    return vectors, vectorizer


def index_passages(passages, vectors):
    """Index passages into a vectdb collection."""
    db = vectdb.VectorDatabase()
    coll = db.create_collection(vectdb.CollectionConfig(
        name="shakespeare",
        dimension=vectors.shape[1],
        metric=vectdb.Metric.Cosine,
        index_kind=vectdb.IndexKind.Flat,
    ))

    docs = []
    for i, (p, vec) in enumerate(zip(passages, vectors)):
        metadata = {
            "play": p["play"],
            "act": str(p["act"]),
            "scene": str(p["scene"]),
            "speaker": p["speaker"],
            "themes": ",".join(p["themes"]),
        }
        docs.append(vectdb.Document(p["id"], vec.tolist(), metadata, p["text"]))

    coll.upsert_batch(docs)
    print(f"  Indexed {coll.stats().size} passages from {len(set(p['play'] for p in passages))} plays")
    return db, coll


def vectorize(vectorizer, text, fallback_dim=None):
    """Convert text to a normalized vector; fallback to uniform if empty."""
    if not text.strip():
        if fallback_dim:
            return np.full(fallback_dim, 1.0 / np.sqrt(fallback_dim))
        return None
    vec = vectorizer.transform([text]).toarray()[0]
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    if np.all(vec == 0) and fallback_dim:
        vec = np.full(fallback_dim, 1.0 / np.sqrt(fallback_dim))
    return vec


def search_passages(coll, vectorizer, query_text, k=5, filter_metadata=None):
    """Search passages by semantic query text."""
    vec = vectorize(vectorizer, query_text, fallback_dim=coll.config().dimension)
    if vec is None:
        return []

    sq = vectdb.SearchQuery()
    sq.vector = vec.tolist()
    sq.k = k
    if filter_metadata:
        sq.filter = filter_metadata

    return coll.search(sq)


def print_results(results, query_desc="", max_width=72):
    """Pretty-print search results."""
    if query_desc:
        print(f"\n  Query: {query_desc}")
    if not results:
        print("  No results.")
        return
    for i, r in enumerate(results):
        themes = r.metadata.get("themes", "")
        loc = f"{r.metadata['play']}"
        if r.metadata["act"] != "0":
            loc += f" {r.metadata['act']}.{r.metadata['scene']}"
        print(f"  [{i+1}] {r.id}  score={r.score:.4f}  ({loc})")
        print(f"       Speaker: {r.metadata['speaker']}  Themes: {themes}")
        excerpt = textwrap.shorten(r.text, width=max_width, placeholder="...")
        for line in textwrap.wrap(excerpt, width=max_width, initial_indent="       ", subsequent_indent="       "):
            print(line)
        print()


def demo_semantic_search(coll, vectorizer):
    """Find passages by meaning, not keywords."""
    print("=" * 60)
    print("SEMANTIC SEARCH — find passages by meaning")
    print("=" * 60)

    queries = [
        "What is the meaning of life and death?",
        "Love and romance across boundaries",
        "Ambition and the pursuit of power",
        "The pain of betrayal and jealousy",
        "War and brotherhood in battle",
        "Dreams and the nature of reality",
        "Justice, mercy, and what we owe each other",
    ]

    for q in queries:
        results = search_passages(coll, vectorizer, q, k=3)
        print_results(results, q)


def demo_filtered_search(coll, vectorizer):
    """Search within specific plays or by speaker."""
    print("=" * 60)
    print("FILTERED SEARCH — search within specific plays")
    print("=" * 60)

    pairs = [
        ("mortality and death", {"play": "Hamlet"}),
        ("ambition and power", {"play": "Macbeth"}),
        ("love and beauty", {"play": "Romeo and Juliet"}),
        ("justice and mercy", {"play": "The Merchant of Venice"}),
        ("fate and destiny", {"play": "Julius Caesar"}),
    ]

    for query_text, filt in pairs:
        results = search_passages(coll, vectorizer, query_text, k=2, filter_metadata=filt)
        print_results(results, f'{query_text}  [filter: {filt["play"]}]')


def demo_find_similar(coll, vectorizer, passage_id="hamlet-3-1"):
    """Given a known passage, find the most similar others."""
    print("=" * 60)
    print(f"SIMILAR PASSAGES — what's closest to '{passage_id}'?")
    print("=" * 60)

    doc = coll.get(passage_id)
    if not doc:
        print(f"  Passage '{passage_id}' not found.")
        return

    print(f"\n  Source passage: {passage_id}")
    print(f"  {textwrap.shorten(doc.text, width=72, placeholder='...')}\n")

    sq = vectdb.SearchQuery()
    sq.vector = doc.vector
    sq.k = 5
    sq.filter = {}
    results = coll.search(sq)

    print(f"  Top 5 most similar passages (excluding self):")
    count = 0
    for r in results:
        if r.id == passage_id:
            continue
        count += 1
        if count > 4:
            break
        themes = r.metadata.get("themes", "")
        loc = f"{r.metadata['play']} {r.metadata['act']}.{r.metadata['scene']}"
        print(f"  [{count}] {r.id}  score={r.score:.4f}  ({loc})")
        print(f"       Speaker: {r.metadata['speaker']}  Themes: {themes}")
        excerpt = textwrap.shorten(r.text, width=72, placeholder="...")
        print(f"       {excerpt}")
        print()


def demo_speaker_search(coll, vectorizer):
    """Find passages spoken by specific characters across plays."""
    print("=" * 60)
    print("SPEAKER SEARCH — find all passages by a character")
    print("=" * 60)

    speakers = ["Hamlet", "Lear", "Henry", "Richard", "Romeo", "Portia"]
    for speaker in speakers:
        results = search_passages(coll, vectorizer, speaker, k=10, filter_metadata={"speaker": speaker})
        count = len(results)
        if count > 0:
            passages_str = ", ".join(r.id for r in results)
            print(f"  {speaker}: {count} passage(s) — {passages_str}")
    print()


def demo_theme_play_matrix(coll, vectorizer):
    """Build a passage-level similarity matrix between two plays."""
    print("=" * 60)
    print("CROSS-PLAY ANALYSIS — thematic similarity between plays")
    print("=" * 60)

    play_pairs = [
        ("Hamlet", "Macbeth"),         # tragedy x tragedy
        ("Romeo and Juliet", "A Midsummer Night's Dream"),  # romance x comedy
        ("Julius Caesar", "Henry V"),  # political x war
        ("The Tempest", "A Midsummer Night's Dream"),  # magical x magical
    ]

    for play_a, play_b in play_pairs:
        results_a = search_passages(coll, vectorizer, play_a, k=50, filter_metadata={"play": play_a})
        results_b = search_passages(coll, vectorizer, play_b, k=50, filter_metadata={"play": play_b})
        ids_a = {r.id for r in results_a}
        ids_b = {r.id for r in results_b}

        cross_scores = []
        for ra in results_a:
            doc_a = coll.get(ra.id)
            if not doc_a or not doc_a.vector or all(v == 0 for v in doc_a.vector):
                continue
            sq = vectdb.SearchQuery()
            sq.vector = doc_a.vector
            sq.k = 5
            sq.filter = {"play": play_b}
            cross = coll.search(sq)
            for r in cross:
                cross_scores.append((ra.id, r.id, r.score))

        cross_scores.sort(key=lambda x: -x[2])
        print(f"\n  {play_a}  <->  {play_b}")
        print(f"  Most cross-similar passages:")
        for src, tgt, score in cross_scores[:3]:
            print(f"    {src} ~ {tgt}  score={score:.4f}")


def main():
    print("=" * 60)
    print("vectdb  x  Shakespeare")
    print("=" * 60)

    passages = SHAKESPEARE_PASSAGES
    print(f"\n  Loading {len(passages)} passages...")

    vectors, vectorizer = embed_passages(passages)
    print(f"  Embeddings: {vectors.shape[1]} TF-IDF dimensions\n")

    db, coll = index_passages(passages, vectors)

    demo_semantic_search(coll, vectorizer)
    demo_filtered_search(coll, vectorizer)
    demo_find_similar(coll, vectorizer, "hamlet-3-1")
    demo_find_similar(coll, vectorizer, "sonnet-18")
    demo_speaker_search(coll, vectorizer)
    demo_theme_play_matrix(coll, vectorizer)

    print("=" * 60)
    print("Done. Shakespeare indexed and searchable in vectdb.")
    print("=" * 60)


if __name__ == "__main__":
    main()
