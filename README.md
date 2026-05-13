# vectdb

`vectdb` is an embeddable C++17 vector database for local retrieval, data curation, and embedding lookup inside LLM training and evaluation pipelines.

It provides:

- Flat exact search and HNSW approximate nearest-neighbor search.
- Cosine, L2, and inner-product scoring.
- Batch upsert, delete, lookup, metadata equality filters, and top-k search.
- Binary collection persistence for training checkpoints and reproducible jobs.
- A dependency-light CMake build suitable for embedding into data loaders, offline index builders, and evaluation tools.
- **Python bindings** via pybind11 for use from Python.
- **Thread-safe** at the collection API boundary (concurrent readers while collection is stable; writes acquire exclusive access).

## Build

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

This builds:
- `libvectdb.a` — the C++ static library
- `vectdb_tests` — test suite (71 tests)
- `vectdb_demo`, `vectdb_hard_negative_mining`, `vectdb_deduplication`, `vectdb_multi_collection` — C++ examples
- `build/python/vectdb*.so` — Python module

## C++ Examples

```bash
build/vectdb_demo                  # basic upsert/search/persistence
build/vectdb_hard_negative_mining  # hard negative mining for RAG training
build/vectdb_deduplication         # near-duplicate detection
build/vectdb_multi_collection      # multi-modal (text/image/audio) with persistence
```

## Python Usage

Requires Python 3.8+ with `numpy` and `scikit-learn`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

PYTHONPATH=build/python python3 examples/python_demo.py
PYTHONPATH=build/python python3 examples/shakespeare_search.py
PYTHONPATH=build/python python3 examples/shakespeare_analysis.py
```

### Python Quick Start

```python
import vectdb

db = vectdb.VectorDatabase()
coll = db.create_collection(vectdb.CollectionConfig(
    name="docs", dimension=4, metric=vectdb.Metric.Cosine, index_kind=vectdb.IndexKind.Flat,
))

coll.upsert_batch([
    vectdb.Document("x", [1, 0, 0, 0], {"split": "train"}, "x text"),
    vectdb.Document("y", [0, 1, 0, 0], {"split": "eval"}, "y text"),
])

query = vectdb.SearchQuery()
query.vector = [1.0, 0.0, 0.0, 0.0]
query.k = 2
results = coll.search(query)
for r in results:
    print(r.id, r.score, r.text)
```

## Shakespeare Demo

The `examples/` directory includes a fully annotated Shakespeare passage collection (46 passages from 15 plays) with TF-IDF embeddings:

```bash
PYTHONPATH=build/python python3 examples/shakespeare_search.py
```

This demonstrates:
- **Semantic search** — find passages by meaning across the Shakespeare canon
- **Filtered search** — narrow by play, speaker, or theme
- **Similar passage discovery** — given "To be or not to be", find the closest passages
- **Cross-play analysis** — which plays are thematically similar
- **Speaker search** — all passages by a specific character

```bash
PYTHONPATH=build/python python3 examples/shakespeare_analysis.py
```

Demonstrates:
- **Hard negative mining** — split search results into positives vs hard negatives for RAG training
- **Deduplication** — find near-duplicate passages
- **Persistence workflow** — save/load across sessions
- **Multi-metric comparison** — Cosine vs L2 vs InnerProduct
- **Theme-specific collections** — targeted retrieval by theme

## Pipeline Usage

Use `upsert_batch` from an embedding generation job to build an index incrementally, then call `save` at stage boundaries. Downstream data selection, hard-negative mining, deduplication, or retrieval-augmented training jobs can load the collection and perform filtered nearest-neighbor lookups without a separate service.

## Tests

```bash
ctest --test-dir build --output-on-failure
```

Runs 71 tests covering all metrics, index kinds, edge cases, persistence, concurrency, and Python bindings.
