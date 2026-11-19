"""Experiment 3 - indexing methods: exact vs approximate nearest-neighbour search.

    python experiments/index_comparison.py                  # 100k synthetic vectors, d=384
    python experiments/index_comparison.py --quick          # 20k vectors (~1 min)
    python experiments/index_comparison.py --real minilm    # our own chunk embeddings

Indexes compared (FAISS implementations + ChromaDB, which is what our app uses):
  Flat      exact brute force - the ground truth (recall = 1.0 by definition)
  IVF-Flat  k-means partitions the space into `nlist` cells; search only `nprobe` cells
  IVF-PQ    IVF + product quantization: each vector stored as 48 one-byte codes (32x smaller)
  HNSW      multi-layer proximity graph; `efSearch` = candidate list size during search
  LSH       random hyperplane hashing -> binary codes compared with Hamming distance
  Chroma    ChromaDB's HNSW (hnswlib) with different `ef_search` values

Metrics: recall@10 (overlap with exact top-10), single-query latency (1 thread),
build time and index memory.

Why synthetic data? Our real corpus is only ~1-3k chunks - at that size every
index is instant and exact search is the right choice. ANN indexes only matter at
scale, so we also benchmark 100k vectors drawn from a clustered distribution
(clusters mimic how real embeddings group by topic). Use --real to run the same
benchmark on the real chunk embeddings.
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time

from common import embed_queries, results_dir, write_markdown_table  # noqa: I001 (also puts the project root on sys.path)

import faiss
import numpy as np
import pandas as pd

from src import plotting

THREADS = os.cpu_count() or 1


def synthetic(n: int, d: int, n_queries: int, n_clusters: int = 200, noise: float = 1.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, d)).astype(np.float32)
    labels = rng.integers(0, n_clusters, size=n + n_queries)
    x = centers[labels] + noise * rng.normal(size=(n + n_queries, d)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x[:n].astype(np.float32), x[n:].astype(np.float32)


def real_vectors(model_key: str, n_queries: int, seed: int = 0):
    from src.chunking import chunk_documents
    from src.embeddings import embed_texts, get_embeddings
    from src.evaluation import load_questions
    from src.loaders import load_documents

    chunks = chunk_documents(load_documents())
    emb = get_embeddings(model_key)
    x = embed_texts(emb, [c.page_content for c in chunks])
    rng = np.random.default_rng(seed)
    held_out = rng.choice(len(x), size=min(n_queries, len(x) // 10), replace=False)
    mask = np.ones(len(x), bool)
    mask[held_out] = False
    queries = np.vstack([x[held_out], embed_queries(emb, [q["question"] for q in load_questions()])])
    return x[mask], queries.astype(np.float32)


def recall_at_k(found: np.ndarray, truth: np.ndarray) -> float:
    k = truth.shape[1]
    return float(np.mean([len(set(f[f >= 0]) & set(t)) / k for f, t in zip(found, truth)]))


def single_query_search(index, queries: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """Search one query at a time on one thread - how a RAG app actually queries."""
    faiss.omp_set_num_threads(1)
    out = np.empty((len(queries), k), dtype=np.int64)
    t0 = time.perf_counter()
    for i in range(len(queries)):
        _, ids = index.search(queries[i:i + 1], k)
        out[i] = ids[0]
    ms = (time.perf_counter() - t0) * 1000 / len(queries)
    faiss.omp_set_num_threads(THREADS)
    return out, ms


def faiss_memory_mb(index) -> float:
    return len(faiss.serialize_index(index)) / 1e6


def run_faiss(x: np.ndarray, q: np.ndarray, k: int, truth: np.ndarray) -> list[dict]:
    n, d = x.shape
    rows = []

    def record(name, family, param, index, build_s):
        found, ms = single_query_search(index, q, k)
        rows.append({"index": name, "family": family, "param": param, "recall@10": round(recall_at_k(found, truth), 4),
                     "query_ms": round(ms, 4), "build_s": round(build_s, 2), "memory_mb": round(faiss_memory_mb(index), 1)})
        print(f"  {name:<14} {param:<16} recall@{k}={rows[-1]['recall@10']:.3f}  {ms:.3f} ms/query")

    # Flat (exact)
    t0 = time.perf_counter()
    flat = faiss.IndexFlatIP(d)
    flat.add(x)
    record("Flat (exact)", "Flat", "-", flat, time.perf_counter() - t0)

    # HNSW with two graph degrees
    for m in (16, 32):
        t0 = time.perf_counter()
        hnsw = faiss.IndexHNSWFlat(d, m, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = 200
        hnsw.add(x)
        build = time.perf_counter() - t0
        for ef in (16, 32, 64, 128, 256):
            hnsw.hnsw.efSearch = ef
            record(f"HNSW M={m}", f"HNSW M={m}", f"efSearch={ef}", hnsw, build)

    if n < 1000:
        print("  (fewer than 1000 vectors: IVF / PQ need more training data - skipped)")
        run_lsh(x, record)
        return rows

    # IVF-Flat and IVF-PQ share the coarse quantizer size (k-means wants >= ~39 points per cell)
    nlist = max(16, min(int(4 * np.sqrt(n)), n // 39))
    train = x[np.random.default_rng(1).choice(n, size=min(n, 60 * nlist), replace=False)]
    t0 = time.perf_counter()
    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.train(train)
    ivf.add(x)
    build = time.perf_counter() - t0
    for nprobe in (1, 4, 16, 64):
        ivf.nprobe = nprobe
        record("IVF-Flat", "IVF-Flat", f"nlist={nlist},nprobe={nprobe}", ivf, build)

    m_sub = next(m for m in (48, 32, 24, 16, 8, 4) if d % m == 0)
    t0 = time.perf_counter()
    ivfpq = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, nlist, m_sub, 8, faiss.METRIC_INNER_PRODUCT)
    ivfpq.train(train)
    ivfpq.add(x)
    build = time.perf_counter() - t0
    for nprobe in (1, 4, 16, 64):
        ivfpq.nprobe = nprobe
        record("IVF-PQ", "IVF-PQ", f"m={m_sub},nprobe={nprobe}", ivfpq, build)

    # PQ codes are lossy, so recall plateaus. Standard fix: fetch k*10 candidates with PQ,
    # then re-rank them with the exact (uncompressed) vectors.
    t0 = time.perf_counter()
    base = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, nlist, m_sub, 8, faiss.METRIC_INNER_PRODUCT)
    refine = faiss.IndexRefineFlat(base)          # wrap while empty; keeps full vectors for re-ranking
    refine.train(train)
    refine.add(x)
    refine.k_factor = 10
    build_refine = time.perf_counter() - t0
    for nprobe in (1, 4, 16, 64):
        base.nprobe = nprobe
        record("IVF-PQ+rerank", "IVF-PQ + re-rank", f"m={m_sub},nprobe={nprobe},k_factor=10", refine, build_refine)

    run_lsh(x, record)
    return rows


def run_lsh(x: np.ndarray, record) -> None:
    """LSH: more bits = better approximation of the angle between vectors, more memory."""
    d = x.shape[1]
    for nbits in (d // 2, d, 2 * d, 4 * d):
        t0 = time.perf_counter()
        lsh = faiss.IndexLSH(d, nbits)
        lsh.add(x)
        record("LSH", "LSH", f"nbits={nbits}", lsh, time.perf_counter() - t0)


def run_chroma(x: np.ndarray, q: np.ndarray, k: int, truth: np.ndarray) -> list[dict]:
    import chromadb
    from chromadb.config import Settings

    path = tempfile.mkdtemp(prefix="chroma_bench_")
    rows = []
    try:
        client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
        col = client.create_collection(
            "bench_hnsw", embedding_function=None,
            configuration={"hnsw": {"space": "ip", "ef_construction": 200, "max_neighbors": 16, "ef_search": 10}})
        batch = min(5000, client.get_max_batch_size())
        t0 = time.perf_counter()
        for s in range(0, len(x), batch):
            col.add(ids=[str(i) for i in range(s, min(s + batch, len(x)))], embeddings=x[s:s + batch])
        build = time.perf_counter() - t0
        size_mb = sum(f.stat().st_size for f in __import__("pathlib").Path(path).rglob("*") if f.is_file()) / 1e6
        for ef in (10, 25, 50, 100, 200):
            # Chroma only applies a new ef_search when the HNSW index is re-loaded from disk,
            # so modify the stored configuration, drop the cached index and re-open the collection.
            col.modify(configuration={"hnsw": {"ef_search": ef}})
            client.clear_system_cache()
            client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
            col = client.get_collection("bench_hnsw")
            col.query(query_embeddings=q[:1], n_results=k, include=[])      # warm-up: load index
            found = np.full((len(q), k), -1, dtype=np.int64)
            t0 = time.perf_counter()
            for i in range(len(q)):
                res = col.query(query_embeddings=q[i:i + 1], n_results=k, include=[])
                found[i, :len(res["ids"][0])] = [int(j) for j in res["ids"][0]]
            ms = (time.perf_counter() - t0) * 1000 / len(q)
            rows.append({"index": "Chroma HNSW", "family": "Chroma HNSW (M=16)", "param": f"ef_search={ef}",
                         "recall@10": round(recall_at_k(found, truth), 4), "query_ms": round(ms, 4),
                         "build_s": round(build, 2), "memory_mb": round(size_mb, 1)})
            print(f"  Chroma HNSW    ef_search={ef:<6}   recall@{k}={rows[-1]['recall@10']:.3f}  {ms:.3f} ms/query")
    finally:
        shutil.rmtree(path, ignore_errors=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=100_000, help="number of database vectors (synthetic)")
    parser.add_argument("--dim", type=int, default=384, help="vector dimension (synthetic; 384 = MiniLM)")
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--quick", action="store_true", help="20k vectors, 200 queries")
    parser.add_argument("--real", metavar="MODEL", help="benchmark real chunk embeddings from this model instead")
    parser.add_argument("--skip-chroma", action="store_true")
    parser.add_argument("--replot", metavar="CSV", help="only redraw the charts from a saved results CSV")
    args = parser.parse_args()
    if args.replot:
        df = pd.read_csv(args.replot)
        tag = __import__("pathlib").Path(args.replot).stem.replace("index_comparison_", "")
        plot_results(df, df["dataset"].iloc[0], tag)
        return
    if args.quick:
        args.n, args.queries = 20_000, 200

    if args.real:
        x, q = real_vectors(args.real, args.queries)
        label = f"real chunks ({args.real}), n={len(x)}, d={x.shape[1]}"
    else:
        x, q = synthetic(args.n, args.dim, args.queries)
        label = f"synthetic clustered, n={len(x):,}, d={x.shape[1]}"
    args.k = min(args.k, len(x))
    print(f"Dataset: {label}; {len(q)} queries")
    faiss.omp_set_num_threads(THREADS)
    exact = faiss.IndexFlatIP(x.shape[1])
    exact.add(x)
    _, truth = exact.search(q, args.k)

    rows = run_faiss(x, q, args.k, truth)
    if not args.skip_chroma:
        rows += run_chroma(x, q, args.k, truth)

    tag = f"real_{args.real}" if args.real else f"synthetic_{len(x)}"
    out_dir = results_dir("indexing")
    df = pd.DataFrame(rows)
    df.insert(0, "dataset", label)
    df.to_csv(out_dir / f"index_comparison_{tag}.csv", index=False)
    write_markdown_table(df.drop(columns=["dataset"]), out_dir / f"index_comparison_{tag}.md",
                         f"Index comparison - {label}",
                         f"recall@{args.k} = share of the exact top-{args.k} found; query_ms = one query at a time, "
                         "1 CPU thread; memory = serialized index size (Chroma: on-disk size; LSH bar = smallest "
                         "nbits setting).")
    plot_results(df, label, tag, args.k)
    print(f"Saved to {out_dir}")


def plot_results(df: pd.DataFrame, label: str, tag: str, k: int = 10) -> None:
    out_dir = results_dir("indexing")
    series = {}
    for family, group in df.groupby("family", sort=False):
        series[family] = (list(group.query_ms), list(group["recall@10"]))
    plotting.lines(series, f"Recall vs latency - {label}", "latency per query (ms, log scale)",
                   f"recall@{k} (1.0 = exact)", out_dir / f"recall_vs_latency_{tag}.png", logx=True,
                   ylim=(0, 1.02), subtitle="up and to the left is better · each point = one search parameter")
    builds = df.groupby("family", sort=False).agg(build_s=("build_s", "first"), memory_mb=("memory_mb", "first"))
    plotting.grouped_bars(list(builds.index), {"build time (s)": list(builds.build_s)},
                          f"Index build time - {label}", "seconds", out_dir / f"build_time_{tag}.png", ylim=None)
    plotting.grouped_bars(list(builds.index), {"index size (MB)": list(builds.memory_mb)},
                          f"Index memory - {label}", "megabytes", out_dir / f"memory_{tag}.png", ylim=None)


if __name__ == "__main__":
    main()
