"""Helpers shared by the experiment scripts."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402

import config  # noqa: E402
from src.embeddings import LSAEmbeddings, embed_texts, get_embeddings  # noqa: E402
from src.evaluation import aggregate, answerable, load_questions, retrieval_scores  # noqa: E402
from src.loaders import load_sources  # noqa: E402
from src.retrieval import tokenize  # noqa: E402

KS = (1, 3, 5, 10)


def source_types() -> dict[str, str]:
    return {s["id"]: s["type"] for s in load_sources()}


def indexed_sources(docs_by_type: dict[str, list[Document]]) -> set[str]:
    return {d.metadata["source_id"] for docs in docs_by_type.values() for d in docs}


def questions_for(docs_by_type: dict[str, list[Document]], doc_type: str | None = None,
                  include_synthetic: bool = False, verbose: bool = True) -> list[dict]:
    """Answerable in-KB questions, optionally restricted to one document type.

    For a per-type experiment a question counts if one of its expected sources
    is of that type; relevance is then judged only against that type's chunks.
    """
    qs = answerable(load_questions(include_synthetic=include_synthetic), indexed_sources(docs_by_type))
    if doc_type:
        types = source_types()
        qs = [{**q, "expected_sources": [s for s in q["expected_sources"] if types.get(s) == doc_type]}
              for q in qs]
        qs = [q for q in qs if q["expected_sources"]]
    if verbose:
        print(f"  {len(qs)} evaluation questions" + (f" for {doc_type}" if doc_type else ""))
    return qs


def make_embeddings(model_key: str, fit_texts: list[str] | None = None) -> Embeddings:
    """Embeddings for experiments. LSA is fitted on the texts being evaluated."""
    if config.EMBEDDING_MODELS[model_key]["provider"] == "lsa":
        return LSAEmbeddings(dim=config.EMBEDDING_MODELS[model_key]["dim"]).fit(fit_texts or ["empty"])
    return get_embeddings(model_key)


def embed_queries(emb: Embeddings, queries: list[str]) -> np.ndarray:
    """Queries go through embed_query (some models, e.g. BGE, add a query instruction)."""
    q = np.asarray([emb.embed_query(text) for text in queries], dtype=np.float32)
    return q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)


class ExactIndex:
    """Brute-force cosine search over normalised vectors.

    Used when comparing *embedding models* so that the result measures embedding
    quality only - an approximate index (HNSW) would add its own small errors.
    """

    def __init__(self, vectors: np.ndarray):
        self.vectors = vectors

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        sims = queries @ self.vectors.T
        k = min(k, sims.shape[1])
        idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sims, idx, axis=1), axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        return idx, np.take_along_axis(sims, idx, axis=1)


def evaluate_vector_retrieval(chunks: list[Document], emb: Embeddings, questions: list[dict],
                              ks=KS) -> tuple[dict, list[dict], dict]:
    """Embed chunks + questions, run exact search, score every question."""
    texts = [c.page_content for c in chunks]
    t0 = time.perf_counter()
    vectors = embed_texts(emb, texts)
    embed_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    qvecs = embed_queries(emb, [q["question"] for q in questions])
    idx, sims = ExactIndex(vectors).search(qvecs, max(ks))
    query_ms = (time.perf_counter() - t1) * 1000 / max(len(questions), 1)
    rows = []
    for qi, q in enumerate(questions):
        ranked = [(chunks[i].metadata, chunks[i].page_content) for i in idx[qi]]
        scores = retrieval_scores(ranked, q, ks)
        rows.append({"id": q["id"], "question": q["question"], **scores,
                     "top_source": ranked[0][0].get("source_id") if ranked else None,
                     "top_score": float(sims[qi][0]) if len(sims[qi]) else None})
    timing = {"embed_seconds": embed_s, "chunks_per_second": len(texts) / embed_s if embed_s else None,
              "query_ms": query_ms, "dim": int(vectors.shape[1]), "vector_mb": vectors.nbytes / 1e6}
    return aggregate(rows, [f"hit@{k}" for k in ks] + [f"fact_hit@{k}" for k in ks] + ["rr"]), rows, timing


def evaluate_bm25_retrieval(chunks: list[Document], questions: list[dict], ks=KS) -> tuple[dict, list[dict]]:
    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])
    rows = []
    for q in questions:
        scores = bm25.get_scores(tokenize(q["question"]))
        top = np.argsort(-scores)[: max(ks)]
        ranked = [(chunks[i].metadata, chunks[i].page_content) for i in top]
        rows.append({"id": q["id"], "question": q["question"], **retrieval_scores(ranked, q, ks),
                     "top_source": ranked[0][0].get("source_id") if ranked else None})
    return aggregate(rows, [f"hit@{k}" for k in ks] + [f"fact_hit@{k}" for k in ks] + ["rr"]), rows


def results_dir(name: str) -> Path:
    path = config.RESULTS_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_markdown_table(df, path: Path, title: str, note: str | None = None) -> None:
    text = f"# {title}\n\n" + (f"{note}\n\n" if note else "") + df.to_markdown(index=False) + "\n"
    path.write_text(text, encoding="utf-8")
