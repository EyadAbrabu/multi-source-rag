"""Search methods over the vector store.

Four modes, so we can show *why* each exists:

similarity  Pure k-nearest-neighbour vector search. Embed the query, return the k
            chunks with the highest cosine similarity (k is configurable). Fast
            and simple, but the top-k are often near-duplicates of each other.

semantic    Meaning-based retrieval with quality controls on top of similarity:
            (1) a relevance threshold drops chunks that are not actually about
                the question (this is what powers the "I don't know" fallback), and
            (2) Maximal Marginal Relevance (MMR) re-ranks the survivors to balance
                relevance against diversity, so the LLM gets k *different* facts
                instead of k copies of the same paragraph.

keyword     Classic lexical search with BM25 (no embeddings). Wins on exact
            terms, names and numbers ("efConstruction", "12,288"), loses on
            paraphrases ("how many dimensions does the vector have").

hybrid      Runs similarity + keyword and merges the two ranked lists with
            Reciprocal Rank Fusion (RRF): score = sum(1 / (60 + rank)). Gets the
            paraphrase robustness of vectors and the exact-match precision of BM25.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores.utils import maximal_marginal_relevance
from rank_bm25 import BM25Okapi

import config
from src.vectorstore import get_all_chunks, load_vectorstore


@dataclass
class RetrievedChunk:
    document: Document
    score: float                    # ranking score of the method that produced it
    rank: int                       # 1 = best
    method: str
    vector_score: float | None = None   # cosine similarity to the query, when known

    @property
    def metadata(self) -> dict:
        return self.document.metadata

    @property
    def source_id(self) -> str:
        return self.document.metadata.get("source_id", "")

    @property
    def chunk_id(self) -> str:
        return self.document.metadata.get("chunk_id") or self.document.id or ""


@dataclass
class SearchResult:
    chunks: list[RetrievedChunk]
    mode: str
    seconds: float
    best_vector_score: float | None = None
    params: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
_STOPWORDS = set(
    "a an the of and or to in on for with by is are was were be been it its this that these those "
    "what which who whom how why when where does do did can could should would from as at into "
    "about than then so such not no yes we you they he she i our your their".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower().replace(",", "")) if t not in _STOPWORDS]


def where_for(doc_types: list[str] | None) -> dict | None:
    """Chroma metadata filter restricting search to some document types."""
    if not doc_types or set(doc_types) >= {"pdf", "web", "video"}:
        return None
    if len(doc_types) == 1:
        return {"doc_type": doc_types[0]}
    return {"doc_type": {"$in": list(doc_types)}}


def threshold_for(model_key: str, thresholds_file: Path | None = None) -> float:
    """Relevance threshold: calibrated value if the eval produced one, else config default."""
    path = Path(thresholds_file or config.THRESHOLDS_FILE)
    if path.exists():
        calibrated = json.loads(path.read_text())
        if model_key in calibrated:
            return float(calibrated[model_key]["threshold"])
    return float(config.EMBEDDING_MODELS[model_key]["threshold"])


# --------------------------------------------------------------------------------------
# Retriever
# --------------------------------------------------------------------------------------
class Retriever:
    def __init__(self, model_key: str, vectorstore: Chroma | None = None, chroma_dir: Path | None = None,
                 threshold: float | None = None):
        self.model_key = model_key
        self.vectorstore = vectorstore or load_vectorstore(model_key, chroma_dir)
        self.embeddings = self.vectorstore.embeddings
        self.collection = self.vectorstore._collection
        hnsw = (self.collection.configuration or {}).get("hnsw") or {}
        self.space = hnsw.get("space", "cosine")
        self.threshold = threshold if threshold is not None else threshold_for(model_key)
        self._bm25: BM25Okapi | None = None
        self._bm25_docs: list[Document] = []
        self._qcache: dict[str, np.ndarray] = {}

    # ---- vector plumbing ------------------------------------------------------------
    def embed_query(self, query: str) -> np.ndarray:
        if query not in self._qcache:
            vec = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
            self._qcache[query] = vec / (np.linalg.norm(vec) + 1e-12)
        return self._qcache[query]

    def _distance_to_similarity(self, distance: float) -> float:
        # Chroma returns distances; convert to cosine similarity (vectors are normalised)
        if self.space == "l2":
            return 1.0 - distance / 2.0          # squared L2 = 2 - 2cos for unit vectors
        return 1.0 - distance                    # cosine and ip: d = 1 - cos

    def _vector_candidates(self, query: str, n: int, doc_types: list[str] | None, with_embeddings=False):
        if not np.any(self.embed_query(query)):
            # An all-zero query vector (e.g. LSA when the question shares no words with the corpus)
            # has no direction, and cosine search would return arbitrary "matches" - so: nothing relevant.
            return [], [], []
        n = max(1, min(n, self.collection.count()))
        include = ["documents", "metadatas", "distances"] + (["embeddings"] if with_embeddings else [])
        res = self.collection.query(
            query_embeddings=[self.embed_query(query).tolist()], n_results=n,
            where=where_for(doc_types), include=include,
        )
        docs = [
            Document(page_content=text, metadata=meta or {}, id=cid)
            for cid, text, meta in zip(res["ids"][0], res["documents"][0], res["metadatas"][0])
        ]
        sims = [self._distance_to_similarity(d) for d in res["distances"][0]]
        embs = res["embeddings"][0] if with_embeddings else None
        return docs, sims, embs

    # ---- the four search modes --------------------------------------------------------
    def similarity_search(self, query: str, k: int = config.DEFAULT_K,
                          doc_types: list[str] | None = None) -> list[RetrievedChunk]:
        docs, sims, _ = self._vector_candidates(query, k, doc_types)
        return [RetrievedChunk(d, s, i + 1, "similarity", s) for i, (d, s) in enumerate(zip(docs, sims))]

    def mmr_search(self, query: str, k: int = config.DEFAULT_K, fetch_k: int = config.FETCH_K,
                   lambda_mult: float = config.MMR_LAMBDA, doc_types: list[str] | None = None,
                   min_score: float | None = None) -> list[RetrievedChunk]:
        docs, sims, embs = self._vector_candidates(query, max(fetch_k, k), doc_types, with_embeddings=True)
        keep = [i for i, s in enumerate(sims) if min_score is None or s >= min_score]
        if not keep:
            return []
        cand_embs = [list(embs[i]) for i in keep]
        order = maximal_marginal_relevance(self.embed_query(query), cand_embs, lambda_mult=lambda_mult,
                                           k=min(k, len(keep)))
        picked = [keep[i] for i in order]
        return [RetrievedChunk(docs[i], sims[i], r + 1, "semantic", sims[i]) for r, i in enumerate(picked)]

    def semantic_search(self, query: str, k: int = config.DEFAULT_K, fetch_k: int = config.FETCH_K,
                        lambda_mult: float = config.MMR_LAMBDA, threshold: float | None = None,
                        doc_types: list[str] | None = None) -> list[RetrievedChunk]:
        threshold = self.threshold if threshold is None else threshold
        return self.mmr_search(query, k, fetch_k, lambda_mult, doc_types, min_score=threshold)

    def _ensure_bm25(self) -> None:
        if self._bm25 is None:
            self._bm25_docs = get_all_chunks(self.vectorstore)
            self._bm25 = BM25Okapi([tokenize(d.page_content) for d in self._bm25_docs])

    def keyword_search(self, query: str, k: int = config.DEFAULT_K,
                       doc_types: list[str] | None = None) -> list[RetrievedChunk]:
        self._ensure_bm25()
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)
        out = []
        for idx in order:
            if scores[idx] <= 0 or len(out) >= k:
                break
            doc = self._bm25_docs[idx]
            if doc_types and doc.metadata.get("doc_type") not in doc_types:
                continue
            out.append(RetrievedChunk(doc, float(scores[idx]), len(out) + 1, "keyword"))
        return out

    def hybrid_search(self, query: str, k: int = config.DEFAULT_K, fetch_k: int = config.FETCH_K,
                      doc_types: list[str] | None = None, rrf_k: int = config.RRF_K) -> list[RetrievedChunk]:
        vector_hits = self.similarity_search(query, fetch_k, doc_types)
        keyword_hits = self.keyword_search(query, fetch_k, doc_types)
        fused: dict[str, dict] = {}
        for hits in (vector_hits, keyword_hits):
            for hit in hits:
                entry = fused.setdefault(hit.chunk_id, {"doc": hit.document, "score": 0.0, "vec": None})
                entry["score"] += 1.0 / (rrf_k + hit.rank)
                if hit.vector_score is not None:
                    entry["vec"] = hit.vector_score
        ranked = sorted(fused.values(), key=lambda e: e["score"], reverse=True)[:k]
        return [RetrievedChunk(e["doc"], e["score"], i + 1, "hybrid", e["vec"]) for i, e in enumerate(ranked)]

    # ---- one entry point --------------------------------------------------------------
    def best_vector_score(self, query: str, doc_types: list[str] | None = None) -> float:
        _, sims, _ = self._vector_candidates(query, 1, doc_types)
        return sims[0] if sims else 0.0

    def search(self, query: str, mode: str = config.DEFAULT_SEARCH_MODE, k: int = config.DEFAULT_K,
               doc_types: list[str] | None = None, fetch_k: int = config.FETCH_K,
               lambda_mult: float = config.MMR_LAMBDA, threshold: float | None = None) -> SearchResult:
        t0 = time.perf_counter()
        if mode == "similarity":
            chunks = self.similarity_search(query, k, doc_types)
        elif mode == "semantic":
            chunks = self.semantic_search(query, k, fetch_k, lambda_mult, threshold, doc_types)
        elif mode == "keyword":
            chunks = self.keyword_search(query, k, doc_types)
        elif mode == "hybrid":
            chunks = self.hybrid_search(query, k, fetch_k, doc_types)
        else:
            raise ValueError(f"Unknown search mode '{mode}'. Options: {config.SEARCH_MODES}")
        best = self.best_vector_score(query, doc_types)
        params = {"k": k, "fetch_k": fetch_k, "lambda_mult": lambda_mult,
                  "threshold": self.threshold if threshold is None else threshold, "doc_types": doc_types}
        return SearchResult(chunks, mode, time.perf_counter() - t0, best, params)
