"""ChromaDB vector store: build, persist and reload one collection per embedding model.

Why one collection per model? Vectors from different models live in different
spaces (even different dimensions), so they can never be mixed in one index.
Keeping one collection per model lets the UI and the experiments switch models
instantly without re-embedding.

What Chroma stores for every chunk:
    id         - our stable chunk id, e.g. "hnsw:42"
    embedding  - the normalised vector
    document   - the chunk text (returned for the LLM context)
    metadata   - source_id, doc_type, title, page / timestamp, url, chunk settings
Search runs on an HNSW graph index whose parameters come from config.HNSW_CONFIG.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document

import config
from src.embeddings import LSAEmbeddings, embed_texts, get_embeddings, lsa_model_path, model_info


def collection_name(model_key: str) -> str:
    return f"kb_{model_key}"


@lru_cache(maxsize=4)
def _client(path: str) -> chromadb.ClientAPI:
    Path(path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))


def get_client(chroma_dir: Path | None = None) -> chromadb.ClientAPI:
    return _client(str(Path(chroma_dir or config.CHROMA_DIR).resolve()))


# --------------------------------------------------------------------------------------
# Manifest: a small JSON file describing what has been indexed (shown in the UI)
# --------------------------------------------------------------------------------------
def _manifest_path(chroma_dir: Path | None) -> Path:
    return Path(chroma_dir or config.CHROMA_DIR) / "index_manifest.json"


def read_manifest(chroma_dir: Path | None = None) -> dict:
    path = _manifest_path(chroma_dir)
    return json.loads(path.read_text()) if path.exists() else {}


def _write_manifest_entry(model_key: str, entry: dict, chroma_dir: Path | None) -> None:
    manifest = read_manifest(chroma_dir)
    manifest[model_key] = entry
    path = _manifest_path(chroma_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))


# --------------------------------------------------------------------------------------
# Build / load
# --------------------------------------------------------------------------------------
def build_vectorstore(
    chunks: list[Document],
    model_key: str,
    chroma_dir: Path | None = None,
    hnsw: dict | None = None,
    batch_size: int = 256,
    chunking_info: dict | None = None,
    verbose: bool = True,
) -> tuple[Chroma, dict]:
    """(Re)create the collection for `model_key` from scratch and fill it.

    Embedding and inserting are timed separately because they have very
    different costs: embedding is model inference, inserting is HNSW graph
    construction inside Chroma.
    """
    info = model_info(model_key)
    hnsw = {**config.HNSW_CONFIG, **(hnsw or {})}
    embeddings = get_embeddings(model_key, chroma_dir)
    texts = [c.page_content for c in chunks]

    if isinstance(embeddings, LSAEmbeddings):
        # LSA learns its vocabulary from our own corpus, so fit it on the chunks.
        embeddings = LSAEmbeddings(dim=info["dim"]).fit(texts)
        embeddings.save(lsa_model_path(chroma_dir))

    # Embed first: if this fails (e.g. an API error), the existing index is left untouched
    # instead of being replaced by an empty one.
    t0 = time.perf_counter()
    if verbose:
        print(f"  embedding {len(texts)} chunks with {model_key} ({info['model_name']}) ...")
    vectors = embed_texts(embeddings, texts)
    embed_s = time.perf_counter() - t0

    client = get_client(chroma_dir)
    name = collection_name(model_key)
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)

    vectorstore = Chroma(
        collection_name=name,
        embedding_function=embeddings,
        client=client,
        collection_configuration={"hnsw": hnsw},
        collection_metadata={"embedding_model": model_key, "model_name": info["model_name"]},
    )

    t1 = time.perf_counter()
    collection = vectorstore._collection
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        collection.add(
            ids=[c.metadata["chunk_id"] for c in batch],
            embeddings=vectors[start:start + batch_size].tolist(),
            documents=[c.page_content for c in batch],
            metadatas=[c.metadata for c in batch],
        )
    insert_s = time.perf_counter() - t1

    stats = {
        "model_key": model_key,
        "model_name": info["model_name"],
        "dim": int(vectors.shape[1]) if len(vectors) else info["dim"],
        "n_chunks": len(chunks),
        "embed_seconds": round(embed_s, 2),
        "insert_seconds": round(insert_s, 2),
        "chunks_per_second": round(len(chunks) / embed_s, 1) if embed_s > 0 else None,
        "vector_megabytes": round(vectors.nbytes / 1e6, 2),
        "hnsw": hnsw,
        "chunking": chunking_info or {},
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_manifest_entry(model_key, stats, chroma_dir)
    if verbose:
        print(f"  done: embed {embed_s:.1f}s, insert {insert_s:.1f}s, dim={stats['dim']}")
    return vectorstore, stats


def load_vectorstore(model_key: str, chroma_dir: Path | None = None) -> Chroma:
    client = get_client(chroma_dir)
    name = collection_name(model_key)
    if name not in [c.name for c in client.list_collections()]:
        raise FileNotFoundError(
            f"No index for '{model_key}'. Build it first:  python ingest.py --models {model_key}"
        )
    return Chroma(collection_name=name, embedding_function=get_embeddings(model_key, chroma_dir), client=client)


def list_built_models(chroma_dir: Path | None = None) -> list[str]:
    """Models with a non-empty index (an empty one means its build failed)."""
    client = get_client(chroma_dir)
    names = {c.name for c in client.list_collections()}
    return [k for k in config.EMBEDDING_MODELS
            if collection_name(k) in names and client.get_collection(collection_name(k)).count() > 0]


def get_all_chunks(vectorstore: Chroma) -> list[Document]:
    """Every stored chunk (used to build the BM25 keyword index next to the vectors)."""
    data = vectorstore._collection.get(include=["documents", "metadatas"])
    return [
        Document(page_content=text, metadata=meta or {}, id=cid)
        for cid, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
    ]

