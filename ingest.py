"""Step 2: load -> chunk -> embed -> store in ChromaDB.

    python ingest.py                                   # MiniLM, default chunk sizes
    python ingest.py --models minilm mpnet bge-small wordllama lsa
    python ingest.py --models all                      # incl. openai-small (needs API key)
    python ingest.py --chunking best                   # use results/best_chunking.json
    python ingest.py --method semantic                 # embedding-based semantic chunking

Every model gets its own Chroma collection (kb_<model>) inside chroma_db/.
The chunks are also written to data/processed/chunks.jsonl for inspection.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import config
from src.chunking import chunk_documents, chunk_stats
from src.embeddings import get_embeddings
from src.loaders import load_documents
from src.vectorstore import build_vectorstore

LOCAL_MODELS = ["minilm", "mpnet", "bge-small", "wordllama", "lsa"]


def resolve_chunking(mode: str, size: int | None, overlap: int | None) -> dict:
    chunking = {t: dict(v) for t, v in config.DEFAULT_CHUNKING.items()}
    if mode == "best":
        if config.BEST_CHUNKING_FILE.exists():
            best = json.loads(config.BEST_CHUNKING_FILE.read_text())
            for doc_type, cfg in best.items():
                if doc_type in chunking:
                    chunking[doc_type] = {"chunk_size": int(cfg["chunk_size"]), "chunk_overlap": int(cfg["chunk_overlap"])}
            print(f"Using measured best chunking from {config.BEST_CHUNKING_FILE.name}")
        else:
            print("results/best_chunking.json not found - run experiments/chunking_experiment.py first. "
                  "Falling back to defaults.")
    if size:
        for cfg in chunking.values():
            cfg["chunk_size"] = size
    if overlap is not None:
        for cfg in chunking.values():
            cfg["chunk_overlap"] = overlap
    return chunking


def save_chunks(chunks) -> None:
    out = config.DATA_DIR / "processed" / "chunks.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"text": c.page_content, "metadata": c.metadata}, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=[config.DEFAULT_EMBEDDING],
                        help=f"embedding models to index: {list(config.EMBEDDING_MODELS)} | local | all")
    parser.add_argument("--chunking", choices=["default", "best"], default="default")
    parser.add_argument("--method", choices=["recursive", "semantic"], default="recursive")
    parser.add_argument("--semantic-model", default="minilm", help="embedding model used to find semantic breakpoints")
    parser.add_argument("--chunk-size", type=int, help="override chunk size for every document type")
    parser.add_argument("--chunk-overlap", type=int, help="override chunk overlap for every document type")
    args = parser.parse_args()

    models = args.models
    if models == ["all"]:
        models = list(config.EMBEDDING_MODELS)
    elif models == ["local"]:
        models = LOCAL_MODELS
    unknown = [m for m in models if m not in config.EMBEDDING_MODELS]
    if unknown:
        parser.error(f"unknown model(s) {unknown}; choose from {list(config.EMBEDDING_MODELS)}")

    print("1/3 Loading documents ...")
    docs = load_documents()
    if not any(docs.values()):
        print("No documents found. Run  python download_data.py  first.")
        return 1

    print("2/3 Chunking ...")
    chunking = resolve_chunking(args.chunking, args.chunk_size, args.chunk_overlap)
    semantic_emb = get_embeddings(args.semantic_model) if args.method == "semantic" else None
    t0 = time.perf_counter()
    chunks = chunk_documents(docs, chunking, method=args.method, embeddings=semantic_emb)
    stats = chunk_stats(chunks)
    print(f"  {stats['total']} chunks in {time.perf_counter() - t0:.1f}s  "
          + "  ".join(f"{t}: {s['n_chunks']} (avg {s['mean_chars']:.0f} chars)"
                      for t, s in stats.items() if t != "total"))
    save_chunks(chunks)

    print("3/3 Embedding + indexing ...")
    report = {"chunking": chunking, "method": args.method, "chunk_stats": stats, "models": {}}
    for model_key in models:
        try:
            _, model_stats = build_vectorstore(chunks, model_key,
                                               chunking_info={"per_type": chunking, "method": args.method})
            report["models"][model_key] = model_stats
        except Exception as exc:
            print(f"  ! {model_key} failed: {type(exc).__name__}: {exc}")
            report["models"][model_key] = {"error": str(exc)}

    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "ingest_stats.json").write_text(json.dumps(report, indent=2))
    print(f"\nIndex stored in {config.CHROMA_DIR}. Next:  streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
