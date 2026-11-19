"""Experiment 2 - which embedding model retrieves best, and what does it cost?

    python experiments/embedding_comparison.py                      # all local models
    python experiments/embedding_comparison.py --models minilm openai-small
    python experiments/embedding_comparison.py --chunking best

Same chunks for every model, exact (brute-force) search so that only the
embedding model changes. BM25 keyword search is added as a no-embedding baseline.
Reports hit@k, MRR, fact_hit@k, embedding speed, query latency, vector size.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from common import (evaluate_bm25_retrieval, evaluate_vector_retrieval, make_embeddings, questions_for,  # noqa: I001
                    results_dir, write_markdown_table)

import pandas as pd

import config
from src import plotting
from src.chunking import chunk_documents
from src.loaders import load_documents

LOCAL = ["minilm", "mpnet", "bge-small", "wordllama", "lsa"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=None,
                        help="default: all local models, plus openai-small when OPENAI_API_KEY is set")
    parser.add_argument("--chunking", choices=["default", "best"], default="best")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--no-bm25", action="store_true")
    args = parser.parse_args()

    models = args.models or LOCAL + (["openai-small"] if os.getenv("OPENAI_API_KEY", "").strip() else [])
    out_dir = results_dir("embeddings")

    docs = load_documents()
    chunking = dict(config.DEFAULT_CHUNKING)
    if args.chunking == "best" and config.BEST_CHUNKING_FILE.exists():
        best = json.loads(config.BEST_CHUNKING_FILE.read_text())
        chunking.update({t: {"chunk_size": v["chunk_size"], "chunk_overlap": v["chunk_overlap"]} for t, v in best.items()})
    chunks = chunk_documents(docs, chunking)
    questions = questions_for(docs, include_synthetic=args.synthetic)
    print(f"{len(chunks)} chunks, chunking={chunking}")
    if not chunks or not questions:
        print("Nothing to evaluate - run download_data.py first.")
        return

    rows, per_question = [], []
    for key in models:
        info = config.EMBEDDING_MODELS[key]
        print(f"- {key} ({info['model_name']})")
        try:
            t0 = time.perf_counter()
            emb = make_embeddings(key, [c.page_content for c in chunks])
            load_s = time.perf_counter() - t0
            agg, qrows, timing = evaluate_vector_retrieval(chunks, emb, questions)
        except Exception as exc:
            print(f"  skipped: {type(exc).__name__}: {exc}")
            continue
        rows.append({"model": key, "family": info["provider"], "dim": timing["dim"],
                     **{k: agg.get(k) for k in ["hit@1", "hit@3", "hit@5", "hit@10", "fact_hit@1", "fact_hit@5", "mrr"]},
                     "load_seconds": round(load_s, 2), "embed_seconds": round(timing["embed_seconds"], 2),
                     "chunks_per_second": round(timing["chunks_per_second"] or 0, 1),
                     "query_ms": round(timing["query_ms"], 2), "vector_mb": round(timing["vector_mb"], 2)})
        per_question += [{"model": key, **r} for r in qrows]
        print(f"  hit@1={agg.get('hit@1')} hit@5={agg.get('hit@5')} mrr={agg.get('mrr')} "
              f"fact_hit@5={agg.get('fact_hit@5')}  {timing['chunks_per_second']:.0f} chunks/s")

    if not args.no_bm25:
        agg, qrows = evaluate_bm25_retrieval(chunks, questions)
        rows.append({"model": "bm25 (keyword)", "family": "lexical", "dim": None,
                     **{k: agg.get(k) for k in ["hit@1", "hit@3", "hit@5", "hit@10", "fact_hit@1", "fact_hit@5", "mrr"]}})
        per_question += [{"model": "bm25 (keyword)", **r} for r in qrows]
        print(f"- bm25: hit@1={agg.get('hit@1')} hit@5={agg.get('hit@5')} mrr={agg.get('mrr')}")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "embedding_comparison.csv", index=False)
    pd.DataFrame(per_question).to_csv(out_dir / "embedding_per_question.csv", index=False)
    write_markdown_table(df, out_dir / "embedding_comparison.md",
                         f"Embedding model comparison ({len(chunks)} chunks, {len(questions)} questions)",
                         "Exact cosine search; hit@k = correct document in top-k; fact_hit@k = a top-k chunk "
                         "contains the key facts; MRR = mean reciprocal rank.")

    plotting.grouped_bars(
        list(df.model), {"hit@1": list(df["hit@1"]), "hit@5": list(df["hit@5"]), "MRR": list(df["mrr"])},
        "Retrieval quality by embedding model", "score (0-1, higher is better)",
        out_dir / "embedding_quality.png", subtitle=f"{len(questions)} labelled questions · exact search · same chunks")
    speed = df.dropna(subset=["chunks_per_second"])
    speed = speed[speed.chunks_per_second > 0]
    if len(speed):
        plotting.labeled_scatter(list(speed.chunks_per_second), list(speed.mrr), list(speed.model),
                                 "Speed vs quality trade-off", "embedding throughput (chunks / second, log)",
                                 "MRR (higher is better)", out_dir / "embedding_speed_vs_quality.png", logx=True)
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
