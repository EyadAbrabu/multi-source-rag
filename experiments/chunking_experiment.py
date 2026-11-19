"""Experiment 1 - which chunk size / overlap works best for each document type?

    python experiments/chunking_experiment.py                  # MiniLM, default grid
    python experiments/chunking_experiment.py --model wordllama --semantic

For every document type (pdf, web, video) and every (chunk_size, overlap) pair:
  1. chunk only that type's documents
  2. embed the chunks and the evaluation questions whose answer lives in that type
  3. exact search -> hit@k, MRR and fact_hit@k (does a top-k chunk contain the key facts?)
The best setting per type (highest fact_hit@5, then MRR, then the smaller chunk)
is written to results/best_chunking.json, which `ingest.py --chunking best` uses.

Why this matters: small chunks give precise embeddings but can cut an answer in
half; big chunks keep context but blur several topics into one vector and cost
more LLM tokens. Overlap protects facts that straddle a boundary.
"""
from __future__ import annotations

import argparse
import json
import time

from common import (evaluate_vector_retrieval, make_embeddings, questions_for, results_dir,  # noqa: I001
                    write_markdown_table)

import numpy as np
import pandas as pd

import config
from src import plotting
from src.chunking import chunk_documents
from src.loaders import load_documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="minilm", help="embedding model used for the experiment")
    parser.add_argument("--types", nargs="+", default=["pdf", "web", "video"])
    parser.add_argument("--sizes", nargs="+", type=int, default=config.CHUNK_SIZE_GRID)
    parser.add_argument("--overlaps", nargs="+", type=int, default=config.CHUNK_OVERLAP_GRID)
    parser.add_argument("--semantic", action="store_true", help="also evaluate semantic chunking")
    parser.add_argument("--synthetic", action="store_true", help="add eval/synthetic_queries.json questions")
    args = parser.parse_args()

    out_dir = results_dir("chunking")
    docs = load_documents()
    rows = []
    for doc_type in args.types:
        if not docs.get(doc_type):
            print(f"[{doc_type}] no documents - skipped")
            continue
        print(f"[{doc_type}]")
        questions = questions_for(docs, doc_type, include_synthetic=args.synthetic)
        if not questions:
            print("  no questions for this type - skipped")
            continue
        configs = [("recursive", s, o) for s in args.sizes for o in args.overlaps if o < s / 2]
        if args.semantic:
            configs.append(("semantic", 1000, 0))
        emb_cache = None if args.model == "lsa" else make_embeddings(args.model)   # LSA is refit per config
        breakpoint_emb = None
        for method, size, overlap in configs:
            if method == "semantic" and breakpoint_emb is None:
                breakpoint_emb = emb_cache or make_embeddings("wordllama")
            t0 = time.perf_counter()
            chunks = chunk_documents({doc_type: docs[doc_type]}, {doc_type: {"chunk_size": size, "chunk_overlap": overlap}},
                                     method=method, embeddings=breakpoint_emb)
            chunk_s = time.perf_counter() - t0
            emb = emb_cache or make_embeddings(args.model, [c.page_content for c in chunks])
            agg, _, timing = evaluate_vector_retrieval(chunks, emb, questions)
            lengths = [len(c.page_content) for c in chunks]
            row = {"doc_type": doc_type, "method": method, "chunk_size": size, "chunk_overlap": overlap,
                   "n_chunks": len(chunks), "mean_chars": round(float(np.mean(lengths)), 0),
                   **{k: agg.get(k) for k in ["hit@1", "hit@5", "fact_hit@1", "fact_hit@5", "mrr"]},
                   "n_questions": len(questions), "chunk_seconds": round(chunk_s, 2),
                   "embed_seconds": round(timing["embed_seconds"], 2)}
            rows.append(row)
            print(f"  {method:9} size={size:<5} overlap={overlap:<4} chunks={len(chunks):<5} "
                  f"fact_hit@5={row['fact_hit@5']}  hit@1={row['hit@1']}  mrr={row['mrr']}")

    if not rows:
        print("Nothing evaluated - download data first (python download_data.py).")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "chunking_results.csv", index=False)

    best = {}
    for doc_type, group in df[df.method == "recursive"].groupby("doc_type"):
        ranked = group.assign(fh=group["fact_hit@5"].fillna(group["hit@5"])).sort_values(
            ["fh", "mrr", "chunk_size"], ascending=[False, False, True])
        top = ranked.iloc[0]
        best[doc_type] = {"chunk_size": int(top.chunk_size), "chunk_overlap": int(top.chunk_overlap),
                          "fact_hit@5": top["fact_hit@5"], "mrr": top["mrr"], "model": args.model}
    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.BEST_CHUNKING_FILE.write_text(json.dumps(best, indent=2))
    write_markdown_table(df, out_dir / "chunking_results.md", f"Chunking experiment ({args.model})",
                         "fact_hit@5 = a top-5 chunk contains all key facts; hit@k = a top-k chunk comes from "
                         "the right document; MRR = mean reciprocal rank of the first correct document.")

    # Heatmap per document type: rows = chunk size, columns = overlap, value = fact_hit@5
    import matplotlib.pyplot as plt

    plotting.apply_style()
    types = [t for t in args.types if t in set(df.doc_type)]
    fig, axes = plt.subplots(1, len(types), figsize=(4.2 * len(types), 3.8), squeeze=False)
    for ax, doc_type in zip(axes[0], types):
        sub = df[(df.doc_type == doc_type) & (df.method == "recursive")]
        metric = "fact_hit@5" if sub["fact_hit@5"].notna().any() else "hit@5"
        pivot = sub.pivot_table(index="chunk_size", columns="chunk_overlap", values=metric)
        plotting.heatmap(pivot.values, [str(i) for i in pivot.index], [str(c) for c in pivot.columns],
                         f"{doc_type.upper()} · {metric}", None, xlabel="overlap (chars)",
                         ylabel="chunk size (chars)", ax=ax)
    fig.suptitle(f"Chunking grid search ({args.model}) - higher is better", x=0.01, ha="left",
                 fontweight="bold", color=plotting.INK)
    fig.tight_layout()
    plotting.save(fig, out_dir / "chunking_heatmap.png")
    print(f"\nBest per type: {json.dumps(best)}")
    print(f"Saved results to {out_dir} and {config.BEST_CHUNKING_FILE}")


if __name__ == "__main__":
    main()
