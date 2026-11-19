"""Experiment 4 - look inside the embedding space (great slides for "how embeddings work").

    python experiments/visualize_embeddings.py                       # minilm + wordllama
    python experiments/visualize_embeddings.py --models minilm mpnet wordllama lsa

Figure 1 - similarity matrix of hand-picked sentences, one panel per model:
  * paraphrases with different words  (cat on the mat / feline on the rug)
  * same word, different meaning      (river bank / money bank)
  * same topic in our domain          (HNSW sentences, PQ sentences)
  Contextual models (MiniLM) should score paraphrases high and the two "bank"
  sentences low; word-averaging (WordLlama) and word-counting (LSA) models get
  fooled by shared words.

Figure 2 - 2-D PCA projection of every chunk embedding, coloured by topic
  (embeddings / indexing / retrieval). Chunks about the same topic cluster
  together even though the model never saw our topic labels.
"""
from __future__ import annotations

import argparse

from common import make_embeddings, results_dir  # noqa: I001

import matplotlib.pyplot as plt
import numpy as np

from src import plotting
from src.chunking import chunk_documents
from src.embeddings import embed_texts
from src.loaders import load_documents

SENTENCES = [
    ("cat", "The cat sat on the mat."),
    ("feline", "A feline was resting on the rug."),
    ("bank $", "I deposited my salary at the bank."),
    ("bank river", "We had a picnic on the bank of the river."),
    ("HNSW 1", "HNSW builds a layered graph for fast nearest neighbor search."),
    ("HNSW 2", "Hierarchical navigable small world graphs speed up vector search."),
    ("PQ 1", "Product quantization compresses vectors into short codes."),
    ("PQ 2", "PQ splits each embedding into sub-vectors and stores centroid ids."),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["minilm", "wordllama"])
    parser.add_argument("--projection-model", default="minilm")
    args = parser.parse_args()
    out_dir = results_dir("embeddings")

    docs = load_documents(verbose=False)
    chunks = chunk_documents(docs) if any(docs.values()) else []
    corpus_texts = [c.page_content for c in chunks]

    # ---- Figure 1: similarity matrices -------------------------------------------------
    labels = [s[0] for s in SENTENCES]
    texts = [s[1] for s in SENTENCES]
    panels = []
    for key in args.models:
        if key == "lsa" and not corpus_texts:
            print("lsa needs the corpus (run download_data.py) - skipped")
            continue
        try:
            emb = make_embeddings(key, corpus_texts + texts)
            vecs = embed_texts(emb, texts)
            panels.append((key, vecs @ vecs.T))
        except Exception as exc:
            print(f"{key} skipped: {exc}")
    if panels:
        plotting.apply_style()
        fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 5.6), squeeze=False)
        for ax, (key, sims) in zip(axes[0], panels):
            plotting.heatmap(np.clip(sims, 0, 1), labels, labels, f"{key}: cosine similarity", None, ax=ax)
            ax.tick_params(axis="x", labelrotation=45)
        fig.suptitle("Which sentences does each model think are similar?", x=0.01, ha="left",
                     fontweight="bold", color=plotting.INK)
        fig.tight_layout()
        plotting.save(fig, out_dir / "similarity_matrix.png")
        print(f"saved {out_dir / 'similarity_matrix.png'}")
        for key, sims in panels:
            print(f"  {key:10} cat~feline={sims[0, 1]:.2f}  bank$~bank-river={sims[2, 3]:.2f}  "
                  f"HNSW1~HNSW2={sims[4, 5]:.2f}  HNSW1~PQ1={sims[4, 6]:.2f}")

    # ---- Figure 2: PCA map of the corpus ---------------------------------------------------
    if not chunks:
        print("No corpus downloaded - skipping the PCA map.")
        return
    from sklearn.decomposition import PCA

    emb = make_embeddings(args.projection_model, corpus_texts)
    vecs = embed_texts(emb, corpus_texts)
    points = PCA(n_components=2, random_state=0).fit_transform(vecs)
    topics = [c.metadata.get("topic", c.metadata.get("doc_type", "?")) for c in chunks]
    plotting.category_scatter(points, topics, f"{len(chunks)} chunks embedded with {args.projection_model} "
                              "(PCA to 2-D), coloured by topic", out_dir / "embedding_map_pca.png",
                              order=["embeddings", "indexing", "retrieval"])
    print(f"saved {out_dir / 'embedding_map_pca.png'}")


if __name__ == "__main__":
    main()
