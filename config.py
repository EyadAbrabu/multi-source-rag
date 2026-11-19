"""Central configuration for the RAG pipeline.

Every value that a group member might want to tweak lives here. Most values can
also be overridden from the `.env` file (see `.env.example`), so nobody has to
edit code just to switch models or thresholds.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Windows consoles with a legacy code page cannot print characters such as "✓" or "×";
# replace them instead of crashing.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# Silence a noisy LangChain warning about web requests and identify ourselves politely.
os.environ.setdefault(
    "USER_AGENT", "rag-embedding-indexing-class-project/1.0 (educational use)"
)
# Chroma sends anonymous telemetry by default; turn it off for a class project.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
# (The RAG_* environment variables are only needed for testing with another dataset.)
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", ROOT / "data"))
SOURCES_FILE = DATA_DIR / "sources.json"
RAW_DIR = DATA_DIR / "raw"
PDF_DIR = RAW_DIR / "pdf"
WEB_DIR = RAW_DIR / "web"
VIDEO_DIR = RAW_DIR / "video"

CHROMA_DIR = Path(os.getenv("RAG_CHROMA_DIR", ROOT / "chroma_db"))     # persistent vector database
INDEX_MANIFEST = CHROMA_DIR / "index_manifest.json"
RESULTS_DIR = Path(os.getenv("RAG_RESULTS_DIR", ROOT / "results"))     # experiment + evaluation outputs
EVAL_DIR = ROOT / "eval"
TEST_QUERIES_FILE = Path(os.getenv("RAG_TEST_QUERIES", EVAL_DIR / "test_queries.json"))
SYNTHETIC_QUERIES_FILE = EVAL_DIR / "synthetic_queries.json"
BEST_CHUNKING_FILE = RESULTS_DIR / "best_chunking.json"
THRESHOLDS_FILE = RESULTS_DIR / "calibrated_thresholds.json"

# --------------------------------------------------------------------------------------
# LLM (answer generation)
# --------------------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")          # "openai" or "ollama"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")      # any current OpenAI chat model
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))  # 0 = as deterministic as possible
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))

# --------------------------------------------------------------------------------------
# Embedding models
# --------------------------------------------------------------------------------------
# `threshold` is the starting relevance cut-off (cosine similarity) for the
# "I don't know" fallback. Different models produce differently-scaled scores,
# so each model needs its own value. `eval/evaluate.py --calibrate` measures a
# better value from real data and stores it in results/calibrated_thresholds.json.
EMBEDDING_MODELS: dict[str, dict] = {
    "minilm": {
        "provider": "huggingface",
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": 384,
        "threshold": 0.30,
        "description": "Small contextual sentence-transformer (6 layers, 22M params). "
                       "Fast on CPU; the assignment's suggested open-source model.",
    },
    "mpnet": {
        "provider": "huggingface",
        "model_name": "sentence-transformers/all-mpnet-base-v2",
        "dim": 768,
        "threshold": 0.30,
        "description": "Larger sentence-transformer (12 layers, 110M params). Usually "
                       "more accurate than MiniLM, ~5x slower.",
    },
    "bge-small": {
        "provider": "huggingface",
        "model_name": "BAAI/bge-small-en-v1.5",
        "dim": 384,
        "threshold": 0.50,
        # BGE is trained with an instruction prefix on the *query* side only.
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "description": "Retrieval-tuned model with asymmetric query instruction; same "
                       "size as MiniLM but trained specifically for search.",
    },
    "openai-small": {
        "provider": "openai",
        "model_name": "text-embedding-3-small",
        "dim": 1536,
        "threshold": 0.25,
        "description": "OpenAI hosted embedding model (paid API, needs OPENAI_API_KEY).",
    },
    "wordllama": {
        "provider": "wordllama",
        "model_name": "wordllama l2_supercat (256-d)",
        "dim": 256,
        "threshold": 0.25,
        "description": "Static (non-contextual) token embeddings distilled from an LLM, "
                       "averaged per text. Tiny and instant; ships inside the pip package.",
    },
    "lsa": {
        "provider": "lsa",
        "model_name": "TF-IDF + truncated SVD (LSA)",
        "dim": 256,
        "threshold": 0.15,
        "description": "Classical 1990s baseline: sparse TF-IDF vectors compressed to dense "
                       "vectors with SVD. Learned only from our own corpus.",
    },
}
DEFAULT_EMBEDDING = os.getenv("EMBEDDING_MODEL", "minilm")
HF_BATCH_SIZE = int(os.getenv("HF_BATCH_SIZE", "32"))

# --------------------------------------------------------------------------------------
# Chunking (characters, not tokens). Starting values per document type; the
# chunking experiment writes the measured best values to results/best_chunking.json,
# and `ingest.py --chunking best` uses them.
# --------------------------------------------------------------------------------------
DEFAULT_CHUNKING: dict[str, dict[str, int]] = {
    "pdf": {"chunk_size": 1000, "chunk_overlap": 150},
    "web": {"chunk_size": 800, "chunk_overlap": 100},
    "video": {"chunk_size": 1000, "chunk_overlap": 200},
}
CHUNK_SIZE_GRID = [300, 600, 1000, 1500]
CHUNK_OVERLAP_GRID = [0, 100, 200]
DROP_PDF_REFERENCES = True   # strip bibliography sections from papers (they pollute retrieval)

# --------------------------------------------------------------------------------------
# Vector index (ChromaDB uses HNSW under the hood)
# --------------------------------------------------------------------------------------
HNSW_CONFIG = {
    "space": "cosine",        # distance metric: cosine | l2 | ip
    "ef_construction": 200,   # candidate list size while building (quality vs build time)
    "ef_search": 100,         # candidate list size while searching (recall vs latency)
    "max_neighbors": 16,      # "M" in the HNSW paper: links per node (recall vs memory)
}

# --------------------------------------------------------------------------------------
# Retrieval defaults
# --------------------------------------------------------------------------------------
DEFAULT_K = 5             # chunks passed to the LLM
FETCH_K = 20              # candidates fetched before MMR re-ranking / hybrid fusion
MMR_LAMBDA = 0.6          # 1.0 = pure relevance, 0.0 = pure diversity
RRF_K = 60                # reciprocal-rank-fusion constant (standard value from the RRF paper)
SEARCH_MODES = ["similarity", "semantic", "keyword", "hybrid"]
DEFAULT_SEARCH_MODE = os.getenv("SEARCH_MODE", "similarity")

# --------------------------------------------------------------------------------------
# Prompting
# --------------------------------------------------------------------------------------
PROMPT_STRATEGIES = ["naive", "cited", "zero_shot", "few_shot", "chain_of_thought", "tree_of_thought"]
DEFAULT_STRATEGY = os.getenv("PROMPT_STRATEGY", "zero_shot")
IDK_PHRASE = "I don't know based on the provided documents."
TOT_BRANCHES = 3          # candidate answers generated by tree-of-thought
