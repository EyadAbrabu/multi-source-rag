"""Embedding model factory.

All models are exposed through LangChain's `Embeddings` interface
(`embed_documents` for chunks, `embed_query` for questions), so the rest of the
pipeline does not care which model is used.

Families compared in this project (see config.EMBEDDING_MODELS):
  * contextual transformer sentence embeddings  - minilm, mpnet, bge-small (local, free)
  * hosted API embeddings                      - openai-small (paid, needs a key)
  * static token embeddings                    - wordllama (averaged word vectors)
  * classical statistical embeddings           - lsa (TF-IDF + SVD fitted on our corpus)

Every vector is L2-normalised, so cosine similarity == dot product.
"""
from __future__ import annotations

import importlib
import pickle
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

import config


# --------------------------------------------------------------------------------------
# WordLlama: static embeddings that ship inside the pip package (works fully offline)
# --------------------------------------------------------------------------------------
class WordLlamaEmbeddings(Embeddings):
    """Average of static token vectors taken from an LLM's embedding table.

    Unlike MiniLM, a word gets the same vector regardless of context ("bank" in
    "river bank" and "bank account" are identical), which is exactly the
    limitation contextual models were invented to fix - a useful contrast.
    """

    def __init__(self, dim: int = 256):
        try:
            from wordllama import WordLlama
        except ImportError as exc:
            raise ImportError("wordllama is not installed (it has no Python 3.14 build yet) - "
                              "this model is skipped; the other models work normally") from exc

        _install_bundled_wordllama_tokenizer()
        self.model = WordLlama.load(dim=dim, disable_download=True)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return np.asarray(self.model.embed(list(texts), norm=True), dtype=np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _install_bundled_wordllama_tokenizer() -> None:
    """wordllama ships its tokenizer in `tokenizers/` but looks in `tokenizer/`.

    Copy it into the cache folder the library checks, so no download is needed.
    """
    import wordllama
    from wordllama import WordLlama

    pkg_dir = Path(wordllama.__file__).parent
    for src in (pkg_dir / "tokenizers").glob("*.json"):
        dst = WordLlama.get_file_path("tokenizer", None) / src.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)


# --------------------------------------------------------------------------------------
# LSA: TF-IDF + truncated SVD, the classical pre-neural baseline
# --------------------------------------------------------------------------------------
class LSAEmbeddings(Embeddings):
    """Latent Semantic Analysis (Deerwester et al., 1990).

    1. TF-IDF turns each text into a sparse vector with one dimension per word.
    2. Truncated SVD projects it onto the `dim` directions of largest variance,
       which merges co-occurring words into shared "topics".
    It must be `fit` on the corpus before use, and it only knows words that
    appear in our documents - a key difference from pre-trained models.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.vectorizer = None
        self.svd = None

    @property
    def is_fitted(self) -> bool:
        return self.svd is not None

    def fit(self, texts: list[str]) -> "LSAEmbeddings":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=1, max_features=50_000
        )
        tfidf = self.vectorizer.fit_transform(texts)
        n_components = max(2, min(self.dim, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.svd.fit(tfidf)
        return self

    def _transform(self, texts: list[str]) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("LSAEmbeddings must be fit on the corpus first (ingest.py does this).")
        vecs = self.svd.transform(self.vectorizer.transform(texts)).astype(np.float32)
        return vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._transform(list(texts)).tolist() if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._transform([text])[0].tolist()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"dim": self.dim, "vectorizer": self.vectorizer, "svd": self.svd}, f)

    @classmethod
    def load(cls, path: Path) -> "LSAEmbeddings":
        # Safe: this file is written only by our own ingest step into the local
        # chroma_db/ folder. Never load an lsa_model.pkl received from someone else -
        # unpickling untrusted files can execute arbitrary code.
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(dim=state["dim"])
        obj.vectorizer, obj.svd = state["vectorizer"], state["svd"]
        return obj


def lsa_model_path(chroma_dir: Path | None = None) -> Path:
    return Path(chroma_dir or config.CHROMA_DIR) / "lsa_model.pkl"


# --------------------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------------------
def model_info(key: str) -> dict:
    if key not in config.EMBEDDING_MODELS:
        raise KeyError(f"Unknown embedding model '{key}'. Options: {list(config.EMBEDDING_MODELS)}")
    return config.EMBEDDING_MODELS[key]


_PROVIDER_MODULES = {"huggingface": "sentence_transformers", "openai": "langchain_openai",
                     "wordllama": "wordllama", "lsa": "sklearn"}


def is_available(key: str) -> bool:
    """True if the library behind an embedding model is installed.

    WordLlama has no Python 3.14 build yet, so on 3.14 it is skipped automatically.
    """
    try:
        importlib.import_module(_PROVIDER_MODULES[model_info(key)["provider"]])
        return True
    except ImportError:
        return False


def get_embeddings(key: str | None = None, chroma_dir: Path | None = None) -> Embeddings:
    """Return a LangChain Embeddings object for a model key from config.EMBEDDING_MODELS.

    Local models are cached per process (loading MiniLM takes ~1-2 s).
    For "lsa", a previously fitted model is loaded from the index folder if it
    exists; otherwise an unfitted model is returned and the caller must `fit` it.
    """
    key = key or config.DEFAULT_EMBEDDING
    info = model_info(key)
    if info["provider"] == "lsa":
        path = lsa_model_path(chroma_dir)
        return LSAEmbeddings.load(path) if path.exists() else LSAEmbeddings(dim=info["dim"])
    return _cached_embeddings(key)


@lru_cache(maxsize=8)
def _cached_embeddings(key: str) -> Embeddings:
    info = model_info(key)
    provider = info["provider"]
    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        encode = {"normalize_embeddings": True, "batch_size": config.HF_BATCH_SIZE}
        query_encode = dict(encode)
        if info.get("query_prefix"):
            # sentence-transformers prepends this prompt to queries only (asymmetric search)
            query_encode["prompt"] = info["query_prefix"]
        return HuggingFaceEmbeddings(
            model_name=info["model_name"], encode_kwargs=encode, query_encode_kwargs=query_encode
        )
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        from src.llm import require_openai_key

        require_openai_key()
        return OpenAIEmbeddings(model=info["model_name"])
    if provider == "wordllama":
        return WordLlamaEmbeddings(dim=info["dim"])
    raise ValueError(f"Unsupported provider '{provider}' for model '{key}'")


def embed_texts(embeddings: Embeddings, texts: list[str], batch_size: int = 256) -> np.ndarray:
    """Embed many texts in batches and return a normalised float32 matrix."""
    out = []
    for start in range(0, len(texts), batch_size):
        out.append(np.asarray(embeddings.embed_documents(texts[start:start + batch_size]), dtype=np.float32))
    mat = np.vstack(out) if out else np.zeros((0, 1), dtype=np.float32)
    return mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)
