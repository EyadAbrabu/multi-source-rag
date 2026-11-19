"""Streamlit UI for the RAG pipeline.   Run:  streamlit run app.py

Left sidebar = every knob we want to demo live (embedding model, search method,
k, document types, prompt strategy). The main panel shows the RAG answer with
citations next to the base LLM's answer (the before/after comparison), plus the
retrieved chunks with their similarity scores.
Without an API key the app still works in "retrieval only" mode.
"""
from __future__ import annotations

import re

import streamlit as st

import config
from src.chain import RAGPipeline, base_llm_answer, source_label
from src.llm import get_llm, llm_status
from src.prompts import STRATEGY_DESCRIPTIONS
from src.retrieval import Retriever, threshold_for
from src.vectorstore import list_built_models, read_manifest

st.set_page_config(page_title="RAG · Embedding & Indexing Methods", page_icon="🔎", layout="wide")

EXAMPLES = [  # (button label, question) - the last one is NOT in the knowledge base
    ("HNSW layers", "How does HNSW decide which layer a new element is inserted into?"),
    ("Product quantization", "How does product quantization compress vectors, and what does it cost?"),
    ("SBERT pooling", "Which pooling strategy does Sentence-BERT use by default?"),
    ("GPT-3 embeddings (video)", "What vocabulary size and embedding dimension does GPT-3 have?"),
    ("Not in KB: Pinecone price", "What is the monthly price of Pinecone's Enterprise plan?"),
]
MODE_HELP = {
    "similarity": "Top-k nearest neighbours by cosine similarity",
    "semantic": "Similarity + relevance threshold + MMR diversity",
    "keyword": "BM25 lexical search (no embeddings)",
    "hybrid": "BM25 + vectors merged with reciprocal rank fusion",
}


@st.cache_resource(show_spinner="Loading embedding model and index ...")
def load_retriever(model_key: str) -> Retriever:
    return Retriever(model_key)


@st.cache_resource(show_spinner=False)
def load_llm():
    return get_llm()


def highlight_citations(text: str) -> str:
    return re.sub(r"\[(\d+(?:\s*[,\-–]\s*\d+)*)\]", r"**[\1]**", text)


# ---------------------------------------------------------------------------- sidebar
built = list_built_models()
with st.sidebar:
    st.header("Settings")
    if not built:
        st.error("No vector index found.\n\nRun in a terminal:\n\n`python download_data.py`\n\n`python ingest.py`")
        st.stop()
    manifest = read_manifest()
    model_key = st.selectbox(
        "Embedding model", built,
        format_func=lambda k: f"{k} · {config.EMBEDDING_MODELS[k]['dim']}-d",
        index=built.index(config.DEFAULT_EMBEDDING) if config.DEFAULT_EMBEDDING in built else 0,
        help="Each model has its own Chroma collection. Build more with  python ingest.py --models ...")
    st.caption(config.EMBEDDING_MODELS[model_key]["description"])
    mode = st.radio("Search method", config.SEARCH_MODES, index=config.SEARCH_MODES.index(config.DEFAULT_SEARCH_MODE),
                    captions=[MODE_HELP[m] for m in config.SEARCH_MODES])
    k = st.slider("k (chunks given to the LLM)", 1, 15, config.DEFAULT_K)
    doc_types = st.multiselect("Document types", ["pdf", "web", "video"], default=["pdf", "web", "video"],
                               help="Metadata filter applied inside the vector search")
    default_t = threshold_for(model_key)
    threshold = st.slider("Relevance threshold (cosine)", 0.0, 1.0, float(round(default_t, 2)), 0.01,
                          help="Below this, the best chunk is considered irrelevant -> \"I don't know\". "
                               "Default comes from eval/evaluate.py --calibrate when available.")
    lambda_mult = config.MMR_LAMBDA
    if mode == "semantic":
        lambda_mult = st.slider("MMR λ (1 = relevance, 0 = diversity)", 0.0, 1.0, config.MMR_LAMBDA, 0.05)
    st.divider()
    strategy = st.selectbox("Prompt strategy", config.PROMPT_STRATEGIES,
                            index=config.PROMPT_STRATEGIES.index(config.DEFAULT_STRATEGY),
                            format_func=lambda s: f"{s} - {STRATEGY_DESCRIPTIONS[s]}")
    compare = st.toggle("Compare with base LLM (no retrieval)", value=True)
    use_fallback = st.toggle("Retrieval-level \"I don't know\" fallback", value=True,
                             help="Skip the LLM when no chunk passes the relevance threshold")
    llm_ok, llm_msg = llm_status()
    st.divider()
    if llm_ok:
        st.success(f"LLM: {llm_msg}", icon="✅")
    else:
        st.warning("No LLM configured - retrieval-only mode.\n\nAdd OPENAI_API_KEY to `.env` and restart.", icon="🔑")
    if model_key in manifest:
        m = manifest[model_key]
        with st.expander("Index details"):
            st.write(f"**{m['n_chunks']}** chunks · **{m['dim']}**-d vectors · {m['vector_megabytes']} MB")
            st.write(f"Embedding took {m['embed_seconds']} s ({m.get('chunks_per_second')} chunks/s)")
            st.write(f"HNSW: {m['hnsw']}")
            st.write(f"Chunking: {m.get('chunking', {}).get('per_type')}")

# ---------------------------------------------------------------------------- main panel
st.title("🔎 Ask the Embedding & Indexing knowledge base")
st.caption("Research papers, web articles and video transcripts about embeddings, vector search and "
           "vector databases - answered with citations by a LangChain RAG pipeline.")

st.write("Try an example:")
cols = st.columns(len(EXAMPLES))
run_example = False
for col, (label, example) in zip(cols, EXAMPLES):
    if col.button(label, help=example, use_container_width=True):
        st.session_state["question"] = example      # set before the text box is drawn below
        run_example = True

with st.form("ask"):
    question = st.text_area("Your question", key="question", height=80,
                            placeholder="e.g. What is the difference between IVF and HNSW indexes?")
    submitted = st.form_submit_button("Ask", type="primary")

if (submitted or run_example) and question.strip():
    retriever = load_retriever(model_key)
    retriever.threshold = threshold
    llm = load_llm() if llm_ok else None
    pipe = RAGPipeline(retriever, llm, strategy=strategy, mode=mode, k=k, use_threshold_fallback=use_fallback)
    search_kwargs = {"lambda_mult": lambda_mult, "threshold": threshold}

    if llm is None:
        result = pipe.retrieve(question, doc_types=doc_types or None, **search_kwargs)
        st.info(f"Retrieval only ({result.seconds * 1000:.0f} ms). Best similarity {result.best_vector_score:.3f} "
                f"vs threshold {threshold:.2f} -> "
                + ("the knowledge base looks relevant." if result.best_vector_score >= threshold
                   else "nothing relevant: the RAG answer would be \"I don't know\"."))
        chunks = result.chunks
    else:
        left, right = st.columns(2) if compare else (st.container(), None)
        with left:
            st.subheader("RAG answer")
            with st.spinner("Retrieving and generating ..."):
                try:
                    resp = pipe.answer(question, doc_types=doc_types or None, **search_kwargs)
                except Exception as exc:  # show API errors (quota, network) instead of crashing
                    st.error(f"{type(exc).__name__}: {exc}")
                    st.stop()
            if resp.retrieval_fallback:
                st.warning(f"No chunk passed the relevance threshold (best {resp.best_vector_score:.3f} < "
                           f"{resp.threshold:.2f}) - answered without calling the LLM.", icon="🛑")
            st.markdown(highlight_citations(resp.answer))
            if resp.cited_sources():
                st.markdown("**Sources**")
                for n, label, url in resp.cited_sources():
                    st.markdown(f"[{n}] [{label}]({url})" if url else f"[{n}] {label}")
            if resp.invalid_citations:
                st.error(f"Answer cites passages that do not exist: {resp.invalid_citations}")
            t = resp.timings
            c1, c2, c3 = st.columns(3)
            c1.metric("Retrieval", f"{t['retrieval_ms']:.0f} ms")
            c2.metric("Generation", f"{t['generation_ms'] / 1000:.1f} s")
            c3.metric("LLM calls", resp.llm_calls)
            if resp.reasoning:
                with st.expander("Model reasoning (chain-of-thought / judge)"):
                    st.write(resp.reasoning)
            if resp.branches:
                with st.expander("Tree-of-thought branches"):
                    for i, branch in enumerate(resp.branches, 1):
                        st.markdown(f"**Branch {i}:** {branch}")
            chunks = resp.chunks
        if right is not None:
            with right:
                st.subheader("Base LLM (no retrieval)")
                with st.spinner("Asking the LLM without context ..."):
                    try:
                        base = base_llm_answer(question, llm)
                    except Exception as exc:
                        base = None
                        st.error(f"{type(exc).__name__}: {exc}")
                if base:
                    st.markdown(base["answer"])
                    st.metric("Generation", f"{base['generation_ms'] / 1000:.1f} s")
                st.caption("No citations possible: the model answers from its training data, "
                           "which may be outdated or invented.")

    st.subheader(f"Retrieved chunks · {mode} search")
    if not chunks:
        st.write("No chunks passed the filters.")
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata
        score = f"cosine {chunk.vector_score:.3f}" if chunk.vector_score is not None else ""
        if chunk.method in ("keyword", "hybrid"):
            score = f"{chunk.method} score {chunk.score:.3f}" + (f" · {score}" if score else "")
        with st.expander(f"[{i}] {source_label(meta)} - {score}", expanded=(i == 1)):
            st.write(chunk.document.page_content)
            st.caption(f"chunk id {meta.get('chunk_id')} · {meta.get('doc_type')} · {meta.get('n_chars')} chars"
                       + (f" · [open source]({meta['source']})" if meta.get("source") else ""))
