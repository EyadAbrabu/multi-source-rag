"""The RAG pipeline: retrieve -> format context -> prompt -> LLM -> answer with citations.

Built with LangChain Expression Language (LCEL): each generation step is a
`prompt | llm | StrOutputParser()` runnable. `RAGPipeline.as_lcel_chain()` also
shows the whole pipeline as a single LCEL chain (used in the notebook).

"I don't know" is handled at two levels:
  1. Retrieval level - if even the best chunk is less similar to the question than
     the model's relevance threshold, the knowledge base has nothing relevant, so
     we answer "I don't know" WITHOUT calling the LLM (cheaper, and no chance to
     hallucinate).
  2. Prompt level - the system prompt instructs the model to reply with the exact
     "I don't know" sentence when the passages do not contain the answer.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

import config
from src.prompts import BASE_LLM, STRATEGY_PROMPTS, TOT_BRANCH, TOT_BRANCH_STYLES, TOT_JUDGE
from src.retrieval import RetrievedChunk, Retriever, SearchResult

IDK = config.IDK_PHRASE


# --------------------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------------------
def source_label(meta: dict) -> str:
    """Short human-readable citation label for a chunk."""
    title = meta.get("title") or meta.get("source_id", "unknown source")
    doc_type = meta.get("doc_type")
    if doc_type == "pdf":
        who = f"{meta['authors']}, {meta['year']}" if meta.get("authors") and meta.get("year") else ""
        page = f" · p. {meta['page']}" if meta.get("page") else ""
        return f"{title}{f' ({who})' if who else ''}{page}"
    if doc_type == "video":
        return f"{title} · video @ {meta.get('timestamp', '00:00')}"
    return f"{title} · web"


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(f"[{i}] ({source_label(chunk.metadata)})\n{chunk.document.page_content.strip()}")
    return "\n\n".join(blocks) if blocks else "(no passages retrieved)"


_CITATION = re.compile(r"\[(\d+(?:\s*[,\-–]\s*\d+)*)\]")


def extract_citations(answer: str, n_chunks: int) -> tuple[list[int], list[int]]:
    """Return (valid, invalid) passage numbers cited in the answer."""
    cited: set[int] = set()
    for group in _CITATION.findall(answer):
        for part in re.split(r"\s*,\s*", group):
            if re.search(r"[\-–]", part):
                lo, hi = (int(x) for x in re.split(r"\s*[\-–]\s*", part)[:2])
                cited.update(range(min(lo, hi), max(lo, hi) + 1))
            else:
                cited.add(int(part))
    valid = sorted(c for c in cited if 1 <= c <= n_chunks)
    invalid = sorted(c for c in cited if not 1 <= c <= n_chunks)
    return valid, invalid


def split_final_answer(text: str) -> tuple[str | None, str]:
    """Separate chain-of-thought reasoning from the 'Final answer:' section."""
    match = re.search(r"final answer\s*:\s*", text, flags=re.I)
    if not match:
        return None, text.strip()
    reasoning = text[: match.start()].strip()
    reasoning = re.sub(r"^\s*reasoning\s*:\s*", "", reasoning, flags=re.I)
    return reasoning or None, text[match.end():].strip()


def is_refusal(text: str) -> bool:
    t = text.lower().replace("’", "'")
    return any(p in t for p in ("i don't know", "i do not know", "i dont know"))


# --------------------------------------------------------------------------------------
# Response object
# --------------------------------------------------------------------------------------
@dataclass
class RAGResponse:
    question: str
    answer: str
    strategy: str
    mode: str
    chunks: list[RetrievedChunk]
    citations: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    retrieval_fallback: bool = False      # True = answered "I don't know" before calling the LLM
    below_threshold: bool = False         # best chunk similarity < threshold (even if LLM was called)
    refused: bool = False                 # final answer is "I don't know"
    reasoning: str | None = None
    branches: list[str] | None = None
    best_vector_score: float | None = None
    threshold: float | None = None
    llm_calls: int = 0
    timings: dict = field(default_factory=dict)

    def cited_sources(self) -> list[tuple[int, str, str]]:
        """(number, label, url) for every passage the answer cites."""
        out = []
        for n in self.citations:
            meta = self.chunks[n - 1].metadata
            out.append((n, source_label(meta), meta.get("source", "")))
        return out


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------
class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: BaseChatModel | None = None,
                 strategy: str = config.DEFAULT_STRATEGY, mode: str = config.DEFAULT_SEARCH_MODE,
                 k: int = config.DEFAULT_K, use_threshold_fallback: bool = True):
        self.retriever = retriever
        self.llm = llm
        self.strategy = strategy
        self.mode = mode
        self.k = k
        self.use_threshold_fallback = use_threshold_fallback

    # ---- steps --------------------------------------------------------------------------
    def retrieve(self, question: str, mode: str | None = None, k: int | None = None,
                 doc_types: list[str] | None = None, **search_kwargs) -> SearchResult:
        return self.retriever.search(question, mode=mode or self.mode, k=k or self.k,
                                     doc_types=doc_types, **search_kwargs)

    def _require_llm(self) -> BaseChatModel:
        if self.llm is None:
            raise RuntimeError("No LLM configured - add OPENAI_API_KEY to .env (retrieval works without it).")
        return self.llm

    def generate(self, question: str, chunks: list[RetrievedChunk], strategy: str) -> dict:
        """Run the prompt strategy. Returns answer, reasoning, branches and LLM call count."""
        llm = self._require_llm()
        context = format_context(chunks)
        if strategy == "tree_of_thought":
            branch_chain = TOT_BRANCH | llm | StrOutputParser()
            styles = TOT_BRANCH_STYLES[: config.TOT_BRANCHES]
            raw_branches = branch_chain.batch(
                [{"context": context, "question": question, "branch_style": s} for s in styles]
            )
            finals = [split_final_answer(b)[1] for b in raw_branches]
            candidates = "\n\n".join(f"Candidate {i + 1}:\n{a}" for i, a in enumerate(finals))
            judged = (TOT_JUDGE | llm | StrOutputParser()).invoke(
                {"context": context, "question": question, "candidates": candidates, "idk": IDK}
            )
            reasoning, answer = split_final_answer(judged)
            return {"answer": answer, "reasoning": reasoning, "branches": finals, "llm_calls": len(styles) + 1}

        prompt = STRATEGY_PROMPTS[strategy]
        raw = (prompt | llm | StrOutputParser()).invoke({"context": context, "question": question})
        reasoning, answer = split_final_answer(raw) if strategy == "chain_of_thought" else (None, raw.strip())
        return {"answer": answer, "reasoning": reasoning, "branches": None, "llm_calls": 1}

    # ---- full run -----------------------------------------------------------------------
    def answer(self, question: str, strategy: str | None = None, mode: str | None = None,
               k: int | None = None, doc_types: list[str] | None = None,
               use_threshold_fallback: bool | None = None, **search_kwargs) -> RAGResponse:
        strategy = strategy or self.strategy
        use_fallback = self.use_threshold_fallback if use_threshold_fallback is None else use_threshold_fallback
        t0 = time.perf_counter()
        result = self.retrieve(question, mode, k, doc_types, **search_kwargs)
        retrieval_ms = (time.perf_counter() - t0) * 1000
        threshold = result.params.get("threshold", self.retriever.threshold)
        below = result.best_vector_score is not None and result.best_vector_score < threshold

        response = RAGResponse(question=question, answer="", strategy=strategy, mode=result.mode,
                               chunks=result.chunks, below_threshold=below,
                               best_vector_score=result.best_vector_score, threshold=threshold)

        if (use_fallback and below) or not result.chunks:
            response.answer, response.retrieval_fallback, response.refused = IDK, True, True
            response.timings = {"retrieval_ms": round(retrieval_ms, 1), "generation_ms": 0.0,
                                "total_ms": round(retrieval_ms, 1)}
            return response

        t1 = time.perf_counter()
        out = self.generate(question, result.chunks, strategy)
        generation_ms = (time.perf_counter() - t1) * 1000
        response.answer = out["answer"]
        response.reasoning, response.branches, response.llm_calls = out["reasoning"], out["branches"], out["llm_calls"]
        response.citations, response.invalid_citations = extract_citations(out["answer"], len(result.chunks))
        response.refused = is_refusal(out["answer"])
        response.timings = {"retrieval_ms": round(retrieval_ms, 1), "generation_ms": round(generation_ms, 1),
                            "total_ms": round(retrieval_ms + generation_ms, 1)}
        return response

    # ---- the same pipeline expressed as one LCEL chain ------------------------------------
    def as_lcel_chain(self, strategy: str = "zero_shot") -> Runnable:
        """question -> {"answer", "chunks"} using only LCEL building blocks.

        (No timing / fallback logic - this is the "textbook" version for explaining
        the architecture; `answer()` is the instrumented version used by the app.)
        """
        llm = self._require_llm()
        retrieve = RunnableLambda(lambda q: self.retrieve(q).chunks)
        return (
            {"question": RunnablePassthrough(), "chunks": retrieve}
            | RunnablePassthrough.assign(context=lambda x: format_context(x["chunks"]))
            | RunnablePassthrough.assign(answer=STRATEGY_PROMPTS[strategy] | llm | StrOutputParser())
        )


def base_llm_answer(question: str, llm: BaseChatModel) -> dict:
    """The 'before' side: the same LLM with no retrieved context."""
    t0 = time.perf_counter()
    answer = (BASE_LLM | llm | StrOutputParser()).invoke({"question": question}).strip()
    ms = (time.perf_counter() - t0) * 1000
    return {"answer": answer, "refused": is_refusal(answer), "generation_ms": round(ms, 1),
            "total_ms": round(ms, 1)}
