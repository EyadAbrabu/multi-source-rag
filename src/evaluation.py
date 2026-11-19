"""Shared evaluation helpers (used by experiments/ and eval/).

Two kinds of measurement:

Retrieval quality (no LLM needed)
    hit@k        - fraction of questions where at least one of the top-k chunks
                   comes from an expected source document
    MRR          - mean reciprocal rank of the first relevant chunk (1.0 = always rank 1)
    fact_hit@k   - stricter: a top-k chunk literally contains the key facts

Answer quality (needs the LLM)
    correct      - the answer contains every key fact (each fact may have synonyms)
    refusal      - the answer is the "I don't know" sentence
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from statistics import mean

import config


# --------------------------------------------------------------------------------------
# Test questions
# --------------------------------------------------------------------------------------
def load_questions(path: Path | None = None, include_synthetic: bool = False) -> list[dict]:
    path = Path(path or config.TEST_QUERIES_FILE)
    questions = json.loads(path.read_text(encoding="utf-8"))["questions"]
    if include_synthetic and config.SYNTHETIC_QUERIES_FILE.exists():
        questions += json.loads(config.SYNTHETIC_QUERIES_FILE.read_text(encoding="utf-8"))["questions"]
    return questions


def answerable(questions: list[dict], indexed_sources: set[str]) -> list[dict]:
    """In-knowledge-base questions whose expected source was actually indexed.

    If a download failed, its questions cannot be answered, and counting them
    would unfairly punish retrieval - so they are skipped (and reported).
    """
    return [q for q in questions if q["category"] == "in_kb"
            and set(q.get("expected_sources", [])) & indexed_sources]


# --------------------------------------------------------------------------------------
# Text matching
# --------------------------------------------------------------------------------------
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("−", "-").replace("–", "-").replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)       # 12,288 -> 12288
    return re.sub(r"\s+", " ", text)


def fact_coverage(text: str, facts: list[list[str]]) -> float:
    """Fraction of fact groups found in `text`. Each group lists acceptable alternatives."""
    if not facts:
        return 1.0
    t = normalize(text)
    found = sum(1 for group in facts if any(normalize(alt) in t for alt in group))
    return found / len(facts)


def matches_facts(text: str, facts: list[list[str]]) -> bool:
    return fact_coverage(text, facts) == 1.0


def contains_evidence(chunk_text: str, evidence: str, min_overlap: float = 0.7) -> bool:
    """For synthetic questions: does the chunk contain (most of) the evidence sentence?"""
    ev = set(re.findall(r"[a-z0-9]+", normalize(evidence)))
    if not ev:
        return False
    ch = set(re.findall(r"[a-z0-9]+", normalize(chunk_text)))
    return len(ev & ch) / len(ev) >= min_overlap


# --------------------------------------------------------------------------------------
# Retrieval metrics
# --------------------------------------------------------------------------------------
def is_relevant(chunk_meta: dict, chunk_text: str, question: dict) -> bool:
    if question.get("evidence"):                       # synthetic question: exact passage known
        return (chunk_meta.get("source_id") == question["expected_sources"][0]
                and contains_evidence(chunk_text, question["evidence"]))
    return chunk_meta.get("source_id") in set(question.get("expected_sources", []))


def retrieval_scores(retrieved: list[tuple[dict, str]], question: dict, ks=(1, 3, 5)) -> dict:
    """Metrics for one question. `retrieved` = ranked list of (metadata, text)."""
    relevant = [is_relevant(m, t, question) for m, t in retrieved]
    first = next((i + 1 for i, r in enumerate(relevant) if r), None)
    out = {"rr": 1.0 / first if first else 0.0, "first_relevant_rank": first}
    facts = question.get("facts") or []
    for k in ks:
        out[f"hit@{k}"] = float(any(relevant[:k]))
        if facts and not question.get("evidence"):
            out[f"fact_hit@{k}"] = float(any(matches_facts(t, facts) for _, t in retrieved[:k]))
    return out


def aggregate(rows: list[dict], keys: list[str] | None = None) -> dict:
    """Mean of each numeric metric across questions."""
    if not rows:
        return {}
    keys = keys or [k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        if vals:
            out[k if k != "rr" else "mrr"] = round(mean(vals), 4)
    out["n_questions"] = len(rows)
    return out
