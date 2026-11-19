"""Chunking strategies.

Three strategies are implemented so the group can compare them:

1. Recursive character splitting (LangChain `RecursiveCharacterTextSplitter`)
   Tries to cut at paragraph -> line -> sentence -> word boundaries, in that
   order, so chunks rarely end mid-sentence. Used for PDFs and web pages.

2. Timestamp-aware transcript chunking (our own, for videos)
   Groups consecutive transcript segments up to `chunk_size` characters and
   records the start time, so each chunk can be cited as "video @ 03:15".

3. Semantic chunking (our own implementation of the idea popularised by
   Greg Kamradt / LangChain's experimental SemanticChunker)
   Embeds every sentence (with its neighbours), measures the cosine distance
   between consecutive sentences, and starts a new chunk where the distance
   jumps above a percentile threshold - i.e. where the *topic changes*. This is
   the chunking method that uses embeddings itself, which fits our subject.

Sizes are in characters (roughly 4 characters per token for English).
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def format_timestamp(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _clean_metadata(meta: dict) -> dict:
    """Drop in-memory-only fields (lists) - Chroma metadata must be scalar values."""
    return {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))}


def _assign_ids(chunks: list[Document]) -> list[Document]:
    """Give every chunk a stable, readable id: <source_id>:<n>."""
    counters: dict[str, int] = defaultdict(int)
    for chunk in chunks:
        sid = chunk.metadata["source_id"]
        chunk.metadata["chunk_index"] = counters[sid]
        chunk.metadata["chunk_id"] = f"{sid}:{counters[sid]}"
        chunk.metadata["n_chars"] = len(chunk.page_content)
        counters[sid] += 1
    return chunks


# --------------------------------------------------------------------------------------
# 1. Recursive character splitting
# --------------------------------------------------------------------------------------
def split_recursive(docs: Iterable[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        keep_separator="end",      # keep the full stop with the sentence it ends
        add_start_index=True,      # character offset of the chunk inside its page
    )
    chunks = []
    for doc in docs:
        base = _clean_metadata(doc.metadata)
        for piece in splitter.split_documents([Document(page_content=doc.page_content, metadata=base)]):
            if len(piece.page_content.strip()) < 30:
                continue           # drop fragments such as a lone figure label
            piece.metadata.update(
                {"chunker": "recursive", "chunk_size": chunk_size, "chunk_overlap": chunk_overlap}
            )
            chunks.append(piece)
    return chunks


# --------------------------------------------------------------------------------------
# 2. Transcript chunking (videos)
# --------------------------------------------------------------------------------------
def _time_metadata(doc: Document, start: float, end: float) -> dict:
    meta = _clean_metadata(doc.metadata)
    meta.update({"start_time": round(start, 1), "end_time": round(end, 1),
                 "timestamp": format_timestamp(start)})
    if meta.get("source"):
        sep = "&" if "?" in meta["source"] else "?"
        meta["source"] = f"{meta['source']}{sep}t={int(start)}s"
    return meta


def split_transcript(doc: Document, chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Group consecutive caption segments into ~chunk_size character windows.

    Overlap is achieved by stepping back whole segments until ~chunk_overlap
    characters are repeated, so a sentence spoken across a boundary appears
    complete in at least one chunk.
    """
    segments = doc.metadata.get("segments") or []
    chunks: list[Document] = []
    i = 0
    while i < len(segments):
        j, length = i, 0
        while j < len(segments) and (length == 0 or length + len(segments[j]["text"]) + 1 <= chunk_size):
            length += len(segments[j]["text"]) + 1
            j += 1
        window = segments[i:j]
        text = " ".join(s["text"] for s in window)
        end = window[-1]["start"] + window[-1].get("duration", 0.0)
        meta = _time_metadata(doc, window[0]["start"], end)
        meta.update({"chunker": "transcript", "chunk_size": chunk_size, "chunk_overlap": chunk_overlap})
        chunks.append(Document(page_content=text, metadata=meta))
        if j >= len(segments):
            break
        if chunk_overlap <= 0:
            i = j
            continue
        k, back = j, 0
        while k > i + 1 and back < chunk_overlap:     # k > i+1 guarantees progress
            k -= 1
            back += len(segments[k]["text"]) + 1
        i = k
    return chunks


# --------------------------------------------------------------------------------------
# 3. Semantic chunking
# --------------------------------------------------------------------------------------
def _units_for(doc: Document) -> list[dict]:
    """Break a document into small units (sentences, or caption groups for videos)."""
    if doc.metadata.get("doc_type") == "video" and doc.metadata.get("segments"):
        units, buf, start = [], [], None
        for seg in doc.metadata["segments"]:
            start = seg["start"] if start is None else start
            buf.append(seg["text"])
            if sum(len(t) for t in buf) >= 120:
                units.append({"text": " ".join(buf), "start": start, "end": seg["start"] + seg.get("duration", 0)})
                buf, start = [], None
        if buf:
            last = doc.metadata["segments"][-1]
            units.append({"text": " ".join(buf), "start": start, "end": last["start"] + last.get("duration", 0)})
        return units
    units = []
    for block in doc.page_content.split("\n"):
        for sentence in _SENTENCE_SPLIT.split(block):
            if sentence.strip():
                units.append({"text": sentence.strip()})
    return units


def split_semantic(
    docs: Iterable[Document],
    embeddings: Embeddings,
    breakpoint_percentile: float = 90.0,
    min_chars: int = 200,
    max_chars: int = 1500,
) -> list[Document]:
    """Split where consecutive sentences are semantically far apart.

    For each sentence we embed a small window (previous + current + next
    sentence) - single sentences are too short to embed reliably. A breakpoint
    is placed where the cosine distance between neighbouring windows is in the
    top (100 - breakpoint_percentile)% of distances for that document.
    `min_chars`/`max_chars` stop chunks from becoming tiny or huge.
    """
    chunks: list[Document] = []
    for doc in docs:
        units = _units_for(doc)
        if not units:
            continue
        if len(units) < 3:
            groups = [units]
        else:
            windows = [" ".join(u["text"] for u in units[max(0, i - 1): i + 2]) for i in range(len(units))]
            vecs = np.asarray(embeddings.embed_documents(windows), dtype=np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
            distances = 1.0 - np.sum(vecs[:-1] * vecs[1:], axis=1)
            threshold = float(np.percentile(distances, breakpoint_percentile))
            groups, current, size = [], [units[0]], len(units[0]["text"])
            for idx in range(1, len(units)):
                unit = units[idx]
                topic_shift = distances[idx - 1] > threshold and size >= min_chars
                too_big = size + len(unit["text"]) + 1 > max_chars
                if topic_shift or too_big:
                    groups.append(current)
                    current, size = [], 0
                current.append(unit)
                size += len(unit["text"]) + 1
            groups.append(current)

        for group in groups:
            text = " ".join(u["text"] for u in group)
            if len(text) < 30:
                continue
            if "start" in group[0]:
                meta = _time_metadata(doc, group[0]["start"], group[-1]["end"])
            else:
                meta = _clean_metadata(doc.metadata)
            meta.update({"chunker": "semantic", "chunk_size": max_chars, "chunk_overlap": 0,
                         "breakpoint_percentile": breakpoint_percentile})
            chunks.append(Document(page_content=text, metadata=meta))
    return chunks


# --------------------------------------------------------------------------------------
# Dispatcher
# --------------------------------------------------------------------------------------
def chunk_documents(
    docs_by_type: dict[str, list[Document]],
    chunking: dict[str, dict[str, int]] | None = None,
    method: str = "recursive",
    embeddings: Embeddings | None = None,
) -> list[Document]:
    """Chunk every document type with its own settings.

    `chunking` maps doc type -> {"chunk_size": .., "chunk_overlap": ..};
    missing types fall back to config.DEFAULT_CHUNKING.
    `method` is "recursive" (videos always use the transcript chunker) or
    "semantic" (needs an `embeddings` model).
    """
    chunking = {**config.DEFAULT_CHUNKING, **(chunking or {})}
    chunks: list[Document] = []
    for doc_type, docs in docs_by_type.items():
        if not docs:
            continue
        if method == "semantic":
            if embeddings is None:
                raise ValueError("semantic chunking needs an embeddings model")
            max_chars = chunking[doc_type]["chunk_size"]
            chunks.extend(split_semantic(docs, embeddings, max_chars=max(max_chars, 400)))
            continue
        cfg = chunking[doc_type]
        if doc_type == "video":
            for doc in docs:
                chunks.extend(split_transcript(doc, cfg["chunk_size"], cfg["chunk_overlap"]))
        else:
            chunks.extend(split_recursive(docs, cfg["chunk_size"], cfg["chunk_overlap"]))
    return _assign_ids(chunks)


def chunk_stats(chunks: list[Document]) -> dict:
    """Summary numbers for reports: count and length distribution per document type."""
    by_type: dict[str, list[int]] = defaultdict(list)
    for c in chunks:
        by_type[c.metadata.get("doc_type", "?")].append(len(c.page_content))
    stats = {}
    for doc_type, lengths in by_type.items():
        arr = np.array(lengths)
        stats[doc_type] = {
            "n_chunks": int(arr.size), "mean_chars": round(float(arr.mean()), 1),
            "min_chars": int(arr.min()), "max_chars": int(arr.max()),
        }
    stats["total"] = sum(v["n_chunks"] for v in stats.values())
    return stats
