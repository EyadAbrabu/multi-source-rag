"""Optional: generate extra retrieval-test questions with the LLM (needs OPENAI_API_KEY).

    python eval/generate_synthetic_questions.py --n 60
    python experiments/chunking_experiment.py --synthetic       # then use them

21 hand-written questions are a small sample, so differences between chunk sizes
or embedding models can be noise. This script samples random "evidence"
sentences from the documents and asks the LLM to write a question that the
sentence answers - paraphrased, so keyword overlap alone cannot find it. A
retrieved chunk counts as correct when it contains that evidence sentence.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402

import config  # noqa: E402
from src.llm import get_llm  # noqa: E402
from src.loaders import load_documents  # noqa: E402

PROMPT = ChatPromptTemplate.from_template(
    "Here is one sentence from the document \"{title}\":\n\n\"{sentence}\"\n\n"
    "Write ONE specific question that this sentence answers. The question must make sense to someone who "
    "has not seen the sentence, must be answerable from the sentence alone, and must NOT copy more than "
    "three consecutive words from it (paraphrase). If the sentence contains no answerable fact, reply SKIP.\n"
    "Question:")


def candidate_sentences(docs_by_type, per_doc: int, rng: random.Random) -> list[dict]:
    out = []
    for docs in docs_by_type.values():
        by_source: dict[str, list] = {}
        for d in docs:
            by_source.setdefault(d.metadata["source_id"], []).append(d)
        for source_id, pages in by_source.items():
            sentences = []
            for d in pages:
                for s in re.split(r"(?<=[.!?])\s+", d.page_content):
                    s = s.strip()
                    if 80 <= len(s) <= 300 and len(re.findall(r"[a-zA-Z]{3,}", s)) >= 10 and "et al" not in s:
                        sentences.append((s, d.metadata))
            for s, meta in rng.sample(sentences, min(per_doc, len(sentences))):
                out.append({"sentence": s, "source_id": source_id, "title": meta.get("title", source_id)})
    rng.shuffle(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=60, help="number of questions to generate")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    docs = load_documents()
    n_sources = sum(len({d.metadata["source_id"] for d in v}) for v in docs.values())
    candidates = candidate_sentences(docs, per_doc=max(2, args.n // max(n_sources, 1) + 1), rng=rng)
    chain = PROMPT | get_llm() | StrOutputParser()
    questions = []
    for cand in candidates:
        if len(questions) >= args.n:
            break
        q = chain.invoke({"title": cand["title"], "sentence": cand["sentence"]}).strip().strip('"')
        if q.upper().startswith("SKIP") or len(q) < 15:
            continue
        questions.append({"id": f"s{len(questions) + 1:03d}", "category": "in_kb", "synthetic": True,
                          "question": q, "evidence": cand["sentence"], "expected_sources": [cand["source_id"]]})
        print(f"  {questions[-1]['id']} [{cand['source_id']}] {q}")
    config.SYNTHETIC_QUERIES_FILE.write_text(json.dumps({"questions": questions}, indent=1), encoding="utf-8")
    print(f"Saved {len(questions)} questions to {config.SYNTHETIC_QUERIES_FILE}")


if __name__ == "__main__":
    main()
