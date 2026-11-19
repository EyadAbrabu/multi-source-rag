"""Step 4 - evaluation.

No LLM needed (works before you add the API key):
    python eval/evaluate.py --calibrate          # relevance threshold per embedding model
    python eval/evaluate.py --compare-search     # similarity vs semantic vs keyword vs hybrid on the real index

Needs the LLM (OPENAI_API_KEY in .env):
    python eval/evaluate.py                      # RAG (all prompt strategies) vs base LLM
    python eval/evaluate.py --strategies zero_shot few_shot --limit 10
    python eval/evaluate.py --judge              # + LLM-as-judge: faithfulness, relevance, hallucinations

Results go to results/eval/. Every answer is saved (rows.csv) so you can read
the success and failure cases yourself for the presentation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import config  # noqa: E402
from src import plotting  # noqa: E402
from src.chain import RAGPipeline, base_llm_answer, format_context  # noqa: E402
from src.evaluation import fact_coverage, load_questions, matches_facts, retrieval_scores  # noqa: E402
from src.llm import get_llm, llm_status  # noqa: E402
from src.retrieval import Retriever  # noqa: E402
from src.vectorstore import list_built_models  # noqa: E402


def out_dir() -> Path:
    path = config.RESULTS_DIR / "eval"
    path.mkdir(parents=True, exist_ok=True)
    return path


# Extra off-topic questions used ONLY to calibrate the relevance threshold.
CALIBRATION_NEGATIVES = [
    "How do I bake sourdough bread at home?", "What is the tallest mountain in Africa?",
    "Who wrote the novel Pride and Prejudice?", "How many players are on a basketball team?",
    "What is the best way to learn to play the guitar?", "When did the Roman Empire fall?",
    "What causes the seasons on Earth?", "How do I change a flat tyre on a bicycle?",
    "What is the population of Tokyo?", "Which vitamins are found in oranges?",
    "How do vaccines train the immune system?", "What are the rules of chess castling?",
]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def indexed_source_ids(retriever: Retriever) -> set[str]:
    metas = retriever.collection.get(include=["metadatas"])["metadatas"]
    return {m.get("source_id") for m in metas if m}


def select_questions(retriever: Retriever, limit: int | None = None) -> list[dict]:
    indexed = indexed_source_ids(retriever)
    questions, skipped = [], []
    for q in load_questions():
        if q["category"] == "in_kb" and not set(q["expected_sources"]) & indexed:
            skipped.append(q["id"])
            continue
        questions.append(q)
    if skipped:
        print(f"Skipping {len(skipped)} questions whose sources were not downloaded: {', '.join(skipped)}")
    return questions[:limit] if limit else questions


def pct(x) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.0f}%"


# --------------------------------------------------------------------------------------
# 1. Threshold calibration (no LLM)
# --------------------------------------------------------------------------------------
def calibrate(models: list[str]) -> dict:
    """Pick, per embedding model, the similarity cut-off that best separates
    answerable questions from off-topic ones (maximum balanced accuracy)."""
    results, strip = {}, {}
    for model in models:
        try:
            retriever = Retriever(model, threshold=0.0)
            questions = select_questions(retriever)
            pos = [retriever.best_vector_score(q["question"]) for q in questions if q["category"] == "in_kb"]
            neg = [retriever.best_vector_score(q["question"]) for q in questions if q["category"] == "out_of_kb"]
            neg += [retriever.best_vector_score(q) for q in CALIBRATION_NEGATIVES]
        except Exception as exc:   # e.g. an API model without credit - skip it, keep the others
            print(f"  {model:12} skipped: {type(exc).__name__}: {str(exc)[:160]}")
            continue
        if not pos:
            print(f"  {model:12} skipped: no answerable questions in this index")
            continue
        candidates = sorted(set(pos + neg))
        best_t, best_acc = config.EMBEDDING_MODELS[model]["threshold"], -1.0
        for lo, hi in zip(candidates, candidates[1:]):
            t = (lo + hi) / 2
            acc = 0.5 * np.mean([s >= t for s in pos]) + 0.5 * np.mean([s < t for s in neg])
            if acc > best_acc + 1e-9:
                best_t, best_acc = t, acc
        results[model] = {"threshold": round(float(best_t), 4), "balanced_accuracy": round(float(best_acc), 3),
                          "answerable_min": round(min(pos), 3), "answerable_mean": round(float(np.mean(pos)), 3),
                          "offtopic_max": round(max(neg), 3), "offtopic_mean": round(float(np.mean(neg)), 3),
                          "n_answerable": len(pos), "n_offtopic": len(neg)}
        strip[model] = (pos, neg, best_t)
        print(f"  {model:12} threshold={best_t:.3f}  balanced acc={best_acc:.2f}  "
              f"answerable mean={np.mean(pos):.2f}  off-topic mean={np.mean(neg):.2f}")

    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.THRESHOLDS_FILE.write_text(json.dumps(results, indent=2))
    _plot_calibration(strip, out_dir() / "threshold_calibration.png")
    print(f"Saved {config.THRESHOLDS_FILE} (the app and the RAG chain now use these thresholds)")
    return results


def _plot_calibration(strip: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    plotting.apply_style()
    fig, ax = plt.subplots(figsize=(1.6 * len(strip) + 3, 4.5))
    rng = np.random.default_rng(0)
    for i, (model, (pos, neg, t)) in enumerate(strip.items()):
        ax.scatter(i - 0.12 + rng.uniform(-0.05, 0.05, len(pos)), pos, s=22, color=plotting.SERIES[0],
                   label="answerable (in KB)" if i == 0 else None, zorder=3)
        ax.scatter(i + 0.12 + rng.uniform(-0.05, 0.05, len(neg)), neg, s=22, color=plotting.SERIES[1],
                   label="off-topic / not in KB" if i == 0 else None, zorder=3)
        ax.hlines(t, i - 0.3, i + 0.3, color=plotting.INK, linewidth=2, zorder=4,
                  label="chosen threshold" if i == 0 else None)
    ax.set_xticks(range(len(strip)), list(strip))
    ax.set_ylabel("best chunk cosine similarity")
    ax.set_title("Relevance threshold calibration", pad=24)
    ax.text(0, 1.012, "below the line -> answer \"I don't know\" without calling the LLM", transform=ax.transAxes,
            color=plotting.INK_2, fontsize=10, va="bottom")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    plotting.save(fig, path)


# --------------------------------------------------------------------------------------
# 2. Search method comparison on the real (HNSW) index (no LLM)
# --------------------------------------------------------------------------------------
def compare_search(model: str, k: int) -> pd.DataFrame:
    retriever = Retriever(model)
    questions = select_questions(retriever)
    rows = []
    for mode in config.SEARCH_MODES:
        per_q, empty_out, latencies = [], [], []
        for q in questions:
            res = retriever.search(q["question"], mode=mode, k=k)
            latencies.append(res.seconds * 1000)
            if q["category"] == "in_kb":
                ranked = [(c.metadata, c.document.page_content) for c in res.chunks]
                per_q.append(retrieval_scores(ranked, q, ks=(1, 3, k)))
            else:
                empty_out.append(len(res.chunks) == 0)
        df = pd.DataFrame(per_q)
        rows.append({"mode": mode, "hit@1": df["hit@1"].mean(), "hit@3": df["hit@3"].mean(),
                     f"hit@{k}": df[f"hit@{k}"].mean(), f"fact_hit@{k}": df.get(f"fact_hit@{k}", pd.Series()).mean(),
                     "mrr": df["rr"].mean(), "out_of_kb_empty": np.mean(empty_out) if empty_out else None,
                     "mean_ms": float(np.mean(latencies))})
        print(f"  {mode:10} hit@1={rows[-1]['hit@1']:.2f} hit@{k}={rows[-1][f'hit@{k}']:.2f} "
              f"mrr={rows[-1]['mrr']:.2f} {rows[-1]['mean_ms']:.1f} ms")
    out = pd.DataFrame(rows).round(3)
    out.to_csv(out_dir() / f"search_modes_{model}.csv", index=False)
    (out_dir() / f"search_modes_{model}.md").write_text(
        f"# Search methods on the {model} index (k={k})\n\n" + out.to_markdown(index=False)
        + "\n\nout_of_kb_empty = share of out-of-KB questions for which the search returned nothing "
          "(only the semantic mode applies a relevance threshold).\n")
    plotting.grouped_bars(list(out["mode"]), {"hit@1": list(out["hit@1"]), f"hit@{k}": list(out[f"hit@{k}"]),
                                              "MRR": list(out["mrr"])},
                          f"Search methods compared ({model} index)", "score (higher is better)",
                          out_dir() / f"search_modes_{model}.png", subtitle=f"{len(per_q)} answerable questions")
    return out


# --------------------------------------------------------------------------------------
# 3. LLM evaluation
# --------------------------------------------------------------------------------------
class JudgeScores(BaseModel):
    """Scores from 1 to 5 (kept as plain ints: strict JSON-schema modes reject min/max constraints)."""
    correctness: int = Field(description="1-5: 1 = wrong or contradicts the reference, 5 = fully correct")
    faithfulness: int = Field(description="1-5: 1 = mostly unsupported by the passages, 5 = every claim is "
                                          "supported by the passages (use 3 if no passages were given)")
    relevance: int = Field(description="1-5: 1 = does not address the question, 5 = directly answers it")
    unsupported_claims: list[str] = Field(description="claims in the answer that the passages do not support "
                                                      "(empty list if none)")


JUDGE_PROMPT = """You are grading an answer from a question-answering system.

Question: {question}
Reference answer: {reference}
Retrieved passages given to the system:
{context}

System answer:
{answer}

Grade correctness against the reference answer, faithfulness against the passages (if no passages were
given, set faithfulness to 3 and list nothing as unsupported), and relevance to the question."""


def judge_answer(judge, question: dict, answer: str, context: str) -> dict:
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_template(JUDGE_PROMPT)
    try:
        scores = (prompt | judge.with_structured_output(JudgeScores, method="function_calling")).invoke({
            "question": question["question"], "reference": question.get("reference_answer", ""),
            "context": context or "(none - this system answers without retrieval)", "answer": answer})
        return {"judge_correctness": scores.correctness, "judge_faithfulness": scores.faithfulness,
                "judge_relevance": scores.relevance, "judge_unsupported": len(scores.unsupported_claims),
                "judge_unsupported_claims": " | ".join(scores.unsupported_claims)}
    except Exception as exc:
        return {"judge_error": str(exc)[:200]}


def check_llm(llm) -> bool:
    """One tiny request first, so a missing credit / wrong key gives one clear message."""
    try:
        llm.invoke("Reply with the single word OK.")
        return True
    except Exception as exc:
        text = str(exc)
        print(f"\nThe LLM request failed: {type(exc).__name__}: {text[:300]}")
        if "429" in text or "quota" in text.lower() or "credit" in text.lower():
            print("-> Your OpenAI account has no credit left. Add some at "
                  "https://platform.openai.com/settings/organization/billing and run this again.")
        elif "401" in text or "api key" in text.lower():
            print("-> The API key in .env is not accepted. Check it for typos or spaces.")
        return False


def run_llm_eval(args) -> bool:
    llm = get_llm()
    if not check_llm(llm):
        return False
    retriever = Retriever(args.model)
    pipe = RAGPipeline(retriever, llm, mode=args.mode, k=args.k, use_threshold_fallback=False)
    questions = select_questions(retriever, args.limit)
    judge = get_llm() if args.judge else None
    strategies = args.strategies
    print(f"Evaluating {len(questions)} questions × ({len(strategies)} RAG strategies"
          f"{' + base LLM' if not args.no_base else ''}) · model={args.model} mode={args.mode} k={args.k} "
          f"threshold={retriever.threshold:.3f}")
    rows = []
    t_start = time.perf_counter()
    for qi, q in enumerate(questions, 1):
        facts = q.get("facts") or []
        base_row = {"id": q["id"], "category": q["category"], "subtype": q.get("subtype", ""),
                    "question": q["question"]}
        if not args.no_base:
            b = base_llm_answer(q["question"], llm)
            row = {**base_row, "system": "base LLM", "answer": b["answer"], "refused": b["refused"],
                   "retrieval_ms": 0.0, "generation_ms": b["generation_ms"], "total_ms": b["total_ms"], "llm_calls": 1}
            if judge and not b["refused"]:
                row.update(judge_answer(judge, q, b["answer"], ""))
            rows.append(row)
        for strategy in strategies:
            r = pipe.answer(q["question"], strategy=strategy)
            refused = r.refused or r.below_threshold            # pipeline with the retrieval-level fallback
            final = config.IDK_PHRASE if r.below_threshold else r.answer
            ranked = [(c.metadata, c.document.page_content) for c in r.chunks]
            ret = retrieval_scores(ranked, q, ks=(1, args.k)) if q["category"] == "in_kb" else {}
            row = {**base_row, "system": f"RAG · {strategy}", "answer": final, "raw_llm_answer": r.answer,
                   "refused": refused, "prompt_refused": r.refused, "below_threshold": r.below_threshold,
                   "best_score": round(r.best_vector_score or 0, 4), "n_citations": len(r.citations),
                   "invalid_citations": len(r.invalid_citations), "retrieved_sources": ", ".join(c.source_id for c in r.chunks),
                   f"hit@{args.k}": ret.get(f"hit@{args.k}"), "retrieval_ms": r.timings["retrieval_ms"],
                   "generation_ms": r.timings["generation_ms"], "total_ms": r.timings["total_ms"],
                   "llm_calls": r.llm_calls}
            if judge and not refused:
                row.update(judge_answer(judge, q, final, format_context(r.chunks)))
            rows.append(row)
        for row in rows[-(len(strategies) + (0 if args.no_base else 1)):]:
            answered = not row["refused"]
            row["fact_coverage"] = round(fact_coverage(row["answer"], facts), 2) if q["category"] == "in_kb" else None
            row["correct"] = bool(q["category"] == "in_kb" and answered and matches_facts(row["answer"], facts))
            row["wrong_answer"] = bool(q["category"] == "in_kb" and answered and not row["correct"])
        print(f"  [{qi}/{len(questions)}] {q['id']} done ({time.perf_counter() - t_start:.0f}s)")

    tag = f"{args.model}_{args.mode}_k{args.k}"
    df = pd.DataFrame(rows)
    df.to_csv(out_dir() / f"rows_{tag}.csv", index=False)
    summary = summarize(df, args.k)
    summary.to_csv(out_dir() / f"summary_{tag}.csv", index=False)
    write_report(df, summary, tag, args)
    plot_eval(summary, tag)
    print(summary.to_string(index=False))
    print(f"\nSaved to {out_dir()} (report_{tag}.md has the tables and the failure cases)")
    return True


def summarize(df: pd.DataFrame, k: int) -> pd.DataFrame:
    out = []
    for system, g in df.groupby("system", sort=False):
        ink, outk = g[g.category == "in_kb"], g[g.category == "out_of_kb"]
        trap = outk[outk.subtype == "trap"]
        rag = system.startswith("RAG")
        answered_in = ink[~ink.refused]
        row = {
            "system": system,
            "accuracy_in_kb": ink.correct.mean(),
            "wrong_answer_rate_in_kb": ink.wrong_answer.mean(),
            "false_refusal_rate_in_kb": ink.refused.mean(),
            "refusal_rate_out_of_kb": outk.refused.mean() if len(outk) else np.nan,
            "trap_answer_rate": (~trap.refused).mean() if len(trap) else np.nan,
            "citation_rate": (answered_in.n_citations > 0).mean() if rag and len(answered_in) else np.nan,
            "invalid_citation_rate": (g[~g.refused].invalid_citations > 0).mean() if rag else np.nan,
            f"retrieval_hit@{k}": ink[f"hit@{k}"].mean() if rag else np.nan,
            "mean_total_ms": g.total_ms.mean(), "p95_total_ms": g.total_ms.quantile(0.95),
            "mean_retrieval_ms": g.retrieval_ms.mean(), "mean_generation_ms": g.generation_ms.mean(),
            "mean_llm_calls": g.llm_calls.mean(),
        }
        if "judge_correctness" in g:
            judged = g.dropna(subset=["judge_correctness"])
            row.update({"judge_correctness": judged.judge_correctness.mean(),
                        "judge_faithfulness": judged.judge_faithfulness.mean() if rag else np.nan,
                        "judge_relevance": judged.judge_relevance.mean(),
                        "hallucination_rate": ((judged.judge_faithfulness <= 2) | (judged.judge_unsupported > 0)).mean()
                        if rag else ((judged.category == "in_kb") & (judged.judge_correctness <= 2)).mean()})
        out.append(row)
    return pd.DataFrame(out).round(3)


def write_report(df: pd.DataFrame, summary: pd.DataFrame, tag: str, args) -> None:
    lines = [f"# Evaluation report - {tag}", "",
             f"LLM: {config.LLM_PROVIDER} / {config.OPENAI_MODEL if config.LLM_PROVIDER == 'openai' else config.OLLAMA_MODEL}  ",
             f"Embedding model: {args.model} · search mode: {args.mode} · k={args.k}", "",
             "## Summary", "", summary.to_markdown(index=False), "",
             "Definitions: accuracy = answer contains all key facts; wrong answer = answered but missing key facts "
             "(possible hallucination - read it!); false refusal = said \"I don't know\" although the answer was in "
             "the documents; refusal out-of-KB = correctly said \"I don't know\"; trap answer = gave an answer to an "
             "unanswerable question.", "", "## Failure cases (for the 'success/failure analysis' slide)", ""]
    failures = df[(df.wrong_answer) | ((df.category == "in_kb") & df.refused) |
                  ((df.subtype == "trap") & ~df.refused)]
    for _, r in failures.head(40).iterrows():
        kind = ("false refusal" if r.refused else "wrong/incomplete answer") if r.category == "in_kb" else "answered a trap question"
        lines += [f"### {r['id']} · {r['system']} · {kind}", f"**Q:** {r['question']}  ", f"**A:** {r['answer']}  "]
        if isinstance(r.get("retrieved_sources"), str):
            lines.append(f"Retrieved: {r['retrieved_sources']} (best score {r.get('best_score')})")
        lines.append("")
    lines += ["## Example successes", ""]
    for _, r in df[df.correct & df.system.str.startswith("RAG")].head(6).iterrows():
        lines += [f"**{r['id']} · {r['system']}** - {r['question']}  ", f"> {r['answer']}", ""]
    (out_dir() / f"report_{tag}.md").write_text("\n".join(lines), encoding="utf-8")


def plot_eval(summary: pd.DataFrame, tag: str) -> None:
    systems = list(summary.system)
    plotting.grouped_bars(
        systems,
        {"accuracy (in KB)": list(summary.accuracy_in_kb.fillna(0)),
         "wrong answers (in KB)": list(summary.wrong_answer_rate_in_kb.fillna(0)),
         "correct \"I don't know\" (out of KB)": list(summary.refusal_rate_out_of_kb.fillna(0))},
        "RAG vs base LLM", "share of questions", out_dir() / f"quality_{tag}.png", subtitle=tag)
    plotting.grouped_bars(
        systems, {"retrieval": list(summary.mean_retrieval_ms / 1000), "generation": list(summary.mean_generation_ms / 1000)},
        "Response time per question", "seconds (mean)", out_dir() / f"latency_{tag}.png", ylim=None, subtitle=tag)


# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=config.DEFAULT_EMBEDDING)
    parser.add_argument("--mode", default=config.DEFAULT_SEARCH_MODE, choices=config.SEARCH_MODES)
    parser.add_argument("--k", type=int, default=config.DEFAULT_K)
    parser.add_argument("--strategies", nargs="+", default=config.PROMPT_STRATEGIES, choices=config.PROMPT_STRATEGIES)
    parser.add_argument("--no-base", action="store_true", help="skip the base LLM (no retrieval) answers")
    parser.add_argument("--judge", action="store_true", help="LLM-as-judge scoring (section E)")
    parser.add_argument("--limit", type=int, help="only the first N questions (quick test)")
    parser.add_argument("--calibrate", action="store_true", help="only calibrate thresholds (no LLM)")
    parser.add_argument("--compare-search", action="store_true", help="only compare search modes (no LLM)")
    args = parser.parse_args()

    built = list_built_models()
    if not built:
        print("No index found. Run  python ingest.py  first.")
        return
    if args.model not in built:
        print(f"No index for '{args.model}'. Built: {built}")
        return
    if args.calibrate:
        calibrate(built)
        return
    if args.compare_search:
        compare_search(args.model, args.k)
        return
    ok, reason = llm_status()
    if not ok:
        print(f"LLM not available: {reason}\nRunning the parts that do not need an LLM instead.\n")
        print("Threshold calibration:")
        calibrate(built)
        print("\nSearch method comparison:")
        compare_search(args.model, args.k)
        return
    if not run_llm_eval(args):
        sys.exit(1)


if __name__ == "__main__":
    main()
