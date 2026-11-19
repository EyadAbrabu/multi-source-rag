"""Run the whole project end to end with one command.

    python run_all.py              # everything (LLM steps run only if OPENAI_API_KEY is set)
    python run_all.py --fast       # skip the slow parts (mpnet, 100k index benchmark -> 20k)
    python run_all.py --skip-download

Order:
  1. download_data.py                        -> data/raw/
  2. experiments/chunking_experiment.py      -> results/chunking/, results/best_chunking.json
  3. ingest.py --chunking best               -> chroma_db/ (one collection per embedding model)
  4. experiments/embedding_comparison.py     -> results/embeddings/
  5. experiments/visualize_embeddings.py     -> results/embeddings/*.png
  6. experiments/index_comparison.py         -> results/indexing/
  7. eval/evaluate.py --calibrate            -> results/calibrated_thresholds.json
  8. eval/evaluate.py --compare-search       -> results/eval/search_modes_*.png
  9. eval/evaluate.py [--judge]              -> results/eval/ (needs the API key)
A failing step is reported and the remaining steps still run.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import config
from src.embeddings import is_available

ROOT = Path(__file__).resolve().parent


def step(title: str, args: list[str]) -> bool:
    print(f"\n{'=' * 80}\n▶ {title}\n  $ python {' '.join(args)}\n{'=' * 80}", flush=True)
    t0 = time.perf_counter()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8:replace"}
    ok = subprocess.run([sys.executable, *args], cwd=ROOT, env=env).returncode == 0
    print(f"{'✓' if ok else '✗'} {title} ({time.perf_counter() - t0:.0f}s)")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--judge", action="store_true", help="also run the LLM-as-judge metrics")
    args = parser.parse_args()

    has_key = bool(os.getenv("OPENAI_API_KEY", "").strip())
    models = ["minilm", "bge-small", "wordllama", "lsa"] + ([] if args.fast else ["mpnet"])
    if not is_available("wordllama"):
        print("Note: WordLlama is not installed (no Python 3.14 build yet) - skipping that one model.")
        models.remove("wordllama")
    if has_key:
        models.append("openai-small")

    results = {}
    if not args.skip_download:
        results["download"] = step("Download knowledge base", ["download_data.py"])
    results["chunking"] = step("Chunking experiment", ["experiments/chunking_experiment.py", "--semantic"])
    results["ingest"] = step("Build vector index", ["ingest.py", "--chunking", "best", "--models", *models])
    results["embeddings"] = step("Embedding model comparison", ["experiments/embedding_comparison.py", "--models", *models])
    results["visualize"] = step("Embedding visualisations",
                                ["experiments/visualize_embeddings.py", "--models",
                                 *[m for m in ("minilm", "wordllama", "lsa") if m in models]])
    results["indexing"] = step("Index benchmark", ["experiments/index_comparison.py"] + (["--quick"] if args.fast else []))
    results["indexing_real"] = step("Index benchmark (real chunks)",
                                    ["experiments/index_comparison.py", "--real", "minilm", "--skip-chroma"])
    results["calibrate"] = step("Threshold calibration", ["eval/evaluate.py", "--calibrate"])
    results["search"] = step("Search method comparison", ["eval/evaluate.py", "--compare-search"])
    if has_key:
        results["eval"] = step("RAG vs base LLM evaluation", ["eval/evaluate.py"] + (["--judge"] if args.judge else []))
    else:
        print("\n(No OPENAI_API_KEY in .env - skipped the LLM evaluation. Add the key and run "
              "`python eval/evaluate.py`.)")

    print("\nSummary:")
    for name, ok in results.items():
        print(f"  {'✓' if ok else '✗'} {name}")
    print(f"\nResults: {config.RESULTS_DIR}\nApp:     streamlit run app.py")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
