# Small local demo corpus

This original fictional HTML fixture lets reviewers try ingestion without obtaining the university corpus. It is a smoke-test dataset, not a benchmark or a demonstration of PDF/video ingestion.

After installing the root requirements, run these commands from the repository root in PowerShell:

```powershell
$env:RAG_DATA_DIR = (Resolve-Path examples/demo).Path
$env:RAG_CHROMA_DIR = Join-Path (Get-Location) 'chroma_db/demo'
python ingest.py --models minilm
streamlit run app.py
```

Run both commands from the same shell. Do not run `download_data.py`: the HTML file is already supplied, and its deliberately invalid source URL is a fixture identifier.

Embedding-model weights may require an initial download. Generation still requires the configured OpenAI or Ollama provider; retrieval-only inspection does not require an LLM key.

Try questions such as:

- How many books may a member borrow? Expected evidence: four books for fourteen days.
- How long can I reserve a study room? Expected evidence: two hours per day.
- Is parking free? The corpus provides no answer; inspect the retrieved context and relevance-gate behaviour rather than assuming refusal is guaranteed.

The original evaluation queries do not apply to this fixture. An end-to-end run must be verified before claiming demo results.
