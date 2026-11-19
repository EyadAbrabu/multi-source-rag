# Reproducing the system and experiments

This protocol must be completed against the working system. No execution or evaluation has been performed on its private implementation during repository preparation.

1. Record the OS, Python version, hardware, and repository commit.
2. Identify direct runtime dependencies from imports and working package versions. Separate evaluation and development dependencies if appropriate.
3. Create a fresh virtual environment. Install the candidate requirements and resolve missing imports or incompatible integrations. Preserve a tested dependency lock or exact-version snapshot for the demonstrated platform.
4. Document credential variable names and required versus optional settings. Create `.env.example` only after confirming the names consumed by the code. Use empty values, never real tokens.
5. Provide a small synthetic or redistribution-approved corpus, plus source identifiers and content hashes where appropriate. Record acquisition dates for changing online sources without publishing private content.
6. Record cleaning, chunking, embedding, collection, HNSW, retrieval, relevance-gate, prompt, and generation settings. Record model revisions and seeds where supported.
7. Run ingestion from an empty index. Record the actual command, elapsed time, document counts, chunk counts, and output location. Confirm that repeated ingestion handles duplicates as intended.
8. Run the interface using its actual entry point. Check a supported question, an unsupported question, an empty knowledge base, and a missing credential. Record observed behavior.
9. Run evaluation with versioned questions, reference answers or relevance judgments, metric definitions, and exact commands. Use held-out questions when tuning thresholds. Report failures and per-source results where useful.
10. Repeat the documented setup in a fresh environment and record the outcome before labeling the repository reproducible.

## Suggested results table

| Run / commit | Corpus version | Embedding model | Chunk settings | Retrieval settings | Metric / definition | Value | Hardware / runtime |
| --- | --- | --- | --- | --- | --- | --- | --- |

Leave this table empty until measurements exist. Do not present numbers recalled from presentation notes as independently reproduced results. External model services and approximate retrieval may produce variation even with recorded settings.
