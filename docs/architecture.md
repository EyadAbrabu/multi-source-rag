# Architecture and implementation verification

## Indexing

The reported pipeline loads PDFs, web content, and YouTube transcripts; prepares text; creates chunks; computes embeddings; and stores vectors and metadata in ChromaDB. HNSW supports approximate nearest-neighbor retrieval in the reported design.

Confirm loader classes, cleaning rules, chunk sizes and overlap by source type, metadata fields, stable document IDs, duplicate handling, and index rebuild behavior from the code.

## Querying

The conceptual query path embeds a question, searches the knowledge base, and supplies selected passages to a generation model. Query and document embeddings must use compatible model configurations; changing the embedding model generally requires rebuilding the corresponding collection.

The previous discussion mentions hybrid retrieval and a relevance gate. Their implementation has not been verified. Before documenting them as supported features, confirm retrieval modes, score definitions, score direction, thresholds, fusion logic, and the precise refusal path. Do not reuse a threshold across different score conventions without calibration.

## Configuration record

Record the exact embedding model and revision, vector dimension, normalization, distance metric, collection name, HNSW parameters, retrieval top-k, prompt template, context limit, generation model, and sampling settings. Distinguish configured values from library defaults.

## Source attribution and trust

Verify whether the interface provides source references and how those references map to stored metadata. Treat retrieved text as untrusted content when constructing prompts. Document implemented protections and limitations without claiming that retrieval guarantees correctness.
