# Integrating the private implementation

Preserve the working project structure first. Move code only after identifying imports, relative paths, entry points, and configuration loading. The paths below are a proposed destination, not a claim about existing files.

| Proposed path | Intended content |
| --- | --- |
| `app.py` or existing app entry point | Streamlit interface |
| `src/` | Existing reusable pipeline modules |
| `config/` or existing configuration module | Public defaults without credentials |
| `scripts/` | Existing ingestion and evaluation entry points |
| `tests/` | Existing tests and targeted checks for meaningful behavior |
| `examples/` | Small synthetic or redistribution-approved sample inputs |
| `results/` | Reviewed aggregate metrics and run metadata |
| `docs/` | Architecture, reproducibility, screenshots, and usage |

Keep private corpora and generated databases out of the public tree. If a sanitized sample is added, explicitly allow its path in `.gitignore` and verify its redistribution rights. Do not add empty Python modules or dummy commands just to match this layout.

For a private local audit, useful non-secret information includes entry-point filenames, import statements, the Python version, a redacted dependency manifest, and configuration variable names. Sharing the entire implementation is unnecessary for improving this documentation.
