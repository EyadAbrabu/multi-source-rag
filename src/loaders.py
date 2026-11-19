"""Document loading: PDFs (research papers), web articles (HTML) and videos (transcripts).

Everything is loaded from *local* copies in data/raw/ that `download_data.py`
created. Keeping local copies means the live demo never depends on the network,
and every run of an experiment sees exactly the same text.

Each loader returns LangChain `Document` objects whose metadata always contains:
    source_id  - short id from data/sources.json (used for evaluation + citations)
    doc_type   - "pdf" | "web" | "video"
    title      - human readable title (used in citations)
    source     - original URL
plus type-specific fields (page for PDFs, segments for videos).
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Iterator

from bs4 import BeautifulSoup
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

import config

DOC_TYPES = ("pdf", "web", "video")


# --------------------------------------------------------------------------------------
# Source registry
# --------------------------------------------------------------------------------------
def load_sources(sources_file: Path | None = None) -> list[dict]:
    """Read the list of knowledge-base sources from data/sources.json."""
    path = Path(sources_file or config.SOURCES_FILE)
    with open(path, encoding="utf-8") as f:
        return json.load(f)["sources"]


def raw_path_for(source: dict, raw_dir: Path | None = None) -> Path:
    """Where download_data.py stores (and loaders read) the local copy of a source."""
    raw_dir = Path(raw_dir or config.RAW_DIR)
    ext = {"pdf": "pdf", "web": "html", "video": "json"}[source["type"]]
    return raw_dir / source["type"] / f"{source['id']}.{ext}"


def _base_metadata(source: dict) -> dict:
    meta = {
        "source_id": source["id"],
        "doc_type": source["type"],
        "title": source.get("title", source["id"]),
        "source": source.get("url", ""),
    }
    if source.get("authors"):
        meta["authors"] = source["authors"]
    if source.get("year"):
        meta["year"] = int(source["year"])
    if source.get("topic"):
        meta["topic"] = source["topic"]
    return meta


# --------------------------------------------------------------------------------------
# Text normalisation helpers
# --------------------------------------------------------------------------------------
_ARXIV_STAMP = re.compile(r"^\s*arXiv:\d{4}\.\d{4,5}(v\d+)?.*$", re.MULTILINE)
_REFERENCES_HEADING = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography)\s*$", re.I | re.M)
_APPENDIX_HEADING = re.compile(
    r"^\s*(appendix|appendices|supplementary material|"
    r"[A-H]\.?\s+(additional|experimental|implementation|training|details|proof|further|more))",
    re.I | re.M,
)


def normalize_pdf_text(text: str) -> str:
    """Clean raw text extracted from a PDF page.

    - NFKC unicode normalisation turns ligatures such as 'ﬁ' into 'fi'
    - words hyphenated across line breaks are re-joined ('embed-\\nding' -> 'embedding')
    - arXiv side stamps are removed
    - single line breaks become spaces (PDF lines are layout, not meaning), but
      blank lines are kept as paragraph boundaries for the text splitter
    """
    text = unicodedata.normalize("NFKC", text)
    text = _ARXIV_STAMP.sub("", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    return re.sub(r" {2,}", " ", text).strip()


# --------------------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------------------
def load_pdf(path: Path, source: dict, drop_references: bool | None = None) -> list[Document]:
    """Load one paper page-by-page with LangChain's PyPDFLoader.

    Page granularity is kept so citations can point to a page number. The
    bibliography is dropped: reference lists are dense with keywords such as
    "embedding" and "nearest neighbor" and would otherwise win many searches
    while containing no actual explanations.
    """
    drop_references = config.DROP_PDF_REFERENCES if drop_references is None else drop_references
    pages = PyPDFLoader(str(path)).load()
    docs: list[Document] = []
    in_references = False
    for i, page in enumerate(pages):
        raw = page.page_content or ""
        if drop_references:
            if in_references:
                appendix = _APPENDIX_HEADING.search(raw)
                if not appendix:
                    continue                      # still inside the bibliography
                raw = raw[appendix.start():]      # appendix starts: resume indexing
                in_references = False
            match = _REFERENCES_HEADING.search(raw)
            if match:
                raw = raw[: match.start()]
                in_references = True
        text = normalize_pdf_text(raw)
        if len(text) < 50:                        # empty / figure-only page
            continue
        meta = _base_metadata(source)
        meta.update({"page": i + 1, "file": path.name})
        docs.append(Document(page_content=text, metadata=meta))
    return docs


# --------------------------------------------------------------------------------------
# Web (HTML)
# --------------------------------------------------------------------------------------
class CleanHTMLLoader(BaseLoader):
    """LangChain loader that extracts only the *article text* from a saved web page.

    Generic loaders (e.g. WebBaseLoader/BSHTMLLoader) keep navigation menus,
    cookie banners, footers and "See also" link lists. That boilerplate is the same
    on every page of a site, so it makes unrelated chunks look similar to each
    other in embedding space. We therefore:
      1. pick the main content container (Wikipedia body, <article>, <main>, ...)
      2. delete scripts, menus, edit links, citation markers, reference lists
      3. cut trailing sections such as "References" / "External links"
    """

    CONTENT_SELECTORS = ["#mw-content-text", "article", "main", "[role=main]", "#content", "body"]
    REMOVE_SELECTORS = [
        "script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg",
        "button", "iframe", "figure > a", ".mw-editsection", "sup.reference", ".reflist",
        ".navbox", ".hatnote", ".metadata", ".mw-references-wrap", ".sistersitebox",
        ".noprint", "#toc", ".toc", "table.sidebar", ".mw-jump-link", ".catlinks",
    ]
    STOP_SECTIONS = {
        "references", "see also", "external links", "further reading", "notes",
        "citations", "bibliography", "sources", "footnotes",
    }

    def __init__(self, file_path: str | Path, metadata: dict | None = None):
        self.file_path = Path(file_path)
        self.metadata = metadata or {}

    def lazy_load(self) -> Iterator[Document]:
        html = self.file_path.read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(html, "lxml")
        page_title = soup.title.get_text(strip=True) if soup.title else self.file_path.stem

        root = None
        for selector in self.CONTENT_SELECTORS:
            root = soup.select_one(selector)
            if root is not None:
                break
        root = root or soup

        for selector in self.REMOVE_SELECTORS:
            for tag in root.select(selector):
                tag.decompose()

        # Remove everything from the first "References"/"See also" heading onwards.
        for heading in root.find_all(["h2", "h3"]):
            if heading.get_text(" ", strip=True).lower() in self.STOP_SECTIONS:
                anchor = heading
                parent = heading.parent
                if parent is not None and "mw-heading" in " ".join(parent.get("class", [])):
                    anchor = parent          # modern Wikipedia wraps headings in a div
                for sibling in list(anchor.find_next_siblings()):
                    sibling.decompose()
                anchor.decompose()
                break

        lines = []
        for line in root.get_text("\n").splitlines():
            line = re.sub(r"\[(\d+|[a-z]|citation needed|edit)\]", "", line.strip())
            line = re.sub(r"\s+", " ", line)
            if line:
                lines.append(line)
        text = unicodedata.normalize("NFKC", "\n".join(lines))
        meta = {"html_title": page_title, "file": self.file_path.name, **self.metadata}
        yield Document(page_content=text, metadata=meta)


def load_web(path: Path, source: dict) -> list[Document]:
    docs = CleanHTMLLoader(path, metadata=_base_metadata(source)).load()
    return [d for d in docs if len(d.page_content) > 200]


# --------------------------------------------------------------------------------------
# Video (YouTube transcript)
# --------------------------------------------------------------------------------------
class TranscriptLoader(BaseLoader):
    """LangChain loader for a saved YouTube transcript (JSON written by download_data.py).

    Videos are embedded through their *speech*: the transcript is text, so the
    same text-embedding model can index it. The time-coded segments are kept
    (in memory only) so the chunker can attach a timestamp to every chunk and a
    citation can jump to the right moment of the video.
    """

    def __init__(self, file_path: str | Path, metadata: dict | None = None):
        self.file_path = Path(file_path)
        self.metadata = metadata or {}

    def lazy_load(self) -> Iterator[Document]:
        data = json.loads(self.file_path.read_text(encoding="utf-8"))
        segments = [
            {"text": re.sub(r"\s+", " ", s["text"]).strip(), "start": float(s["start"]),
             "duration": float(s.get("duration", 0.0))}
            for s in data.get("segments", [])
            if s.get("text", "").strip() and s["text"].strip() not in ("[Music]", "[Applause]")
        ]
        text = " ".join(s["text"] for s in segments)
        meta = {**self.metadata, "file": self.file_path.name, "segments": segments}
        if data.get("title"):
            meta["video_title"] = data["title"]
        if data.get("author"):
            meta["channel"] = data["author"]
        yield Document(page_content=text, metadata=meta)


def load_video(path: Path, source: dict) -> list[Document]:
    docs = TranscriptLoader(path, metadata=_base_metadata(source)).load()
    return [d for d in docs if d.metadata.get("segments")]


# --------------------------------------------------------------------------------------
# Everything
# --------------------------------------------------------------------------------------
_LOADERS = {"pdf": load_pdf, "web": load_web, "video": load_video}


def load_documents(
    doc_types: tuple[str, ...] | list[str] = DOC_TYPES,
    sources_file: Path | None = None,
    raw_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, list[Document]]:
    """Load every downloaded source, grouped by document type.

    Sources whose local file is missing (e.g. a failed download) are skipped
    with a message instead of crashing the whole pipeline.
    """
    out: dict[str, list[Document]] = {t: [] for t in doc_types}
    missing = []
    for source in load_sources(sources_file):
        if source["type"] not in doc_types:
            continue
        path = raw_path_for(source, raw_dir)
        if not path.exists():
            missing.append(source["id"])
            continue
        try:
            out[source["type"]].extend(_LOADERS[source["type"]](path, source))
        except Exception as exc:  # a corrupt file should not stop the other 30 sources
            print(f"  ! could not load {source['id']}: {exc}")
    if verbose:
        summary = ", ".join(f"{t}: {len(v)} docs" for t, v in out.items())
        print(f"Loaded {summary}")
        if missing:
            print(f"  (not downloaded, skipped: {', '.join(missing)})")
    return out
