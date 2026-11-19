"""Step 1: download the knowledge base into data/raw/ (run once, needs internet).

    python download_data.py            # download everything that is missing
    python download_data.py --force    # re-download everything
    python download_data.py --only pdf # only one document type

Sources are listed in data/sources.json. PDFs come from arXiv, web pages are
saved as HTML, and for videos we save the YouTube transcript (captions) as JSON.
Failures are reported but never stop the other downloads.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import requests

import config
from src.loaders import load_sources, raw_path_for

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; rag-embedding-indexing class project; educational use)"}


def _get(url: str, retries: int = 3, timeout: int = 60) -> requests.Response:
    last = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise last


def download_pdf(source: dict, path) -> str:
    resp = _get(source["url"])
    if not resp.content.startswith(b"%PDF"):
        raise ValueError("response is not a PDF")
    path.write_bytes(resp.content)
    return f"{len(resp.content) / 1e6:.1f} MB"


def download_web(source: dict, path) -> str:
    resp = _get(source["url"])
    path.write_text(resp.text, encoding="utf-8")
    return f"{len(resp.text) / 1e3:.0f} KB html"


def fetch_transcript(video_id: str) -> list[dict]:
    """Works with youtube-transcript-api 1.x (instance API) and 0.x (static API)."""
    from youtube_transcript_api import YouTubeTranscriptApi

    languages = ["en", "en-US", "en-GB"]
    if hasattr(YouTubeTranscriptApi, "fetch"):                       # >= 1.0
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=languages)
        return [{"text": s.text, "start": s.start, "duration": s.duration} for s in fetched]
    return YouTubeTranscriptApi.get_transcript(video_id, languages=languages)  # pragma: no cover


def download_video(source: dict, path) -> str:
    video_id = source["video_id"]
    segments = fetch_transcript(video_id)
    title, author = source.get("title"), None
    try:  # oEmbed gives the real title, so we can check the id points to the intended video
        meta = _get(f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json",
                    retries=1, timeout=20).json()
        title, author = meta.get("title", title), meta.get("author_name")
    except Exception:
        pass
    expected = [w.lower() for w in source.get("expect_in_title", [])]
    if expected and title and not any(w in title.lower() for w in expected):
        print(f"    ! warning: video title '{title}' does not look like '{source['title']}' - check the id")
    data = {"video_id": video_id, "title": title, "author": author, "url": source["url"], "segments": segments}
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    minutes = (segments[-1]["start"] + segments[-1].get("duration", 0)) / 60 if segments else 0
    return f"{len(segments)} caption segments, {minutes:.0f} min ({title})"


DOWNLOADERS = {"pdf": download_pdf, "web": download_web, "video": download_video}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    parser.add_argument("--only", choices=["pdf", "web", "video"], help="download one document type")
    args = parser.parse_args()

    ok, failed = {"pdf": 0, "web": 0, "video": 0}, []
    for source in load_sources():
        if args.only and source["type"] != args.only:
            continue
        path = raw_path_for(source)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not args.force:
            print(f"  = {source['id']:<26} already downloaded")
            ok[source["type"]] += 1
            continue
        try:
            info = DOWNLOADERS[source["type"]](source, path)
            print(f"  + {source['id']:<26} {info}")
            ok[source["type"]] += 1
        except Exception as exc:
            print(f"  x {source['id']:<26} FAILED: {type(exc).__name__}: {str(exc)[:160]}")
            failed.append(source["id"])

    print("\nAvailable:", ", ".join(f"{k}={v}" for k, v in ok.items()))
    if failed:
        print(f"Failed ({len(failed)}): {', '.join(failed)}")
        print("Tips: re-run later; YouTube sometimes blocks transcript requests from cloud/VPN networks - "
              "try from home Wi-Fi, or remove the entry from data/sources.json.")
    types_present = sum(1 for v in ok.values() if v > 0)
    if types_present < 3:
        print("WARNING: the assignment needs at least 3 document types - fix the failed downloads.")
    print(f"\nFiles are in {config.RAW_DIR}. Next step:  python ingest.py")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
