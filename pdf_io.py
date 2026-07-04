"""PDF text extraction, references stripping, chunking, and file discovery."""

import hashlib
import json
import re
from pathlib import Path

from pypdf import PdfReader


REFERENCE_HEADINGS = [
    r"\breferences\b",
    r"\bbibliography\b",
    r"\bworks\s+cited\b",
    r"\bliterature\s+cited\b",
]

TEXT_EXTRACTION_VERSION = "pypdf_strip_references_v1"


def _stable_hash(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def get_pdf_identity(pdf_path: str) -> dict:
    """Return stable file metadata used for cache invalidation."""
    path = Path(pdf_path)
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def extract_text_from_pdf(pdf_path: str) -> list[str]:
    """Extract text from each page of a PDF.

    Returns a list of strings, one per page.
    """
    pages: list[str] = []
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            pages.append(page.extract_text() or "")
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
    return pages


def strip_references(full_text: str, headings: list[str] | None = None) -> str:
    """Remove everything from the last references-like heading onward.

    Only strips if the heading appears in the final 30 % of the document,
    which avoids accidentally cutting a paper that mentions "references"
    early in the body.
    """
    if headings is None:
        headings = REFERENCE_HEADINGS

    combined_pattern = "|".join(headings)
    matches = list(re.finditer(combined_pattern, full_text, re.IGNORECASE))
    if not matches:
        return full_text

    last_match = matches[-1]
    if last_match.start() >= len(full_text) * 0.70:
        return full_text[: last_match.start()]
    return full_text


def read_article_body(
    pdf_path: str,
    cache_root: str = ".cache",
    refresh_cache: bool = False,
) -> tuple[str, dict]:
    """Return stripped full text, using an on-disk cache when possible."""
    identity = get_pdf_identity(pdf_path)
    cache_payload = {
        "kind": "article_text",
        "pdf": identity,
        "reference_headings": REFERENCE_HEADINGS,
        "text_extraction_version": TEXT_EXTRACTION_VERSION,
    }
    cache_key = _stable_hash(cache_payload)
    cache_dir = Path(cache_root) / "text"
    cache_path = cache_dir / f"{cache_key}.json"

    if cache_path.exists() and not refresh_cache:
        with cache_path.open("r", encoding="utf-8") as f:
            cached = json.load(f)
        metadata = cached.get("metadata", {})
        metadata.update({"cache_hit": True, "cache_key": cache_key})
        return cached.get("body", ""), metadata

    pages = extract_text_from_pdf(pdf_path)
    full_text = "\n".join(pages)
    body = strip_references(full_text)
    metadata = {
        "cache_hit": False,
        "cache_key": cache_key,
        "cache_path": str(cache_path),
        "chars": len(body),
        "pages": len(pages),
        "pdf": identity,
        "text_extraction_version": TEXT_EXTRACTION_VERSION,
    }

    cache_dir.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"body": body, "metadata": metadata},
            f,
            ensure_ascii=False,
            indent=2,
        )

    return body, metadata


def chunk_text(text: str, max_chars: int = 20_000) -> list[str]:
    """Split *text* into non-overlapping chunks of at most *max_chars*.

    Tries to break on paragraph boundaries (``\\n\\n``), falling back to
    sentence boundaries (``. ``), and finally to the hard character limit.
    """
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + max_chars
        if end >= len(text):
            chunks.append(text[start:])
            break

        break_point = text.rfind("\n\n", start, end)
        if break_point == -1 or break_point <= start:
            break_point = text.rfind(". ", start, end)
        if break_point == -1 or break_point <= start:
            break_point = end
        else:
            break_point += 2  # include the delimiter

        chunks.append(text[start:break_point])
        start = break_point

    return chunks


def discover_pdfs(
    root_dir: str,
    year_range: tuple[int, int] = (2016, 2025),
) -> list[dict]:
    """Walk ``root_dir/<year>`` subfolders and return PDF metadata dicts.

    Each dict has keys ``path``, ``year``, and ``filename``.
    """
    root = Path(root_dir)
    results: list[dict] = []

    for year in range(year_range[0], year_range[1] + 1):
        year_dir = root / str(year)
        if not year_dir.is_dir():
            continue
        for pdf_file in sorted(year_dir.glob("*.pdf")):
            results.append(
                {
                    "path": str(pdf_file),
                    "year": year,
                    "filename": pdf_file.name,
                }
            )

    return results
