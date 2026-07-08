r"""Orchestrates FRI paper classification and LLM term counting.

Usage
-----
    python pipeline.py classify --input-root ..\FullTexts --output ..\results\classification\paper_classification.csv
    python pipeline.py count --input-root ..\FullTexts --output ..\results\llm_counts\fri_llm.csv
    python pipeline.py --input-root ..\FullTexts --output ..\results\llm_counts\fri_llm.csv
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from pdf_io import discover_pdfs, read_article_body
from prompts import (
    CLASSIFICATION_PROMPT_VERSION,
    CLASSIFICATION_SCHEMA_VERSION,
)
from llm_counts import (
    CLASSIFICATION_DEFAULTS,
    get_llm,
    get_model_config,
    is_human_studies_included,
    build_paper_classification_chain,
    build_confirmatory_suggestive_chain,
    build_diagnostic_subcategory_chain,
    build_timing_chain,
    build_location_chain,
    classify_paper,
    count_confirmatory_suggestive,
    count_diagnostic_subcategory,
    count_timing,
    count_location,
    DIAGNOSTIC_SUBCATEGORIES,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_YEAR_RANGE = (2016, 2025)

CSV_COLUMNS = [
    "Year",
    "File",
    "Confirmatory",
    "Suggestive or Suspect",
    "Confirmatory Clinical Terms",
    "Suggestive Clinical Terms",
    "Serum Inflammatory Markers Terms",
    "Medical Imaging Terms",
    "Microbiology Terms",
    "Molecular Biology Terms",
    "Histopathology Terms",
    "Acute/Chronic",
    "Early/Delayed/Late",
    "Location Terms",
]

CLASSIFICATION_COLUMNS = [
    "Year",
    "File",
    "human_studies",
    "english_only",
    "date_in_range_2016_2025",
    "include_for_counting",
    "publication_year",
    "publication_date_text",
    "study_design_group",
    "prospective_study",
    "randomized_controlled_trial",
    "retrospective_study",
    "case_report",
    "basic_science",
    "systematic_review",
    "narrative_review",
    "editorial",
    "letter_to_editor",
    "study_protocol",
    "bibliometric_methodology",
    "in_vivo",
]


def _stable_hash(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _ensure_output_parent(output_path: str) -> None:
    parent = Path(output_path).expanduser().parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)


def _merge_counts(base: dict, new: dict) -> dict:
    """Sum integer values from *new* into *base* in-place."""
    for key, val in new.items():
        base[key] = base.get(key, 0) + val
    return base


def _discover(
    input_root: str,
    limit: int | None = None,
    year_range: tuple[int, int] = DEFAULT_YEAR_RANGE,
) -> list[dict]:
    pdfs = discover_pdfs(input_root, year_range=year_range)
    logger.info("Found %d PDFs under %s", len(pdfs), input_root)
    if limit:
        pdfs = pdfs[:limit]
        logger.info("Limiting to the first %d PDFs", limit)
    return pdfs


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _normalize_classification(data: dict, folder_year: int) -> dict:
    normalized = dict(CLASSIFICATION_DEFAULTS)
    normalized.update(data or {})

    if normalized.get("publication_year") in ("", None):
        normalized["publication_year"] = folder_year

    try:
        year = int(normalized["publication_year"])
    except (TypeError, ValueError):
        year = None

    if year is not None:
        normalized["publication_year"] = year
        normalized["date_in_range_2016_2025"] = 2016 <= year <= 2025

    normalized["include_for_counting"] = bool(
        is_human_studies_included(normalized.get("human_studies"))
        and normalized.get("english_only")
        and normalized.get("date_in_range_2016_2025")
    )
    return normalized


def _classification_cache_path(
    pdf_info: dict,
    text_metadata: dict,
    cache_root: str,
) -> tuple[Path, str]:
    payload = {
        "kind": "paper_classification",
        "pdf": text_metadata.get("pdf"),
        "text_cache_key": text_metadata.get("cache_key"),
        "folder_year": pdf_info["year"],
        "model": get_model_config(),
        "prompt_version": CLASSIFICATION_PROMPT_VERSION,
        "schema_version": CLASSIFICATION_SCHEMA_VERSION,
    }
    cache_key = _stable_hash(payload)
    cache_path = Path(cache_root) / "classification" / f"{cache_key}.json"
    return cache_path, cache_key


def _load_cached_classification(
    cache_path: Path,
    folder_year: int,
) -> dict | None:
    if not cache_path.exists():
        return None
    with cache_path.open("r", encoding="utf-8") as f:
        cached = json.load(f)
    return _normalize_classification(
        cached.get("classification", {}),
        folder_year=folder_year,
    )


def _save_cached_classification(
    cache_path: Path,
    cache_key: str,
    classification: dict,
    pdf_info: dict,
    text_metadata: dict,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classification": classification,
        "metadata": {
            "cache_key": cache_key,
            "file": pdf_info["filename"],
            "folder_year": pdf_info["year"],
            "model": get_model_config(),
            "prompt_version": CLASSIFICATION_PROMPT_VERSION,
            "schema_version": CLASSIFICATION_SCHEMA_VERSION,
            "text_cache_key": text_metadata.get("cache_key"),
        },
    }
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _load_classification_allowed_rows(
    classification_csv: str,
    include_excluded: bool = False,
    require_flags: list[str] | None = None,
) -> set[tuple[int, str]]:
    require_flags = require_flags or []
    df = pd.read_csv(classification_csv)

    if not include_excluded:
        if "include_for_counting" not in df.columns:
            raise ValueError(
                "classification CSV must contain include_for_counting"
            )
        df = df[df["include_for_counting"].map(_as_bool)]

    for flag in require_flags:
        if flag not in df.columns:
            raise ValueError(f"classification CSV missing required flag: {flag}")
        df = df[df[flag].map(_as_bool)]

    return set(zip(df["Year"].astype(int), df["File"].astype(str)))


def _filter_pdfs_with_classification(
    pdfs: list[dict],
    classification_csv: str | None,
    include_excluded: bool = False,
    require_flags: list[str] | None = None,
) -> list[dict]:
    if not classification_csv:
        return pdfs

    allowed = _load_classification_allowed_rows(
        classification_csv,
        include_excluded=include_excluded,
        require_flags=require_flags,
    )
    filtered = [
        pdf
        for pdf in pdfs
        if (int(pdf["year"]), pdf["filename"]) in allowed
    ]
    logger.info(
        "Classification filter kept %d of %d PDFs",
        len(filtered),
        len(pdfs),
    )
    return filtered


def classify_article(
    pdf_info: dict,
    classification_chain,
    cache_root: str = ".cache",
    refresh_cache: bool = False,
) -> dict:
    """Run paper-level eligibility/study classification for one article."""
    logger.info(
        "Classifying: %s  (folder year %d)",
        pdf_info["filename"],
        pdf_info["year"],
    )
    body, text_metadata = read_article_body(
        pdf_info["path"],
        cache_root=cache_root,
        refresh_cache=refresh_cache,
    )
    logger.info(
        "  %s text cache | %d chars body",
        "hit" if text_metadata.get("cache_hit") else "wrote",
        len(body),
    )

    cache_path, cache_key = _classification_cache_path(
        pdf_info,
        text_metadata,
        cache_root,
    )
    classification = None
    if not refresh_cache:
        classification = _load_cached_classification(
            cache_path,
            folder_year=pdf_info["year"],
        )
        if classification is not None:
            logger.info("  classification cache hit")

    if classification is None:
        classification = classify_paper(
            classification_chain,
            body,
            folder_year=pdf_info["year"],
        )
        classification = _normalize_classification(
            classification,
            folder_year=pdf_info["year"],
        )
        _save_cached_classification(
            cache_path,
            cache_key,
            classification,
            pdf_info,
            text_metadata,
        )

    row = {"Year": pdf_info["year"], "File": pdf_info["filename"]}
    for col in CLASSIFICATION_COLUMNS[2:]:
        row[col] = classification.get(col, CLASSIFICATION_DEFAULTS.get(col))
    return row


def process_article(
    pdf_info: dict,
    cs_chain,
    diag_chain,
    timing_chain,
    loc_chain,
    cache_root: str = ".cache",
    refresh_cache: bool = False,
) -> dict:
    """Run all count prompts on one article and return a CSV-row dict."""
    logger.info(
        "Processing: %s  (year %d)", pdf_info["filename"], pdf_info["year"]
    )

    body, text_metadata = read_article_body(
        pdf_info["path"],
        cache_root=cache_root,
        refresh_cache=refresh_cache,
    )

    logger.info(
        "  %s text cache | %d chars body",
        "hit" if text_metadata.get("cache_hit") else "wrote",
        len(body),
    )

    totals: dict[str, int] = {}

    # Single full-text pass (no chunking)
    _merge_counts(totals, count_confirmatory_suggestive(cs_chain, body))

    for subcat in DIAGNOSTIC_SUBCATEGORIES:
        _merge_counts(
            totals,
            count_diagnostic_subcategory(diag_chain, subcat, body),
        )

    _merge_counts(totals, count_timing(timing_chain, body))
    _merge_counts(totals, count_location(loc_chain, body))

    row = {"Year": pdf_info["year"], "File": pdf_info["filename"]}
    for col in CSV_COLUMNS[2:]:
        row[col] = totals.get(col, 0)

    return row


def run_classification(
    input_root: str,
    output_path: str,
    limit: int | None = None,
    cache_root: str = ".cache",
    refresh_cache: bool = False,
    year_range: tuple[int, int] = DEFAULT_YEAR_RANGE,
) -> pd.DataFrame:
    """Discover PDFs, classify each article, and write a CSV."""
    pdfs = _discover(input_root, limit=limit, year_range=year_range)

    llm = get_llm()
    classification_chain = build_paper_classification_chain(llm)

    results: list[dict] = []
    for pdf_info in pdfs:
        try:
            results.append(
                classify_article(
                    pdf_info,
                    classification_chain,
                    cache_root=cache_root,
                    refresh_cache=refresh_cache,
                )
            )
        except Exception as exc:
            logger.error("Failed classifying %s: %s", pdf_info["filename"], exc)

    df = pd.DataFrame(results, columns=CLASSIFICATION_COLUMNS)
    _ensure_output_parent(output_path)
    df.to_csv(output_path, index=False)
    logger.info(
        "Classification saved to %s  (%d articles)",
        output_path,
        len(df),
    )
    return df


def run_pipeline(
    input_root: str,
    output_path: str,
    limit: int | None = None,
    cache_root: str = ".cache",
    refresh_cache: bool = False,
    classification_csv: str | None = None,
    include_excluded: bool = False,
    require_flags: list[str] | None = None,
    year_range: tuple[int, int] = DEFAULT_YEAR_RANGE,
) -> pd.DataFrame:
    """Discover PDFs, process each article, and write a count CSV."""
    pdfs = _discover(input_root, limit=limit, year_range=year_range)
    pdfs = _filter_pdfs_with_classification(
        pdfs,
        classification_csv=classification_csv,
        include_excluded=include_excluded,
        require_flags=require_flags,
    )
    if not pdfs:
        df = pd.DataFrame([], columns=CSV_COLUMNS)
        _ensure_output_parent(output_path)
        df.to_csv(output_path, index=False)
        logger.info("No PDFs to count; empty results saved to %s", output_path)
        return df

    llm = get_llm()
    cs_chain = build_confirmatory_suggestive_chain(llm)
    diag_chain = build_diagnostic_subcategory_chain(llm)
    timing_chain = build_timing_chain(llm)
    loc_chain = build_location_chain(llm)

    results: list[dict] = []

    for pdf_info in pdfs:
        try:
            row = process_article(
                pdf_info,
                cs_chain,
                diag_chain,
                timing_chain,
                loc_chain,
                cache_root=cache_root,
                refresh_cache=refresh_cache,
            )
            results.append(row)
        except Exception as exc:
            logger.error("Failed on %s: %s", pdf_info["filename"], exc)

    df = pd.DataFrame(results, columns=CSV_COLUMNS)
    _ensure_output_parent(output_path)
    df.to_csv(output_path, index=False)
    logger.info("Results saved to %s  (%d articles)", output_path, len(df))
    return df


def _add_shared_args(parser: argparse.ArgumentParser, output_default: str) -> None:
    parser.add_argument(
        "--input-root",
        default="FullTexts",
        help="Root directory containing year subfolders with PDFs",
    )
    parser.add_argument(
        "--output",
        default=output_default,
        help="Output CSV file path",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N PDFs (for testing)",
    )
    parser.add_argument(
        "--cache-root",
        default=".cache",
        help="Root directory for cached text and LLM classification results",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Ignore existing caches and recompute text/classification results",
    )
    parser.add_argument(
        "--year-start",
        type=int,
        default=DEFAULT_YEAR_RANGE[0],
        help="First year folder to scan",
    )
    parser.add_argument(
        "--year-end",
        type=int,
        default=DEFAULT_YEAR_RANGE[1],
        help="Last year folder to scan",
    )


def _add_count_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--classification-csv",
        default=None,
        help=(
            "Optional paper classification CSV. When provided, only rows with "
            "include_for_counting=True are counted unless --include-excluded "
            "is also set."
        ),
    )
    parser.add_argument(
        "--include-excluded",
        action="store_true",
        help="Do not filter out include_for_counting=False rows.",
    )
    parser.add_argument(
        "--require-flag",
        action="append",
        default=[],
        help=(
            "Require a boolean classification flag to be true. May be repeated, "
            "for example: --require-flag prospective_study --require-flag "
            "randomized_controlled_trial."
        ),
    )


def _year_range_from_args(args) -> tuple[int, int]:
    return (args.year_start, args.year_end)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="FRI paper classification and terminology counting pipeline",
    )
    _add_shared_args(parser, output_default="fri_llm.csv")
    _add_count_filter_args(parser)

    subparsers = parser.add_subparsers(dest="command")

    classify_parser = subparsers.add_parser(
        "classify",
        help="Classify papers for eligibility and study type",
    )
    _add_shared_args(classify_parser, output_default="paper_classification.csv")

    count_parser = subparsers.add_parser(
        "count",
        help="Run the existing terminology count extraction",
    )
    _add_shared_args(count_parser, output_default="fri_llm.csv")
    _add_count_filter_args(count_parser)

    args = parser.parse_args()

    if args.command == "classify":
        run_classification(
            args.input_root,
            args.output,
            limit=args.limit,
            cache_root=args.cache_root,
            refresh_cache=args.refresh_cache,
            year_range=_year_range_from_args(args),
        )
        return

    run_pipeline(
        args.input_root,
        args.output,
        limit=args.limit,
        cache_root=args.cache_root,
        refresh_cache=args.refresh_cache,
        classification_csv=args.classification_csv,
        include_excluded=args.include_excluded,
        require_flags=args.require_flag,
        year_range=_year_range_from_args(args),
    )


if __name__ == "__main__":
    main()
