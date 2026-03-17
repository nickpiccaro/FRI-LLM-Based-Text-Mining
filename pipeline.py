"""Orchestrates the FRI LLM counting pipeline.

Usage
-----
    python pipeline.py --input-root FullTexts --output fri_llm.csv
    python pipeline.py --input-root FullTexts --output fri_llm.csv --limit 5
"""

import argparse
import logging

import pandas as pd
from dotenv import load_dotenv

from pdf_io import discover_pdfs, extract_text_from_pdf, strip_references
from llm_counts import (
    get_llm,
    build_confirmatory_suggestive_chain,
    build_diagnostic_subcategory_chain,
    build_timing_chain,
    build_location_chain,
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


def _merge_counts(base: dict, new: dict) -> dict:
    """Sum integer values from *new* into *base* in-place."""
    for key, val in new.items():
        base[key] = base.get(key, 0) + val
    return base


def process_article(
    pdf_info: dict,
    cs_chain,
    diag_chain,
    timing_chain,
    loc_chain,
) -> dict:
    """Run all category prompts on one article and return a CSV-row dict."""
    logger.info(
        "Processing: %s  (year %d)", pdf_info["filename"], pdf_info["year"]
    )

    pages = extract_text_from_pdf(pdf_info["path"])
    full_text = "\n".join(pages)
    body = strip_references(full_text)

    logger.info(
        "  %d pages | %d chars body",
        len(pages),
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


def run_pipeline(
    input_root: str,
    output_path: str,
    limit: int | None = None,
) -> pd.DataFrame:
    """Discover PDFs, process each article, and write a CSV."""
    pdfs = discover_pdfs(input_root)
    logger.info("Found %d PDFs under %s", len(pdfs), input_root)

    if limit:
        pdfs = pdfs[:limit]
        logger.info("Limiting to the first %d PDFs", limit)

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
            )
            results.append(row)
        except Exception as exc:
            logger.error("Failed on %s: %s", pdf_info["filename"], exc)

    df = pd.DataFrame(results, columns=CSV_COLUMNS)
    df.to_csv(output_path, index=False)
    logger.info("Results saved to %s  (%d articles)", output_path, len(df))
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="FRI terminology LLM counting pipeline",
    )
    parser.add_argument(
        "--input-root",
        default="FullTexts",
        help="Root directory containing year subfolders with PDFs",
    )
    parser.add_argument(
        "--output",
        default="fri_llm.csv",
        help="Output CSV file path",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N PDFs (for testing)",
    )
    args = parser.parse_args()

    run_pipeline(
        args.input_root,
        args.output,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
