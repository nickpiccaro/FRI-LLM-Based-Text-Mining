"""Classify a 20-paper sample with the configured OpenAI model.

Run from this folder after adding OPENAI_API_KEY to .env:

    .venv/bin/python run_test_20_classify.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from llm_counts import get_llm, build_paper_classification_chain
from pdf_io import discover_pdfs
from pipeline import CLASSIFICATION_COLUMNS, classify_article


SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_DIR = SCRIPT_DIR.parent

INPUT_ROOT = PARENT_DIR / "FullTexts"
RESULTS_ROOT = PARENT_DIR / "results"
CACHE_ROOT = SCRIPT_DIR / ".cache"

N_PAPERS = int(os.getenv("N_PAPERS", "20"))
CLASSIFICATION_OUTPUT = (
    RESULTS_ROOT / "classification" / f"test_{N_PAPERS}_paper_classification.csv"
)


def configure_model() -> None:
    """Load local environment settings and default to OpenAI GPT-5.1."""
    load_dotenv(PARENT_DIR / ".env")
    load_dotenv(SCRIPT_DIR / ".env")

    os.environ.setdefault("MODEL_PROVIDER", "openai")
    os.environ.setdefault("MODEL_NAME", "gpt-5.1")

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it to .env before running."
        )


def classify_sample(pdfs: list[dict]) -> pd.DataFrame:
    """Classify the selected PDFs and save a compact classification CSV."""
    llm = get_llm()
    classification_chain = build_paper_classification_chain(llm)

    rows = [
        classify_article(
            pdf,
            classification_chain,
            cache_root=str(CACHE_ROOT),
            refresh_cache=False,
        )
        for pdf in pdfs
    ]

    df = pd.DataFrame(rows, columns=CLASSIFICATION_COLUMNS)
    CLASSIFICATION_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLASSIFICATION_OUTPUT, index=False)
    return df


def main() -> None:
    configure_model()

    pdfs = discover_pdfs(str(INPUT_ROOT))[:N_PAPERS]
    if not pdfs:
        raise RuntimeError(f"No PDFs found under {INPUT_ROOT}")

    print(f"Classifying {len(pdfs)} papers with MODEL_NAME={os.environ['MODEL_NAME']}")
    classification_df = classify_sample(pdfs)
    print(f"Classification CSV written to: {CLASSIFICATION_OUTPUT}")
    print(f"Classified rows: {len(classification_df)}")


if __name__ == "__main__":
    main()
