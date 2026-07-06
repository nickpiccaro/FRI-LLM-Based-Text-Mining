"""Classify 10 papers with gpt-5.1.

This is a simple script-style example for using the classification pipeline
from Python instead of primarily through the CLI.

Run from this folder:

    ..\venv\Scripts\python.exe run_test_10_classify_then_count.py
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
CLASSIFICATION_OUTPUT = (
    RESULTS_ROOT / "classification" / "test_10_paper_classification.csv"
)
CACHE_ROOT = SCRIPT_DIR / ".cache"

N_PAPERS = 10


def configure_model() -> None:
    """Force this test script to use gpt-5.1/OpenAI."""
    load_dotenv(PARENT_DIR / ".env")
    load_dotenv(SCRIPT_DIR / ".env")

    os.environ["MODEL_PROVIDER"] = "openai"
    os.environ["MODEL_NAME"] = "gpt-5.1"


def classify_first_10(pdfs: list[dict]) -> pd.DataFrame:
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
    classification_df = classify_first_10(pdfs)
    print(f"Classification CSV written to: {CLASSIFICATION_OUTPUT}")
    print(f"Classified rows: {len(classification_df)}")


if __name__ == "__main__":
    main()
