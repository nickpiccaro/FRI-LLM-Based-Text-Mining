"""LangChain chain construction and count-extraction helpers."""

import logging
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from prompts import (
    TARGET_TERMS,
    SUBCATEGORY_DESCRIPTIONS,
    DIAGNOSTIC_SUBCATEGORIES,
    ConfirmatorySuggestiveCounts,
    DiagnosticSubcategoryCounts,
    TimingCounts,
    LocationCounts,
    CONFIRMATORY_SUGGESTIVE_PROMPT,
    DIAGNOSTIC_SUBCATEGORY_PROMPT,
    TIMING_PROMPT,
    LOCATION_PROMPT,
)

load_dotenv()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLM initialisation
# ---------------------------------------------------------------------------


def get_llm(temperature: float = 0.0):
    """Create a provider-agnostic LLM via ``init_chat_model``.

    Configuration is read from environment variables:
      * ``MODEL_NAME``      – model identifier (falls back to GEMINI_MODEL)
      * ``MODEL_PROVIDER``  – langchain provider key (default ``google_genai``)
    """
    model_name = os.getenv("MODEL_NAME") or os.getenv(
        "GEMINI_MODEL", "gemini-2.5-flash"
    )
    model_provider = os.getenv("MODEL_PROVIDER", "google_genai")

    logger.info("Initialising LLM: %s via %s", model_name, model_provider)
    return init_chat_model(
        model=model_name,
        model_provider=model_provider,
        temperature=temperature,
    )


# ---------------------------------------------------------------------------
# Chain builders
# ---------------------------------------------------------------------------


def build_confirmatory_suggestive_chain(llm):
    structured = llm.with_structured_output(ConfirmatorySuggestiveCounts)
    return CONFIRMATORY_SUGGESTIVE_PROMPT | structured


def build_diagnostic_subcategory_chain(llm):
    structured = llm.with_structured_output(DiagnosticSubcategoryCounts)
    return DIAGNOSTIC_SUBCATEGORY_PROMPT | structured


def build_timing_chain(llm):
    structured = llm.with_structured_output(TimingCounts)
    return TIMING_PROMPT | structured


def build_location_chain(llm):
    structured = llm.with_structured_output(LocationCounts)
    return LOCATION_PROMPT | structured


# ---------------------------------------------------------------------------
# Count helpers — invoke a chain and return a flat {column_name: int} dict
# ---------------------------------------------------------------------------


def _build_other_sections(*exclude_keys: str) -> str:
    """Format all TARGET_TERMS categories except *exclude_keys* into a string."""
    parts = []
    for cat, terms in TARGET_TERMS.items():
        if cat not in exclude_keys:
            parts.append(f"{cat}: {', '.join(terms)}")
    return "\n".join(parts)


def _safe_invoke(chain, params: dict, defaults: dict) -> object | None:
    """Invoke *chain* with retry-on-failure, returning *defaults* on error."""
    for attempt in range(3):
        try:
            return chain.invoke(params)
        except Exception as exc:
            logger.warning(
                "Chain invoke attempt %d failed: %s", attempt + 1, exc
            )
    logger.error("All retries exhausted — returning defaults %s", defaults)
    return None


def count_confirmatory_suggestive(chain, text: str) -> dict[str, int]:
    result = _safe_invoke(
        chain,
        {
            "confirmatory_terms": ", ".join(TARGET_TERMS["Confirmatory"]),
            "suggestive_terms": ", ".join(TARGET_TERMS["Suggestive"]),
            "other_sections": _build_other_sections(
                "Confirmatory", "Suggestive",
            ),
            "text": text,
        },
        {"Confirmatory": 0, "Suggestive or Suspect": 0},
    )
    if result is None:
        return {"Confirmatory": 0, "Suggestive or Suspect": 0}
    return {
        "Confirmatory": result.confirmatory,
        "Suggestive or Suspect": result.suggestive_or_suspect,
    }


def count_diagnostic_subcategory(
    chain, subcategory: str, text: str
) -> dict[str, int]:
    col = f"{subcategory} Terms"
    result = _safe_invoke(
        chain,
        {
            "subcategory_name": subcategory,
            "subcategory_description": SUBCATEGORY_DESCRIPTIONS[subcategory],
            "target_terms": ", ".join(TARGET_TERMS[subcategory]),
            "other_sections": _build_other_sections(subcategory),
            "text": text,
        },
        {col: 0},
    )
    if result is None:
        return {col: 0}
    return {col: result.count}


def count_timing(chain, text: str) -> dict[str, int]:
    result = _safe_invoke(
        chain,
        {
            "acute_chronic_terms": ", ".join(
                TARGET_TERMS["Acute/Chronic"]
            ),
            "early_delayed_late_terms": ", ".join(
                TARGET_TERMS["Early/Delayed/Late"]
            ),
            "other_sections": _build_other_sections(
                "Acute/Chronic", "Early/Delayed/Late",
            ),
            "text": text,
        },
        {"Acute/Chronic": 0, "Early/Delayed/Late": 0},
    )
    if result is None:
        return {"Acute/Chronic": 0, "Early/Delayed/Late": 0}
    return {
        "Acute/Chronic": result.acute_chronic,
        "Early/Delayed/Late": result.early_delayed_late,
    }


def count_location(chain, text: str) -> dict[str, int]:
    result = _safe_invoke(
        chain,
        {
            "location_terms": ", ".join(TARGET_TERMS["Location"]),
            "other_sections": _build_other_sections("Location"),
            "text": text,
        },
        {"Location Terms": 0},
    )
    if result is None:
        return {"Location Terms": 0}
    return {"Location Terms": result.location_terms}
