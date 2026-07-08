"""LangChain chain construction and count-extraction helpers."""

import logging
import os
import sys

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from prompts import (
    TARGET_TERMS,
    SUBCATEGORY_DESCRIPTIONS,
    DIAGNOSTIC_SUBCATEGORIES,
    PaperClassification,
    ConfirmatorySuggestiveCounts,
    DiagnosticSubcategoryCounts,
    TimingCounts,
    LocationCounts,
    PAPER_CLASSIFICATION_PROMPT,
    CONFIRMATORY_SUGGESTIVE_PROMPT,
    DIAGNOSTIC_SUBCATEGORY_PROMPT,
    TIMING_PROMPT,
    LOCATION_PROMPT,
    HUMAN_STUDIES_EXCLUDED_FOR_COUNTING,
)

load_dotenv()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLM initialisation
# ---------------------------------------------------------------------------


def get_model_config() -> dict[str, str]:
    """Return the configured model provider/name without constructing a model."""
    model_name = os.getenv("MODEL_NAME") or os.getenv(
        "GEMINI_MODEL", "gemini-2.5-flash"
    )
    model_provider = os.getenv("MODEL_PROVIDER", "google_genai")
    return {
        "model_name": model_name,
        "model_provider": model_provider,
    }


def get_llm(temperature: float = 0.0):
    """Create a provider-agnostic LLM via ``init_chat_model``.

    Configuration is read from environment variables:
      * ``MODEL_NAME``      – model identifier (falls back to GEMINI_MODEL)
      * ``MODEL_PROVIDER``  – langchain provider key (default ``google_genai``)
    """
    config = get_model_config()
    model_name = config["model_name"]
    model_provider = config["model_provider"]

    logger.info("Initialising LLM: %s via %s", model_name, model_provider)
    return init_chat_model(
        model=model_name,
        model_provider=model_provider,
        temperature=temperature,
    )


# ---------------------------------------------------------------------------
# Chain builders
# ---------------------------------------------------------------------------


def build_paper_classification_chain(llm):
    structured = llm.with_structured_output(
        PaperClassification,
        include_raw=True,
    )
    return PAPER_CLASSIFICATION_PROMPT | structured


def build_confirmatory_suggestive_chain(llm):
    structured = llm.with_structured_output(
        ConfirmatorySuggestiveCounts,
        include_raw=True,
    )
    return CONFIRMATORY_SUGGESTIVE_PROMPT | structured


def build_diagnostic_subcategory_chain(llm):
    structured = llm.with_structured_output(
        DiagnosticSubcategoryCounts,
        include_raw=True,
    )
    return DIAGNOSTIC_SUBCATEGORY_PROMPT | structured


def build_timing_chain(llm):
    structured = llm.with_structured_output(TimingCounts, include_raw=True)
    return TIMING_PROMPT | structured


def build_location_chain(llm):
    structured = llm.with_structured_output(LocationCounts, include_raw=True)
    return LOCATION_PROMPT | structured


# ---------------------------------------------------------------------------
# Count helpers — invoke a chain and return a flat {column_name: int} dict
# ---------------------------------------------------------------------------


CLASSIFICATION_DEFAULTS = {
    "human_studies": "unclear_not_enough_context",
    "english_only": False,
    "date_in_range_2016_2025": False,
    "include_for_counting": False,
    "publication_year": None,
    "publication_date_text": "",
    "study_design_group": "other",
    "prospective_study": False,
    "randomized_controlled_trial": False,
    "retrospective_study": False,
    "case_report": False,
    "basic_science": False,
    "systematic_review": False,
    "narrative_review": False,
    "editorial": False,
    "letter_to_editor": False,
    "study_protocol": False,
    "bibliometric_methodology": False,
    "in_vivo": False,
}


def is_human_studies_included(value: object) -> bool:
    """Return whether a human_studies category is eligible for counting."""
    if isinstance(value, bool):
        return value
    category = str(value or "").strip()
    return bool(category) and category not in HUMAN_STUDIES_EXCLUDED_FOR_COUNTING


def _build_other_sections(*exclude_keys: str) -> str:
    """Format all TARGET_TERMS categories except *exclude_keys* into a string."""
    parts = []
    for cat, terms in TARGET_TERMS.items():
        if cat not in exclude_keys:
            parts.append(f"{cat}: {', '.join(terms)}")
    return "\n".join(parts)


def _extract_usage(response) -> dict | None:
    """Return provider usage metadata from a LangChain response if present."""
    if response is None:
        return None

    usage = getattr(response, "usage_metadata", None)
    if usage:
        return usage

    response_metadata = getattr(response, "response_metadata", None)
    if isinstance(response_metadata, dict):
        return (
            response_metadata.get("usage")
            or response_metadata.get("token_usage")
        )

    return None


def _log_cache_usage(response, label: str = "") -> None:
    """Print token/cache usage when FRI_CACHE_DEBUG is set."""
    if not os.environ.get("FRI_CACHE_DEBUG"):
        return

    raw = response.get("raw") if isinstance(response, dict) else response
    usage = _extract_usage(raw)
    if usage:
        prefix = f"[cache:{label}] " if label else "[cache] "
        print(f"{prefix}{usage}", file=sys.stderr)


def _unwrap_structured_response(response, label: str = ""):
    """Return parsed structured output while preserving optional usage logging."""
    if not isinstance(response, dict) or "parsed" not in response:
        _log_cache_usage(response, label=label)
        return response

    _log_cache_usage(response, label=label)
    parsing_error = response.get("parsing_error")
    if parsing_error:
        raise ValueError(f"Structured output parsing failed: {parsing_error}")

    parsed = response.get("parsed")
    if parsed is None:
        raise ValueError("Structured output parser returned no parsed object")

    return parsed


def _safe_invoke(
    chain,
    params: dict,
    defaults: dict,
    label: str = "",
) -> object | None:
    """Invoke *chain* with retry-on-failure, returning *defaults* on error."""
    for attempt in range(3):
        try:
            response = chain.invoke(params)
            return _unwrap_structured_response(response, label=label)
        except Exception as exc:
            logger.warning(
                "Chain invoke attempt %d failed: %s", attempt + 1, exc
            )
    logger.error("All retries exhausted — returning defaults %s", defaults)
    return None


def classify_paper(
    chain,
    text: str,
    folder_year: int,
) -> dict[str, object]:
    """Classify one paper for eligibility and study design."""
    result = _safe_invoke(
        chain,
        {
            "folder_year": folder_year,
            "text": text,
        },
        CLASSIFICATION_DEFAULTS,
        label="classify_paper",
    )
    if result is None:
        return dict(CLASSIFICATION_DEFAULTS)

    if hasattr(result, "model_dump"):
        data = result.model_dump()
    else:
        data = dict(result)

    if data.get("publication_year") is None:
        data["publication_year"] = folder_year

    try:
        year = int(data["publication_year"])
    except (TypeError, ValueError):
        year = None

    if year is not None:
        data["publication_year"] = year
        data["date_in_range_2016_2025"] = 2016 <= year <= 2025

    data["include_for_counting"] = bool(
        is_human_studies_included(data.get("human_studies"))
        and data.get("english_only")
        and data.get("date_in_range_2016_2025")
    )

    for key, value in CLASSIFICATION_DEFAULTS.items():
        data.setdefault(key, value)

    return data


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
        label="confirmatory_suggestive",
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
        label=f"diagnostic:{subcategory}",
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
        label="timing",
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
        label="location",
    )
    if result is None:
        return {"Location Terms": 0}
    return {"Location Terms": result.location_terms}
