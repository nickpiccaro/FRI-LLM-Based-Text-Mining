# Context-Driven Fracture-Related Infection (FRI) Terminology Mining

This repository contains a context-aware LLM pipeline for counting fracture-related infection (FRI) terminology in full-text PDFs. It was designed to reduce misleading term matches where a keyword appears in text but is not actually being used to diagnose, classify, or describe infection.

## Why This Exists

Traditional keyword matching can overcount terms such as `confirmed`, `suggestive`, `acute`, or `deep` when they are used in unrelated contexts (for example, confirming a hypothesis rather than confirming infection). This project addresses that by combining:

- Explicit term dictionaries by diagnostic category.
- Prompt-level rules requiring infection-specific semantic context.
- Structured LLM outputs (typed schemas) for stable downstream CSV export.
- Reference-section stripping to avoid counting terms from bibliography entries.

This is particularly useful for studying adherence to post-2018 FRI reporting frameworks, while also being adaptable to other clinical terminology audits.

## What The Pipeline Does

1. Discovers PDFs from year subfolders (`FullTexts/<year>/*.pdf`).
2. Extracts page text from each PDF.
3. Removes trailing references/bibliography sections.
4. Runs confirmatory vs suggestive/suspect term counting with infection-context constraints.
5. Runs diagnostic subcategory counting (clinical, labs, imaging, microbiology, molecular, histopathology).
6. Runs timing classification counting (acute/chronic and early/delayed/late).
7. Runs location term counting (superficial/deep/organ-space).
8. Saves one row per article to a CSV.

## Repository Files

- `pipeline.py`: Main CLI and article-level orchestration.
- `llm_counts.py`: LLM initialization, chain builders, invocation helpers.
- `prompts.py`: Term dictionaries, prompt templates, structured output schemas.
- `pdf_io.py`: PDF reading, references stripping, chunk helper, PDF discovery.

## Input Folder Setup

Expected structure:

```text
FRI LLM Based Text Mining/
  pipeline.py
  llm_counts.py
  prompts.py
  pdf_io.py
  FullTexts/
    2017/
      article_a.pdf
      article_b.pdf
    2018/
      article_c.pdf
    ...
    2025/
      article_z.pdf
```

Notes:

- `discover_pdfs()` currently scans years `2017` through `2025` by default.
- Year folders outside that range will be ignored unless you update `pdf_io.py`.

## Environment Setup

### 1) Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3) Configure model provider via `.env`

Create a `.env` file in the project root.

Default setup (Google GenAI):

```env
MODEL_PROVIDER=google_genai
MODEL_NAME=gemini-2.5-flash
GOOGLE_API_KEY=your_google_api_key_here
```

Alternative setup (OpenAI, optional provider package required):

```env
MODEL_PROVIDER=openai
MODEL_NAME=gpt-4.1-mini
OPENAI_API_KEY=your_openai_api_key_here
```

`llm_counts.py` loads environment values automatically with `python-dotenv`.

## Running The Pipeline

Basic run:

```bash
python pipeline.py --input-root FullTexts --output fri_llm.csv
```

Test run on first 5 PDFs:

```bash
python pipeline.py --input-root FullTexts --output fri_llm_test.csv --limit 5
```

CLI arguments:

- `--input-root`: Root directory containing year subfolders of PDFs.
- `--output`: Output CSV file path.
- `--limit`: Optional number of PDFs to process for quick testing.

## Output Columns

The CSV contains one row per PDF with these fields:

- `Year`
- `File`
- `Confirmatory`
- `Suggestive or Suspect`
- `Confirmatory Clinical Terms`
- `Suggestive Clinical Terms`
- `Serum Inflammatory Markers Terms`
- `Medical Imaging Terms`
- `Microbiology Terms`
- `Molecular Biology Terms`
- `Histopathology Terms`
- `Acute/Chronic`
- `Early/Delayed/Late`
- `Location Terms`

## Context-Aware Design Choices

The prompts in `prompts.py` are written to reduce false positive context matches and improve robustness to real-world terminology variation:

- Count only predefined target terms for each section.
- Allow minor spelling/format differences and direct clinical synonyms.
- Require infection-specific usage for each counted occurrence.
- Do not count terms used in background, methods-only, or non-diagnostic contexts.
- Do not count terms from reference lists.
- Avoid cross-category double counting by exposing other categories as awareness-only exclusions.

This design is especially relevant to your use case where words like `confirmatory`, `suggestive`, or `confirmed` are often used in non-infection contexts.

## Customization

Common edits for new studies:

- Update term lists in `TARGET_TERMS` (`prompts.py`).
- Refine subcategory descriptions in `SUBCATEGORY_DESCRIPTIONS`.
- Modify prompt instructions to tighten or relax context requirements.
- Add/remove output categories by updating `TARGET_TERMS`, prompt schema classes, count helper functions, and `CSV_COLUMNS` in `pipeline.py`.
- Adjust year scan range in `discover_pdfs()` (`pdf_io.py`).

## Generalizability Beyond FRI

This framework can be adapted to other medical text-mining tasks where context matters as much as keyword presence, for example:

- Infection classification frameworks in other specialties.
- Oncology staging/reporting terminology adherence.
- Guideline-concordant language audits in radiology/pathology.
- Pharmacovigilance terms where sentiment/context affects interpretation.

Generalization strategy:

- Replace the term ontology.
- Rewrite prompts for the target domain's context logic.
- Keep structured output parsing and CSV aggregation unchanged.

## Known Limitations

- PDF extraction quality depends on source formatting and OCR quality.
- LLM outputs can still vary slightly across providers/models.
- Current implementation processes each article as a single text block; very long papers may require chunking for token/context limits.
- Accuracy depends on prompt quality and term dictionary completeness.

## Reproducibility Tips

- Pin package versions in `requirements.txt` (or freeze to `requirements-lock.txt`).
- Keep `MODEL_PROVIDER` and `MODEL_NAME` fixed across runs.
- Keep temperature at `0.0` (already default in `get_llm()`).
- Pilot with `--limit` and manually audit a subset of outputs.

## Troubleshooting

- Missing API key errors: Confirm `.env` exists in the project root and the provider-specific key name is correct (`GOOGLE_API_KEY`, `OPENAI_API_KEY`, etc.).
- No PDFs processed: Confirm folder naming matches numeric years (`2017`, `2018`, ...) and confirm `--input-root` points to the correct directory.
- Unexpectedly low or high counts: Manually inspect extracted text for OCR issues, refine prompt constraints in `prompts.py`, and validate whether unmatched variants should be added to `TARGET_TERMS`.

## Suggested Citation Context (for manuscript use)

If you publish this as a methods-focused paper, a useful framing is:

- The clinical problem: term-level audits of FRI literature are vulnerable to context-insensitive counting.
- The technical contribution: a prompt-constrained, structured-output LLM approach that performs context-dependent terminology extraction.
- The translational value: reusable framework for guideline adherence studies in clinical literature.
