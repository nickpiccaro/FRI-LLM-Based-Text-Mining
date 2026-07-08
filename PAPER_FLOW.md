# Per-Paper LLM Workflow

This project runs two related LLM tasks on each full-text PDF:

1. classify the paper for eligibility and study type
2. count fracture-related infection (FRI) terminology in context

Classification can be used first to decide which papers should later be counted.

## Text Sent To The Model

For each PDF, the pipeline extracts all page text and removes the references section when a references-like heading appears near the end of the article.

The cleaned body text is cached locally so the same PDF does not need to be re-extracted for later classification or counting runs.

## Classification Prompt

The classification prompt asks the model to act as an orthopedic trauma and clinical epidemiology reviewer screening full-text FRI papers.

It returns structured fields only, without rationale text.

### Eligibility Checks

The model checks whether the paper is:

- `human_studies`
- `english_only`
- `date_in_range_2016_2025`

`human_studies` is a categorical field selected by the same classification prompt. It can be:

- `human_clinical`
- `human_review_or_guidance`
- `human_biological_or_lab`
- `human_cadaveric`
- `translational_mixed`
- `animal_or_veterinary_only`
- `unclear_but_human_applicable`
- `unclear_not_enough_context`

Human-applicable categories include clinical studies, human-focused reviews/guidelines, human samples or cell lines, cadaveric human studies, and mixed/translational papers framed around human FRI diagnosis, treatment, classification, or patient care. The main exclusion category is `animal_or_veterinary_only`.

The date rule is January 1, 2016 through December 31, 2025, inclusive.

The pipeline then calculates:

```text
include_for_counting =
    human_studies NOT IN {animal_or_veterinary_only, unclear_not_enough_context}
    AND english_only
    AND date_in_range_2016_2025
```

This makes inclusion reproducible while avoiding exclusion of mixed or translational papers that are still relevant to human FRI.

### Date Extraction

The model also extracts:

- `publication_year`
- `publication_date_text`

If the paper text does not clearly state a year, the year folder is used as supporting information.

### Broad Study Design

The model assigns one broad design:

- `prospective`
- `retrospective`
- `other`

Prospective clinical studies and randomized trials should be `prospective`.

Retrospective cohorts, chart reviews, case-control studies, case reports, and case series should be `retrospective`.

Reviews, editorials, letters, protocols, basic science, bibliometric/methodology papers, and unclear designs should be `other`.

### Study Type Flags

The granular study type fields are all true/false flags, and multiple flags can be true for one paper.

The current flags are:

- `prospective_study`
- `randomized_controlled_trial`
- `retrospective_study`
- `case_report`
- `basic_science`
- `systematic_review`
- `narrative_review`
- `editorial`
- `letter_to_editor`
- `study_protocol`
- `bibliometric_methodology`
- `in_vivo`

Example: a retrospective case report should have both `retrospective_study=True` and `case_report=True`.

The `in_vivo` flag is a study-type flag, not an inclusion criterion by itself.

## Classification Output

The classification CSV has one row per paper and includes:

- paper identifier fields: `Year`, `File`
- eligibility fields
- publication date fields
- broad study design
- granular study type flags

This output can be used to filter papers before running the more expensive count extraction.

## Counting Prompts

The count stage asks separate structured-output prompts for different FRI terminology groups.

All count prompts use the same core logic:

- count only predefined target terms
- count only when the term is used in an FRI, infection diagnosis, infection classification, or infection-context-specific way
- do not count terms from references
- do not count background-only discussion, unrelated methods language, statistical conclusions, guideline discussion, hypotheses, or unrelated medical contexts

### Confirmatory And Suggestive/Suspect Prompt

This prompt counts:

- `Confirmatory`
- `Suggestive or Suspect`

Target terms:

- Confirmatory: `confirmatory`, `confirmed`
- Suggestive/Suspect: `suggestive`, `suspect`

The prompt is designed to avoid false positives such as `our results confirm the hypothesis`.

### Diagnostic Subcategory Prompts

The pipeline asks one prompt for each diagnostic subcategory:

- `Confirmatory Clinical`
- `Suggestive Clinical`
- `Serum Inflammatory Markers`
- `Medical Imaging`
- `Microbiology`
- `Molecular Biology`
- `Histopathology`

Each prompt returns one integer count for that subcategory.

### Timing Prompt

This prompt counts infection timing terminology in two groups:

- `Acute/Chronic`
- `Early/Delayed/Late`

The model should count phrases like `chronic infection` or `early fracture-related infection`, but not unrelated phrases like `acute fracture`, `chronic pain`, `delayed union`, or `early mobilization`.

### Location Prompt

This prompt counts location/depth terminology:

- `Location Terms`

Target terms include:

- `superficial`
- `deep`
- `organ/space`
- `organ-space`
- `organ space`
- `organ and space`

The model should count phrases like `deep infection` or `superficial wound infection`, but not unrelated phrases like `deep tissue samples` or `organ failure`.

## Failure Logic

Each LLM call is retried up to three times.

If a count prompt fails, that count defaults to zero.

If classification fails, the paper defaults to not included:

```text
human_studies = unclear_not_enough_context
english_only = False
date_in_range_2016_2025 = False
include_for_counting = False
study_design_group = other
all study type flags = False
```

## Caching

There are two kinds of caching:

- local text cache: stores cleaned PDF text
- local classification cache: stores structured classification results

The prompts are also arranged to benefit from OpenAI server-side prompt caching when available: stable instructions first, paper text last.

To inspect OpenAI cache usage during live calls:

```powershell
$env:FRI_CACHE_DEBUG = "1"
```

Then look for usage fields such as:

```text
input_token_details.cache_read
```
