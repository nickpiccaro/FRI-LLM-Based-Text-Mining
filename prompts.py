"""Prompt templates, target search terms, and Pydantic output schemas."""

from typing import Literal

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# Target terms per category (the definitive list of terms to search for)
# ---------------------------------------------------------------------------

TARGET_TERMS: dict[str, list[str]] = {
    "Confirmatory": ["confirmatory", "confirmed"],
    "Suggestive": ["suggestive", "suspect"],
    "Confirmatory Clinical": [
        "fistula", "sinus", "wound breakdown",
        "purulent drainage", "purulent wound drainage", "pus",
    ],
    "Suggestive Clinical": [
        "redness", "fever", "joint effusion",
        "persistent wound drainage", "increasing wound drainage",
        "new-onset wound drainage",
    ],
    "Serum Inflammatory Markers": [
        "CRP", "C-reactive protein", "ESR",
        "erythrocyte sedimentation rate", "WBC",
        "white blood cell", "leukocyt*",
    ],
    "Medical Imaging": [
        "x-ray", "radiograph", "MRI", "magnetic resonance",
        "CT", "computed tomography", "PET", "bone scan",
        "nuclear imaging", "WBC scintigraphy",
    ],
    "Microbiology": [
        "bacterial culture", "positive culture", "deep tissue culture",
        "pathogen", "staphylococcus", "bacterial growth",
        "microbiolog*", "specimen", "microorganism",
    ],
    "Molecular Biology": [
        "PCR", "polymerase chain reaction",
        "next-generation sequencing", "NGS",
        "16S rRNA", "molecular",
    ],
    "Histopathology": [
        "biopsy", "neutrophil", "inflammation",
        "histopatholog*", "tissue specimen", "frozen section",
        "high-power field", "HPF",
    ],
    "Acute/Chronic": ["acute", "subacute", "chronic"],
    "Early/Delayed/Late": ["early", "delayed", "late"],
    "Location": [
        "superficial", "deep", "organ/space",
        "organ-space", "organ space", "organ and space",
    ],
}

# ---------------------------------------------------------------------------
# Subcategory descriptions (used in diagnostic-criteria prompts)
# ---------------------------------------------------------------------------

SUBCATEGORY_DESCRIPTIONS: dict[str, str] = {
    "Confirmatory Clinical": (
        "Clinical signs considered CONFIRMATORY criteria for fracture-related "
        "infection (FRI), such as the presence of a fistula, sinus tract, "
        "wound breakdown with exposed implant, purulent wound drainage, or pus."
    ),
    "Suggestive Clinical": (
        "Clinical signs considered SUGGESTIVE (but not confirmatory) criteria "
        "for fracture-related infection, such as redness, swelling, fever, "
        "joint effusion, or persistent/increasing/new-onset wound drainage."
    ),
    "Serum Inflammatory Markers": (
        "Laboratory serum inflammatory markers used in the diagnostic workup "
        "of fracture-related infection, including CRP (C-reactive protein), "
        "ESR (erythrocyte sedimentation rate), WBC / white blood cell count, "
        "and leukocytosis."
    ),
    "Medical Imaging": (
        "Medical imaging modalities referenced in the context of diagnosing "
        "or evaluating fracture-related infection, such as X-ray, radiograph, "
        "MRI, CT, PET scan, bone scan, nuclear imaging, or WBC scintigraphy."
    ),
    "Microbiology": (
        "Microbiological testing and findings in the context of diagnosing "
        "fracture-related infection, including bacterial culture, positive "
        "culture, deep tissue culture, pathogen identification, staphylococcus, "
        "bacterial growth, and microorganism detection."
    ),
    "Molecular Biology": (
        "Molecular biology techniques used in diagnosing fracture-related "
        "infection, including PCR (polymerase chain reaction), NGS "
        "(next-generation sequencing), 16S rRNA analysis, and other "
        "molecular diagnostic methods."
    ),
    "Histopathology": (
        "Histopathological analysis methods and findings used in diagnosing "
        "fracture-related infection, including biopsy, neutrophil counts, "
        "inflammation grading, tissue specimen analysis, frozen section, and "
        "high-power field (HPF) assessment."
    ),
}

# Ordered list of diagnostic subcategories (matches CSV column order)
DIAGNOSTIC_SUBCATEGORIES: list[str] = [
    "Confirmatory Clinical",
    "Suggestive Clinical",
    "Serum Inflammatory Markers",
    "Medical Imaging",
    "Microbiology",
    "Molecular Biology",
    "Histopathology",
]

CLASSIFICATION_PROMPT_VERSION = "paper_classification_v3"
CLASSIFICATION_SCHEMA_VERSION = "paper_classification_schema_v3"

HUMAN_STUDIES_EXCLUDED_FOR_COUNTING = {
    "animal_or_veterinary_only",
    "unclear_not_enough_context",
}

# ---------------------------------------------------------------------------
# Pydantic output schemas
# ---------------------------------------------------------------------------


class ConfirmatorySuggestiveCounts(BaseModel):
    """Counts for confirmatory and suggestive FRI terminology."""

    confirmatory: int = Field(
        description=(
            "Number of times confirmatory FRI terms appear "
            "in infection-related context"
        ),
    )
    suggestive_or_suspect: int = Field(
        description=(
            "Number of times suggestive or suspect FRI terms appear "
            "in infection-related context"
        ),
    )


class DiagnosticSubcategoryCounts(BaseModel):
    """Count for a single diagnostic subcategory."""

    count: int = Field(
        description=(
            "Number of times this diagnostic criterion is mentioned "
            "in FRI-related context"
        ),
    )


class TimingCounts(BaseModel):
    """Counts for timing classification terms."""

    acute_chronic: int = Field(
        description=(
            "Number of times acute/chronic appears as an "
            "infection timing classification"
        ),
    )
    early_delayed_late: int = Field(
        description=(
            "Number of times early/delayed/late appears as an "
            "infection timing classification"
        ),
    )


class LocationCounts(BaseModel):
    """Counts for location specification terms."""

    location_terms: int = Field(
        description=(
            "Number of times location terms (superficial/deep/organ-space) "
            "appear in FRI classification context"
        ),
    )


class PaperClassification(BaseModel):
    """Compact paper-level eligibility and study-design classification."""

    human_studies: Literal[
        "human_clinical",
        "human_review_or_guidance",
        "human_biological_or_lab",
        "human_cadaveric",
        "translational_mixed",
        "animal_or_veterinary_only",
        "unclear_but_human_applicable",
        "unclear_not_enough_context",
    ] = Field(
        description=(
            "Categorical human-study/applicability tag. Use human_clinical "
            "for original human patient studies; human_review_or_guidance for "
            "human-focused reviews, guidelines, protocols, editorials, "
            "methods, or bibliometrics; human_biological_or_lab for human "
            "samples, isolates, specimens, tissue, data, or cell lines; "
            "human_cadaveric for cadaveric human work; translational_mixed "
            "for mixed human/non-human or animal-model evidence applied to "
            "human FRI; animal_or_veterinary_only only for animal-only or "
            "veterinary-only work with no human FRI applicability; "
            "unclear_but_human_applicable when the population is unclear but "
            "the paper is framed around human FRI or clinical orthopedic "
            "trauma care; unclear_not_enough_context only when human "
            "applicability cannot be inferred."
        ),
    )
    english_only: bool = Field(
        description=(
            "True if the article text is in English. False if the article is "
            "primarily non-English or mixed-language in a way that prevents "
            "English-only classification."
        ),
    )
    date_in_range_2016_2025: bool = Field(
        description=(
            "True if the publication date is January 1, 2016 through "
            "December 31, 2025 inclusive."
        ),
    )
    include_for_counting: bool = Field(
        description=(
            "True only when human_studies is neither animal_or_veterinary_only "
            "nor unclear_not_enough_context, and english_only and "
            "date_in_range_2016_2025 are true."
        ),
    )
    publication_year: int | None = Field(
        default=None,
        description=(
            "Best inferred publication year from the paper text or supplied "
            "folder year."
        ),
    )
    publication_date_text: str = Field(
        description=(
            "Shortest available publication date text, such as '2023', "
            "'March 2023', or an empty string if not found."
        ),
    )
    study_design_group: Literal["prospective", "retrospective", "other"] = Field(
        description=(
            "Broad study design group. Use prospective for prospective "
            "clinical designs, retrospective for retrospective clinical "
            "designs, and other for reviews, editorials, protocols, basic "
            "science, bibliometrics, letters, or unclear designs."
        ),
    )
    prospective_study: bool = Field(description="True for prospective studies.")
    randomized_controlled_trial: bool = Field(
        description="True for randomized controlled trials."
    )
    retrospective_study: bool = Field(
        description="True for retrospective studies or retrospective cohorts."
    )
    case_report: bool = Field(
        description="True for case reports or small case series."
    )
    basic_science: bool = Field(
        description=(
            "True for bench, laboratory, cadaver, animal, in vitro, or other "
            "basic science work."
        ),
    )
    systematic_review: bool = Field(
        description="True for systematic reviews or meta-analyses."
    )
    narrative_review: bool = Field(
        description="True for narrative, scoping, educational, or non-systematic reviews."
    )
    editorial: bool = Field(description="True for editorials or commentaries.")
    letter_to_editor: bool = Field(
        description="True for letters to the editor or correspondence."
    )
    study_protocol: bool = Field(
        description="True for published protocols or trial protocol papers."
    )
    bibliometric_methodology: bool = Field(
        description="True for bibliometric or methodology-focused papers."
    )
    in_vivo: bool = Field(
        description=(
            "True when the paper describes in vivo non-human or experimental "
            "living-subject work. This is a study-type flag, not an inclusion "
            "criterion by itself."
        ),
    )


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

PAPER_CLASSIFICATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert orthopedic trauma and clinical epidemiology "
            "reviewer screening full-text papers for a fracture-related "
            "infection terminology project.\n\n"
            "Return only the requested structured output. Do not include "
            "rationales, citations, quoted evidence, or extra fields.\n\n"
            "INCLUSION RULES:\n"
            "- human_studies is one categorical field, not eight separate "
            "prompts. Select exactly one tag from the schema based on the "
            "paper's main population and human applicability.\n"
            "- Use human_clinical for original studies of human patients, "
            "including prospective studies, retrospective cohorts, RCTs, "
            "case-control studies, case reports, and case series.\n"
            "- Use human_review_or_guidance for reviews, systematic reviews, "
            "guidelines, consensus statements, editorials, letters, protocols, "
            "bibliometric/methodology papers, or educational articles about "
            "human FRI care.\n"
            "- Use human_biological_or_lab for bench, laboratory, in vitro, "
            "or basic-science papers using human tissue, clinical specimens, "
            "isolates, implants, data, or human cell lines.\n"
            "- Use human_cadaveric for human cadaveric studies relevant to "
            "orthopedic trauma, implants, infection, anatomy, or FRI.\n"
            "- Use translational_mixed for mixed human/animal, animal-model, "
            "or non-human in vivo work when the findings are framed as "
            "supporting human FRI diagnosis, classification, prevention, "
            "treatment, or patient care.\n"
            "- Use animal_or_veterinary_only only when the paper is clearly "
            "animal-only or veterinary-only with no human FRI applicability.\n"
            "- Use unclear_but_human_applicable when the population is not "
            "perfectly clear, but the paper is framed around human "
            "fracture-related infection, orthopedic trauma, clinical "
            "diagnosis, treatment, or patient care.\n"
            "- Use unclear_not_enough_context only when there is not enough "
            "information to infer human applicability.\n"
            "- english_only is true only if the article text is English.\n"
            "- date_in_range_2016_2025 is true only for publication dates from "
            "January 1, 2016 through December 31, 2025 inclusive.\n"
            "- include_for_counting must be true when human_studies is any "
            "category except animal_or_veterinary_only or "
            "unclear_not_enough_context, and english_only and "
            "date_in_range_2016_2025 are true.\n\n"
            "DATE RULES:\n"
            "- Prefer the publication date or year stated in the paper text.\n"
            "- If the text does not clearly state a publication year, use the "
            "folder year supplied by the caller.\n"
            "- publication_date_text should be the shortest text that supports "
            "the inferred date, or an empty string if no date text is found.\n\n"
            "STUDY DESIGN RULES:\n"
            "- study_design_group must be exactly one of: prospective, "
            "retrospective, other.\n"
            "- Use prospective for prospective clinical studies and RCTs.\n"
            "- Use retrospective for retrospective clinical cohorts, chart "
            "reviews, retrospective case-control studies, and retrospective "
            "case reports/case series.\n"
            "- Use other for reviews, editorials, letters, protocols, basic "
            "science, bibliometric/methodology papers, and unclear designs.\n"
            "- Granular study type fields are multi-label booleans. Set every "
            "applicable flag to true. For example, a retrospective case report "
            "should have both retrospective_study and case_report true.\n"
            "- randomized_controlled_trial should also imply "
            "prospective_study=true unless the paper is only discussing an RCT "
            "in a review or protocol.\n"
            "- study_protocol is true for protocol papers even if the planned "
            "study would later be prospective or randomized.\n"
            "- in_vivo is for non-human or experimental living-subject work. "
            "It is independent from inclusion and does not by itself exclude "
            "a paper from counting.\n\n"
            "The text may have PDF extraction artifacts. Use the overall "
            "content, title, abstract, methods, and publication metadata when "
            "available.",
        ),
        (
            "human",
            "Folder year: {folder_year}\n\n"
            "Paper text:\n{text}",
        ),
    ]
)

CONFIRMATORY_SUGGESTIVE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert in orthopedic trauma surgery and "
            "fracture-related infection (FRI) classification. "
            "Your task is to count how many times CONFIRMATORY and "
            "SUGGESTIVE/SUSPECT terminology appears in the provided text, "
            "BUT ONLY when used in the context of infection, suspected "
            "infection, or the FRI classification system.\n\n"
            "CONFIRMATORY TARGET TERMS (definitive list): "
            "{confirmatory_terms}\n"
            "SUGGESTIVE/SUSPECT TARGET TERMS (definitive list): "
            "{suggestive_terms}\n\n"
            "OTHER SECTIONS (for awareness only to not double count — do NOT count these "
            "here):\n{other_sections}\n\n"
            "RULES:\n"
            "- Count ONLY these specific terms. The only acceptable "
            "variations are: (1) trivial spelling differences such as "
            "plural/singular forms, British/American spelling, or minor "
            "formatting; and (2) direct synonyms that are medically "
            "interchangeable names for the exact same thing. Do NOT expand "
            "beyond direct synonyms to broader or tangentially related "
            "concepts.\n"
            "- Terms ending with * are stem matches — count any word that "
            "begins with that stem (e.g., 'leukocyt*' matches leukocyte, "
            "leukocytes, leukocytosis, etc.).\n"
            "- Count every individual appearance of a matching term. If a "
            "term appears N times in infection-related context, return N "
            "— not 1.\n"
            "- Count an occurrence only if that specific use of the term "
            "directly refers to an infection, suspected infection, an "
            "infection episode, or an infection diagnosis/classification. "
            "The term must be used to say that an infection IS or IS NOT "
            "present, or that infection is strongly suspected.\n"
            "- Positive examples (COUNT): 'the infection was confirmed', "
            "'these findings are highly suggestive of fracture-related "
            "infection', 'infection was suspected based on clinical signs'.\n"
            "- Negative examples (DO NOT COUNT): 'this confirms the lack of "
            "standardized guidelines with respect to diagnosis and treatment "
            "of FRI', 'our results confirm the hypothesis', 'this suggests a "
            "need for further research', where the confirmatory/suggestive "
            "word refers to guidelines, hypotheses, recommendations, or study "
            "findings rather than the presence or absence of infection.\n"
            "- Do NOT count uses that refer to guidelines, recommendations, "
            "study design, statistical results, general conclusions, or other "
            "non-infection concepts, even if infection is mentioned elsewhere "
            "in the sentence or paragraph.\n"
            "- The terms listed under OTHER SECTIONS are counted separately. "
            "Do not count them in this section. Try to limit false "
            "positives.\n"
            "- If the text includes a References, Bibliography, Works Cited, "
            "or similar section listing cited sources, do not count any terms "
            "that appear within that section; ignore that portion entirely.\n"
            "- The text you receive may be a partial excerpt from a larger "
            "article.\n"
            "- Return ONLY the requested structured output with integer "
            "counts.",
        ),
        ("human", "{text}"),
    ]
)

DIAGNOSTIC_SUBCATEGORY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert in orthopedic trauma surgery and "
            "fracture-related infection (FRI) diagnostics. Your task is to "
            "count how many times terminology related to the diagnostic "
            'subcategory "{subcategory_name}" appears in the provided text.\n\n'
            "SUBCATEGORY DESCRIPTION: {subcategory_description}\n\n"
            "TARGET TERMS (definitive list): {target_terms}\n\n"
            "OTHER SECTIONS (for awareness only to not double count — do NOT count these "
            "here):\n{other_sections}\n\n"
            "RULES:\n"
            "- Count ONLY these specific terms. The only acceptable "
            "variations are: (1) trivial spelling differences such as "
            "plural/singular forms, British/American spelling, or minor "
            "formatting; and (2) direct synonyms that are medically "
            "interchangeable names for the exact same thing (e.g. "
            "'white blood cell' and 'leukocyte', 'CRP' and 'C-reactive "
            "protein'). Do NOT expand beyond direct synonyms to broader "
            "or tangentially related concepts.\n"
            "- Terms ending with * are stem matches — count any word that "
            "begins with that stem (e.g., 'leukocyt*' matches leukocyte, "
            "leukocytes, leukocytosis, etc.).\n"
            "- Count every individual appearance of a matching term. If a "
            "term appears N times in infection-related context, return N "
            "— not 1.\n"
            "- Count an occurrence only if that specific use of the term "
            "refers to evaluating, diagnosing, or classifying a specific "
            "fracture-related or musculoskeletal infection episode in a "
            "patient or cohort (for example, being used as a diagnostic "
            "criterion, test, or result that supports or refutes the presence "
            "of infection) — not merely because infection is mentioned "
            "elsewhere in the sentence or paragraph.\n"
            "- Positive examples (COUNT): 'CRP was used to diagnose FRI', "
            "'MRI confirmed the presence of infection', 'histology showed "
            "neutrophil infiltration consistent with infection', 'deep tissue "
            "culture grew Staphylococcus aureus indicating infection'.\n"
            "- Negative examples (DO NOT COUNT): 'This confirms the lack of "
            "standardized guidelines for diagnosis and treatment of FRI', "
            "'we discuss microbiological methods used in FRI research', "
            "'MRI is an important tool in musculoskeletal imaging', where the "
            "target term is mentioned in general background, methods, or "
            "conceptual discussion and is not actually being used to decide "
            "whether infection is present in a clinical case.\n"
            "- Mere proximity to the word 'infection' is not sufficient. The "
            "term must play a semantic role in evaluating, diagnosing, or "
            "classifying infection. Do NOT count terms used in unrelated "
            "medical contexts.\n"
            "- The terms listed under OTHER SECTIONS are counted separately. "
            "Do not count them in this section. Try to limit false "
            "positives.\n"
            "- If the text includes a References, Bibliography, Works Cited, "
            "or similar section listing cited sources, do not count any terms "
            "that appear within that section; ignore that portion entirely.\n"
            "- The text you receive may be a partial excerpt from a larger "
            "article.\n"
            "- Return ONLY the requested structured output with the "
            "integer count.",
        ),
        ("human", "{text}"),
    ]
)

TIMING_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert in orthopedic trauma surgery and "
            "fracture-related infection (FRI) classification. Your task is "
            "to count how many times TIMING CLASSIFICATION terms appear in "
            "the provided text, BUT ONLY when used to classify the timing "
            "of an infection or fracture-related infection.\n\n"
            "ACUTE/CHRONIC TARGET TERMS (definitive list): "
            "{acute_chronic_terms}\n"
            "EARLY/DELAYED/LATE TARGET TERMS (definitive list): "
            "{early_delayed_late_terms}\n\n"
            "OTHER SECTIONS (for awareness only to not double count — do NOT count these "
            "here):\n{other_sections}\n\n"
            "RULES:\n"
            "- Count ONLY these specific terms. The only acceptable "
            "variations are: (1) trivial spelling differences such as "
            "plural/singular forms, British/American spelling, or minor "
            "formatting; and (2) direct synonyms that are medically "
            "interchangeable names for the exact same thing. Do NOT expand "
            "beyond direct synonyms to broader or tangentially related "
            "concepts.\n"
            "- Terms ending with * are stem matches — count any word that "
            "begins with that stem (e.g., 'leukocyt*' matches leukocyte, "
            "leukocytes, leukocytosis, etc.).\n"
            "- Count every individual appearance of a matching term. If a "
            "term appears N times in infection-related context, return N "
            "— not 1.\n"
            "- Count an occurrence only if that specific use of the timing "
            "term refers to the timing of an infection or FRI (e.g. 'acute "
            "infection', 'subacute infection', 'chronic osteomyelitis', "
            "'early fracture-related infection', 'late infection after "
            "osteosynthesis' count). Timing terms must modify infection or a "
            "clear infection synonym.\n"
            "- Do NOT count timing terms when they describe non-infection "
            "entities or processes such as 'acute fracture', 'chronic pain', "
            "'early mobilization', 'delayed union', follow-up periods, or "
            "study design time points, even if infection is mentioned "
            "elsewhere in the sentence or article.\n"
            "- The terms listed under OTHER SECTIONS are counted separately. "
            "Do not count them in this section. Try to limit false "
            "positives.\n"
            "- If the text includes a References, Bibliography, Works Cited, "
            "or similar section listing cited sources, do not count any terms "
            "that appear within that section; ignore that portion entirely.\n"
            "- The text you receive may be a partial excerpt from a larger "
            "article.\n"
            "- Return ONLY the requested structured output with integer "
            "counts.",
        ),
        ("human", "{text}"),
    ]
)

LOCATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert in orthopedic trauma surgery and "
            "fracture-related infection (FRI) classification. Your task is "
            "to count how many times LOCATION SPECIFICATION terms appear in "
            "the provided text, BUT ONLY when used to classify the anatomical "
            "depth or location of an infection.\n\n"
            "TARGET TERMS (definitive list): {location_terms}\n\n"
            "OTHER SECTIONS (for awareness only to not double count — do NOT count these "
            "here):\n{other_sections}\n\n"
            "RULES:\n"
            "- Count ONLY these specific terms. The only acceptable "
            "variations are: (1) trivial spelling differences such as "
            "plural/singular forms, British/American spelling, or minor "
            "formatting; and (2) direct synonyms that are medically "
            "interchangeable names for the exact same thing. Do NOT expand "
            "beyond direct synonyms to broader or tangentially related "
            "concepts.\n"
            "- Terms ending with * are stem matches — count any word that "
            "begins with that stem (e.g., 'leukocyt*' matches leukocyte, "
            "leukocytes, leukocytosis, etc.).\n"
            "- Count every individual appearance of a matching term. If a "
            "term appears N times in infection-related context, return N "
            "— not 1.\n"
            "- Count an occurrence only if that specific use of the term "
            "refers to the depth or location of an infection, abscess, "
            "osteomyelitis, wound infection, or closely related infection "
            "entity (e.g. 'deep infection', 'superficial wound infection', "
            "'infection extended into the organ/space'). The location term "
            "must modify or clearly describe the infection itself.\n"
            "- Do NOT count uses where the location term is applied to other "
            "structures or concepts rather than the infection, such as 'deep "
            "tissue samples', 'superficial layer of the skin', 'organ "
            "failure', 'organ donation', or 'organ space' used purely as an "
            "anatomical or surgical description without explicitly stating "
            "that infection is present at that location.\n"
            "- Co-occurrence of infection elsewhere in the sentence is not "
            "sufficient if the location term itself is not describing the "
            "location or depth of the infection.\n"
            "- The terms listed under OTHER SECTIONS are counted separately. "
            "Do not count them in this section. Try to limit false "
            "positives.\n"
            "- If the text includes a References, Bibliography, Works Cited, "
            "or similar section listing cited sources, do not count any terms "
            "that appear within that section; ignore that portion entirely.\n"
            "- The text you receive may be a partial excerpt from a larger "
            "article.\n"
            "- Return ONLY the requested structured output with the "
            "integer count.",
        ),
        ("human", "{text}"),
    ]
)
