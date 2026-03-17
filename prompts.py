"""Prompt templates, target search terms, and Pydantic output schemas."""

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


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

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
