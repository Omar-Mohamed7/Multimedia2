"""
QA Dataset Generation from MIMIC-CXR Reports
=============================================

Since no QA dataset is provided, we generate one using two strategies:

Strategy 1 — Template-based extraction
  Rule patterns extract factual QA pairs directly from report text.
  Fast, deterministic, covers common findings.

Strategy 2 — LLM-based generation
  MedGemma is prompted to generate diverse QA pairs from each report.
  Slower but produces richer, more varied questions.

Output format
-------------
[
  {
    "report_id": "...",
    "image_path": "...",
    "report_text": "...",
    "question": "Is there evidence of cardiomegaly?",
    "answer": "Yes, the cardiac silhouette is enlarged.",
    "source": "template" | "llm",
    "category": "cardiac" | "pulmonary" | "pleural" | "bones" | "general"
  },
  ...
]
"""

from __future__ import annotations

import json
import re
import argparse
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm


# ── Template-based QA patterns ────────────────────────────────────────────────

# Each entry: (category, question_template, answer_extraction_regex)
TEMPLATE_PATTERNS = [
    # Cardiac
    (
        "cardiac",
        "Is there evidence of cardiomegaly?",
        r"(cardiomegaly|cardiac silhouette is enlarged|enlarged heart|cardiac enlargement)",
        lambda m, text: (
            "Yes, " + _extract_sentence(text, m.group(0))
            if m else "No cardiomegaly is identified."
        ),
    ),
    (
        "cardiac",
        "What is the appearance of the cardiac silhouette?",
        r"cardiac silhouette[^.]*\.",
        lambda m, text: m.group(0).strip() if m else "The cardiac silhouette is normal in size.",
    ),
    # Pulmonary
    (
        "pulmonary",
        "Are the lungs clear?",
        r"(lung|lungs)[^.]*\.",
        lambda m, text: m.group(0).strip() if m else "The lungs appear clear.",
    ),
    (
        "pulmonary",
        "Is there evidence of pneumonia or consolidation?",
        r"(pneumonia|consolidation|infiltrat)[^.]*\.",
        lambda m, text: (
            "Yes, " + m.group(0).strip()
            if m else "No pneumonia or consolidation is identified."
        ),
    ),
    (
        "pulmonary",
        "Is there pulmonary edema?",
        r"(pulmonary edema|vascular congestion|interstitial edema)[^.]*\.",
        lambda m, text: (
            "Yes, " + m.group(0).strip()
            if m else "No pulmonary edema is identified."
        ),
    ),
    # Pleural
    (
        "pleural",
        "Is there a pleural effusion?",
        r"(pleural effusion|pleural fluid)[^.]*\.",
        lambda m, text: (
            "Yes, " + m.group(0).strip()
            if m else "No pleural effusion is identified."
        ),
    ),
    (
        "pleural",
        "Is there a pneumothorax?",
        r"(pneumothorax)[^.]*\.",
        lambda m, text: (
            "Yes, " + m.group(0).strip()
            if m else "No pneumothorax is identified."
        ),
    ),
    # Mediastinum
    (
        "mediastinum",
        "What is the appearance of the mediastinum?",
        r"(mediastinum|mediastinal)[^.]*\.",
        lambda m, text: m.group(0).strip() if m else "The mediastinum appears unremarkable.",
    ),
    # General
    (
        "general",
        "What are the main findings on this chest X-ray?",
        r"(impression|findings)[^:]*:(.*?)(?=\n\n|\Z)",
        lambda m, text: m.group(2).strip() if m else _extract_first_sentence(text),
    ),
    (
        "general",
        "Is this chest X-ray normal?",
        r"(no acute|no significant|unremarkable|normal|within normal limits)",
        lambda m, text: (
            "Yes, the X-ray appears within normal limits."
            if m else "No, abnormalities are present. " + _extract_first_sentence(text)
        ),
    ),
]


def _extract_sentence(text: str, keyword: str) -> str:
    """Extract the sentence containing the keyword."""
    for sentence in text.split("."):
        if keyword.lower() in sentence.lower():
            return sentence.strip() + "."
    return keyword


def _extract_first_sentence(text: str) -> str:
    """Extract the first meaningful sentence from a report."""
    sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 20]
    return (sentences[0] + ".") if sentences else text[:150]


# ── Template-based generation ─────────────────────────────────────────────────

def generate_template_qa(
    report_id: str,
    report_text: str,
    image_path: str = "",
) -> list[dict]:
    """
    Generate QA pairs from a single report using templates.

    Applies every pattern; only emits a pair if the pattern fires
    (for yes/no questions) or if a default answer is available.
    """
    qa_pairs = []
    text_lower = report_text.lower()

    for category, question, pattern, answer_fn in TEMPLATE_PATTERNS:
        match = re.search(pattern, report_text, re.IGNORECASE | re.DOTALL)
        # Always emit the pair — positive and negative answers are both valid
        try:
            answer = answer_fn(match, report_text)
        except Exception:
            continue

        if answer and len(answer) > 5:
            qa_pairs.append(
                {
                    "report_id": report_id,
                    "image_path": image_path,
                    "report_text": report_text,
                    "question": question,
                    "answer": answer,
                    "source": "template",
                    "category": category,
                }
            )

    return qa_pairs


# ── LLM-based generation ──────────────────────────────────────────────────────

LLM_QA_PROMPT = """You are a radiology educator creating exam questions from a radiology report.

Report:
{report}

Generate exactly 3 question-answer pairs from this report. The questions should test clinical understanding.
Cover different aspects: specific findings, clinical significance, and differential diagnosis.

Output ONLY valid JSON (no markdown, no preamble):
[
  {{"question": "...", "answer": "...", "category": "cardiac|pulmonary|pleural|bones|general"}},
  {{"question": "...", "answer": "...", "category": "..."}},
  {{"question": "...", "answer": "...", "category": "..."}}
]"""


def generate_llm_qa(
    report_id: str,
    report_text: str,
    image_path: str = "",
    model=None,  # Optional MedGemmaModel instance
) -> list[dict]:
    """
    Generate QA pairs using MedGemma as a teacher model.

    Parameters
    ----------
    report_id   : identifier for this report
    report_text : the radiology report text
    image_path  : path to corresponding X-ray (not used by LLM-only path)
    model       : MedGemmaModel instance (text-only mode — pass a dummy image)

    Returns
    -------
    list of QA dicts
    """
    if model is None:
        return []

    from PIL import Image
    import numpy as np

    # Create a blank placeholder image for text-only generation
    dummy_image = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    prompt = LLM_QA_PROMPT.format(report=report_text[:1500])

    try:
        raw_output = model.answer_question(
            image=dummy_image,
            question=prompt,
            context="",
            max_new_tokens=512,
            temperature=0.7,
        )

        # Extract JSON from the output
        json_match = re.search(r"\[.*\]", raw_output, re.DOTALL)
        if not json_match:
            return []

        pairs = json.loads(json_match.group(0))
        result = []
        for p in pairs:
            if "question" in p and "answer" in p:
                result.append(
                    {
                        "report_id": report_id,
                        "image_path": image_path,
                        "report_text": report_text,
                        "question": p["question"],
                        "answer": p["answer"],
                        "source": "llm",
                        "category": p.get("category", "general"),
                    }
                )
        return result

    except (json.JSONDecodeError, Exception) as e:
        print(f"[QA Gen] LLM generation failed for {report_id}: {e}")
        return []


# ── Main dataset builder ──────────────────────────────────────────────────────

def build_qa_dataset(
    csv_path: str,
    output_path: str,
    text_column: str = "text",
    id_column: str = "study_id",
    image_column: Optional[str] = None,
    max_reports: Optional[int] = None,
    use_llm: bool = False,
    llm_model=None,
) -> list[dict]:
    """
    Build a QA dataset from a MIMIC-CXR CSV file.

    Parameters
    ----------
    csv_path     : path to mimic_cxr.csv (with a 'text' column for reports)
    output_path  : where to save qa_pairs.json
    text_column  : column name for report text
    id_column    : column name for report ID
    image_column : column name for image path (optional)
    max_reports  : limit number of reports processed (for development)
    use_llm      : whether to also run LLM-based generation
    llm_model    : MedGemmaModel instance (required if use_llm=True)

    Returns
    -------
    list of QA pair dicts
    """
    print(f"[QA Dataset] Loading {csv_path} …")
    df = pd.read_csv(csv_path)

    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found. Available: {df.columns.tolist()}")

    df = df.dropna(subset=[text_column])
    if max_reports:
        df = df.head(max_reports)

    print(f"[QA Dataset] Processing {len(df)} reports …")

    all_qa_pairs = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Generating QA"):
        report_id = str(row.get(id_column, row.name))
        report_text = str(row[text_column])
        image_path = str(row[image_column]) if image_column and image_column in df.columns else ""

        # Template-based (always)
        template_pairs = generate_template_qa(report_id, report_text, image_path)
        all_qa_pairs.extend(template_pairs)

        # LLM-based (optional)
        if use_llm and llm_model:
            llm_pairs = generate_llm_qa(report_id, report_text, image_path, llm_model)
            all_qa_pairs.extend(llm_pairs)

    print(f"[QA Dataset] Generated {len(all_qa_pairs)} QA pairs")
    print(f"  Template: {sum(1 for p in all_qa_pairs if p['source'] == 'template')}")
    print(f"  LLM:      {sum(1 for p in all_qa_pairs if p['source'] == 'llm')}")

    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_qa_pairs, f, indent=2)

    print(f"[QA Dataset] Saved to {output_path}")
    return all_qa_pairs


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate QA dataset from MIMIC-CXR")
    parser.add_argument("--input", required=True, help="Path to mimic_cxr.csv")
    parser.add_argument("--output", default="data/qa_pairs.json", help="Output JSON path")
    parser.add_argument("--text-col", default="text", help="Report text column name")
    parser.add_argument("--id-col", default="study_id", help="Report ID column name")
    parser.add_argument("--max-reports", type=int, default=None, help="Limit rows (for dev)")
    parser.add_argument("--use-llm", action="store_true", help="Also use MedGemma for generation")
    args = parser.parse_args()

    llm = None
    if args.use_llm:
        import os
        from src.models.medgemma_model import MedGemmaModel
        llm = MedGemmaModel(hf_token=os.getenv("HF_TOKEN"))

    build_qa_dataset(
        csv_path=args.input,
        output_path=args.output,
        text_column=args.text_col,
        id_column=args.id_col,
        max_reports=args.max_reports,
        use_llm=args.use_llm,
        llm_model=llm,
    )
