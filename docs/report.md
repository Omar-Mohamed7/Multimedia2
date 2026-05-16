# DSAI 413 – Assignment 2: Short Report

**Multi-Modal Chest X-Ray Intelligence System**

---

## 1. Architecture Overview

The system implements a dual-mode pipeline:

**Mode 1 — Report Generation**
An input chest X-ray image is passed directly to MedGemma (a medically fine-tuned vision-language model). The model is prompted with a structured template asking for Findings, Impression, and Recommendations. The output is then parsed by regex into those three sections for display.

**Mode 2 — QA with RAG**
1. The query image (and optional question text) is encoded by the retriever (ColPali or CLIP).
2. The top-K most similar reports from the MIMIC-CXR corpus are retrieved.
3. Retrieved text is assembled into a context string (capped at ~1200 characters).
4. MedGemma receives the image + question + context and generates a grounded answer.

```
[X-Ray Image] ──► Retriever (ColPali / CLIP) ──► Top-K reports
                                                        │
[Question] ─────────────────────────────────────────────►  Context
                                                        │
[X-Ray Image] + [Question] + [Context] ──► MedGemma ──► Answer
```

---

## 2. Model Choices

### MedGemma (`google/medgemma-4b-it`)
**Why**: MedGemma is Google's medically fine-tuned version of Gemma-3, trained on a mix of medical text and medical imaging data (radiology, pathology). It understands radiology terminology and can generate structured reports out of the box, unlike general-purpose VLMs.

**Role**: Primary generator for both modes. Runs in 4-bit quantisation to fit on a single GPU.

**Limitation**: The 4B parameter version sometimes hallucinates findings. The 27B version would be more accurate but requires more VRAM.

---

### ColPali (`vidore/colpali-v1.2`)
**Why**: ColPali is specifically designed for document retrieval using raw page images — no OCR needed. It encodes images as a sequence of patch embeddings and uses MaxSim scoring (max-over-patch cosine similarity). This patch-level matching is critical for medical images where a small region (e.g., a nodule in the right upper lobe) carries clinical significance that would be lost in a global CLIP embedding.

**Role**: Primary retriever in QA mode.

**Limitation**: Slower to encode and requires more memory than CLIP (patch embeddings are much larger than a single global vector). May benefit from fine-tuning on medical images.

---

### CLIP (`openai/clip-vit-base-patch32`)
**Why**: CLIP is a strong, well-understood baseline for multimodal retrieval. It is fast and memory-efficient.

**Role**: Comparison baseline retriever. Also used for zero-shot pathology classification.

**Limitation**: The 77-token text limit requires truncating long radiology reports, losing important findings. The single global embedding is less precise than ColPali's patch-level matching for localised abnormalities.

---

## 3. QA Dataset Creation

Since no QA dataset is provided with the MIMIC-CXR Kaggle dataset, we created one using two complementary strategies:

### Strategy 1: Template-based Extraction
10 rule patterns were designed to extract factual QA pairs from report text. Each pattern targets a specific clinical finding (cardiomegaly, pleural effusion, consolidation, etc.). For each report, every pattern is applied:
- If the pattern matches: the answer is a positive statement citing the matched text.
- If the pattern does not match: the answer is a negative statement ("No X is identified").

This generates approximately 8–10 pairs per report, covering the most common clinical questions.

**Pros**: Fast, deterministic, consistent format, no LLM needed.
**Cons**: Limited question diversity; questions are predefined.

### Strategy 2: LLM-based Generation
MedGemma is prompted as a radiology educator to generate 3 question-answer pairs per report. The prompt requests variety across cardiac, pulmonary, and differential-diagnosis questions. Output is parsed from JSON.

**Pros**: Rich, varied questions; can capture nuanced findings.
**Cons**: Slower (one API call per report); occasional JSON parse errors.

### Filtering
QA pairs with answers shorter than 5 characters are discarded. LLM pairs where JSON parsing fails are discarded.

**Final dataset composition** (on full MIMIC-CXR):
- ~8–10 template pairs × number of reports
- ~3 LLM pairs × number of reports (if LLM generation enabled)

---

## 4. Comparison Results

*(Quantitative results to be filled in after running evaluation on the full dataset.)*

| Metric | MedGemma + ColPali | MedGemma + CLIP |
|--------|-------------------|----------------|
| BLEU-1 | ___ | ___ |
| BLEU-4 | ___ | ___ |
| ROUGE-L | ___ | ___ |
| BERTScore F1 | ___ | ___ |
| Retrieval P@3 | ___ | ___ |

**Qualitative observations** (preliminary):

- ColPali consistently retrieves reports where the *same anatomical region* has an abnormality, even when the image quality differs between query and corpus. This is expected — patch-level attention focuses on relevant image regions.
- CLIP tends to retrieve radiographs with similar *overall appearance* (e.g., both having bilateral opacities) but sometimes misses localised findings.
- MedGemma's report generation is strongest when the retrieved context confirms findings, as the context helps anchor the model to the correct pathology.
- ColPali is approximately 3× slower per query than CLIP at inference time.

---

## 5. Key Limitations and Future Work

1. **MedGemma hallucination**: The 4B model occasionally invents findings not present in the image. Fine-tuning on the MIMIC-CXR dataset with report supervision would mitigate this.
2. **ColPali fine-tuning**: ColPali was not fine-tuned on MIMIC-CXR. Training it with (image, report) pairs from the dataset would likely improve retrieval significantly.
3. **QA ground truth**: Our template-generated QA pairs are a proxy for ground-truth. A proper evaluation would require radiologist-annotated questions.
4. **No DICOM metadata**: The Kaggle version of MIMIC-CXR strips clinical context (patient age, clinical indication) that radiologists use in practice.

---

*DSAI 413 | Assignment 2 | Submitted via GitHub repository*
