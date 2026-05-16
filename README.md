# DSAI 413 – Assignment 2: Multi-Modal Chest X-Ray Intelligence System

A dual-mode AI system for chest X-ray analysis:

1. **Report Generation Mode** — takes a chest X-ray image and generates a structured radiology report
2. **QA Mode** — answers clinical questions about X-rays using RAG (Retrieval-Augmented Generation)

---

## Architecture Overview

```
dsai413_assignment2/
├── app/
│   └── gradio_app.py           # Main Gradio demo (both modes)
├── src/
│   ├── models/
│   │   ├── medgemma_model.py   # MedGemma report generation + QA
│   │   ├── colpali_model.py    # ColPali multimodal retrieval
│   │   └── clip_model.py       # CLIP image encoder (optional comparison)
│   ├── retrieval/
│   │   ├── rag_pipeline.py     # Full RAG pipeline for QA mode
│   │   ├── vector_store.py     # FAISS / ChromaDB vector index
│   │   └── qa_dataset.py       # QA dataset generation from MIMIC-CXR
│   └── utils/
│       ├── preprocessing.py    # Image loading & preprocessing
│       ├── report_parser.py    # Parse / structure generated reports
│       └── evaluation.py       # BLEU, ROUGE, BERTScore metrics
├── data/
│   └── sample_qa/              # Auto-generated QA pairs (examples)
├── notebooks/
│   └── exploration.ipynb       # EDA & model comparison notebook
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd dsai413_assignment2
pip install -r requirements.txt
```

### 2. Dataset

Download the MIMIC-CXR dataset from Kaggle:
```
https://www.kaggle.com/datasets/simhadrisadaram/mimic-cxr-dataset
```
Place the CSV file at `data/mimic_cxr.csv`.

### 3. Generate QA Dataset

```bash
python src/retrieval/qa_dataset.py --input data/mimic_cxr.csv --output data/qa_pairs.json
```

### 4. Build the Vector Index

```bash
python src/retrieval/vector_store.py --reports data/mimic_cxr.csv --index data/faiss_index
```

### 5. Run the Demo App

```bash
python app/gradio_app.py
```

Open `http://localhost:7860` in your browser.

---

## Models Used

| Model | Role | Notes |
|-------|------|-------|
| **MedGemma** (`google/medgemma-4b-it`) | Report generation + QA generation | Primary model; medically fine-tuned Gemma |
| **ColPali** (`vidore/colpali-v1.2`) | Multimodal retrieval (image→text) | Retrieves relevant reports for RAG |
| **CLIP** (`openai/clip-vit-base-patch32`) | Image embedding baseline | Used for comparison in retrieval |

---

## QA Dataset Creation

Since no QA dataset is provided, we generate one from the MIMIC-CXR reports:

1. **Template-based generation** — rule patterns extract factual QA pairs (e.g., *"What is the cardiac silhouette size?"* from a report mentioning cardiomegaly)
2. **LLM-based generation** — MedGemma is prompted to generate question/answer pairs from each report
3. **Quality filtering** — pairs with low-confidence answers are removed

See `src/retrieval/qa_dataset.py` and the report section for full details.

---

## Evaluation

```bash
python src/utils/evaluation.py --predictions outputs/predictions.json --references data/mimic_cxr.csv
```

Metrics:
- BLEU-1/2/4
- ROUGE-L
- BERTScore (medical domain)
- Retrieval Precision@K (QA mode)

---

## Demo Modes

### Report Generation
Upload a chest X-ray image → receive a structured report with:
- Findings section
- Impression section
- Pathology flags

### QA Mode
Upload an X-ray + type a clinical question → receive a grounded answer citing retrieved evidence.

---

## References

- MedGemma: [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it)
- ColPali: [vidore/colpali-v1.2](https://huggingface.co/vidore/colpali-v1.2)
- MIMIC-CXR Dataset: [Kaggle](https://www.kaggle.com/datasets/simhadrisadaram/mimic-cxr-dataset)
- ColPali Paper: [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449)
