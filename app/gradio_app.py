"""
Gradio Demo — Multi-Modal Chest X-Ray Intelligence System
=========================================================

Two modes available via tabs:
  Tab 1: Report Generation  — upload X-ray → structured report
  Tab 2: QA Mode            — upload X-ray + question → grounded answer

Supports model comparison: ColPali vs CLIP retrieval side-by-side.

Run
---
    python app/gradio_app.py

Then open http://localhost:7860
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import gradio as gr
from PIL import Image

# ── Lazy model loading ────────────────────────────────────────────────────────
# Models are loaded on first use to keep startup fast.

_medgemma = None
_colpali_pipeline = None
_clip_pipeline = None


def _get_medgemma():
    global _medgemma
    if _medgemma is None:
        from src.models.medgemma_model import MedGemmaModel
        hf_token = os.getenv("HF_TOKEN")
        _medgemma = MedGemmaModel(hf_token=hf_token, load_in_4bit=True)
    return _medgemma


def _get_colpali_pipeline():
    global _colpali_pipeline
    if _colpali_pipeline is None:
        from src.models.colpali_model import ColPaliRetriever
        from src.retrieval.rag_pipeline import RAGPipeline

        retriever = ColPaliRetriever()

        index_path = Path("data/colpali_index")
        if index_path.exists():
            retriever.load_index(index_path)
        else:
            gr.Warning("ColPali index not found. Run vector_store.py to build it. "
                       "QA will fall back to report-only generation.")

        _colpali_pipeline = RAGPipeline(
            generator=_get_medgemma(),
            retriever=retriever,
            retriever_name="colpali",
            top_k=3,
        )
    return _colpali_pipeline


def _get_clip_pipeline():
    global _clip_pipeline
    if _clip_pipeline is None:
        from src.models.clip_model import CLIPRetriever
        from src.retrieval.rag_pipeline import RAGPipeline

        retriever = CLIPRetriever()

        index_path = Path("data/clip_index")
        if index_path.exists():
            import numpy as np, json
            retriever._corpus_image_embeddings = np.load(index_path / "image_emb.npy")
            retriever._corpus_text_embeddings = np.load(index_path / "text_emb.npy")
            retriever._corpus_texts = json.loads((index_path / "texts.json").read_text())

        _clip_pipeline = RAGPipeline(
            generator=_get_medgemma(),
            retriever=retriever,
            retriever_name="clip",
            top_k=3,
        )
    return _clip_pipeline


# ── Report Generation handler ─────────────────────────────────────────────────

def generate_report(image: Image.Image | None) -> tuple[str, str, str, str]:
    """
    Handler for Report Generation tab.

    Returns
    -------
    (findings, impression, recommendations, raw_report)
    """
    if image is None:
        return "Please upload a chest X-ray image.", "", "", ""

    try:
        pipeline = _get_colpali_pipeline()
        result = pipeline.generate_report(image)
        return (
            result.get("findings", "—"),
            result.get("impression", "—"),
            result.get("recommendations", "—"),
            result.get("raw_text", ""),
        )
    except Exception as e:
        error_msg = f"Error: {e}"
        return error_msg, "", "", ""


# ── QA Mode handler ───────────────────────────────────────────────────────────

def qa_mode(
    image: Image.Image | None,
    question: str,
    retriever_choice: str,
) -> tuple[str, str, str]:
    """
    Handler for QA Mode tab.

    Returns
    -------
    (answer, retrieved_context, comparison_text)
    """
    if image is None:
        return "Please upload a chest X-ray image.", "", ""
    if not question.strip():
        return "Please enter a question.", "", ""

    try:
        pipeline = _get_colpali_pipeline() if retriever_choice == "ColPali" else _get_clip_pipeline()
        result = pipeline.answer(image, question)

        retrieved_display = "\n\n---\n\n".join(
            f"**Document {d['rank']}** (score: {d['score']:.3f})\n{d['text'][:400]}…"
            for d in result.retrieved_docs
        )

        comparison = (
            f"**Retriever used:** {result.retriever_used.upper()}\n\n"
            f"**Documents retrieved:** {len(result.retrieved_docs)}\n\n"
            f"**Context length:** {len(result.context_used)} chars"
        )

        return result.answer, retrieved_display, comparison

    except Exception as e:
        return f"Error: {e}", "", ""


# ── Compare both retrievers ───────────────────────────────────────────────────

def compare_retrievers(
    image: Image.Image | None,
    question: str,
) -> tuple[str, str]:
    """Run the same QA through both ColPali and CLIP, return both answers."""
    if image is None or not question.strip():
        return "Please upload an image and enter a question.", ""

    try:
        colpali_result = _get_colpali_pipeline().answer(image, question)
        clip_result = _get_clip_pipeline().answer(image, question)

        colpali_text = (
            f"### ColPali Answer\n\n{colpali_result.answer}\n\n"
            f"*Top retrieved doc (score {colpali_result.retrieved_docs[0]['score']:.3f}):*\n"
            f"> {colpali_result.retrieved_docs[0]['text'][:200]}…"
            if colpali_result.retrieved_docs else f"### ColPali Answer\n\n{colpali_result.answer}"
        )

        clip_text = (
            f"### CLIP Answer\n\n{clip_result.answer}\n\n"
            f"*Top retrieved doc (score {clip_result.retrieved_docs[0]['score']:.3f}):*\n"
            f"> {clip_result.retrieved_docs[0]['text'][:200]}…"
            if clip_result.retrieved_docs else f"### CLIP Answer\n\n{clip_result.answer}"
        )

        return colpali_text, clip_text

    except Exception as e:
        return f"Error: {e}", ""


# ── UI ────────────────────────────────────────────────────────────────────────

EXAMPLE_QUESTIONS = [
    "Is there evidence of cardiomegaly?",
    "Are the lungs clear?",
    "Is there a pleural effusion?",
    "What is the main finding on this X-ray?",
    "Is there evidence of pneumonia?",
    "Is this chest X-ray normal?",
]

CSS = """
#title { text-align: center; }
.section-header { font-size: 1.1em; font-weight: 600; color: #374151; margin-bottom: 4px; }
.retrieved-docs { font-size: 0.85em; background: #f9fafb; border-radius: 8px; padding: 12px; }
"""

with gr.Blocks(title="Chest X-Ray AI System", css=CSS) as demo:
    gr.Markdown(
        "# 🫁 Multi-Modal Chest X-Ray Intelligence System\n"
        "**DSAI 413 — Assignment 2** | Report Generation & QA with RAG",
        elem_id="title",
    )

    with gr.Tabs():
        # ── Tab 1: Report Generation ──────────────────────────────────────────
        with gr.Tab("📄 Report Generation"):
            gr.Markdown(
                "Upload a chest X-ray image and the system will generate a structured "
                "radiology report using **MedGemma**."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    report_image = gr.Image(type="pil", label="Chest X-Ray", height=350)
                    report_btn = gr.Button("Generate Report", variant="primary", size="lg")

                with gr.Column(scale=2):
                    with gr.Group():
                        findings_out = gr.Textbox(label="FINDINGS", lines=4, interactive=False)
                        impression_out = gr.Textbox(label="IMPRESSION", lines=3, interactive=False)
                        recommendations_out = gr.Textbox(label="RECOMMENDATIONS", lines=2, interactive=False)

            with gr.Accordion("Full raw report", open=False):
                raw_report_out = gr.Textbox(label="Raw output", lines=8, interactive=False)

            report_btn.click(
                fn=generate_report,
                inputs=[report_image],
                outputs=[findings_out, impression_out, recommendations_out, raw_report_out],
            )

        # ── Tab 2: QA Mode ────────────────────────────────────────────────────
        with gr.Tab("❓ QA Mode (RAG)"):
            gr.Markdown(
                "Ask a clinical question about a chest X-ray. The system retrieves "
                "relevant reports from the corpus and uses them to ground its answer."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    qa_image = gr.Image(type="pil", label="Chest X-Ray", height=300)
                    qa_question = gr.Textbox(
                        label="Clinical Question",
                        placeholder="e.g. Is there evidence of cardiomegaly?",
                        lines=2,
                    )
                    gr.Examples(examples=EXAMPLE_QUESTIONS, inputs=qa_question)
                    retriever_choice = gr.Radio(
                        choices=["ColPali", "CLIP"],
                        value="ColPali",
                        label="Retriever",
                    )
                    qa_btn = gr.Button("Answer Question", variant="primary", size="lg")

                with gr.Column(scale=2):
                    qa_answer = gr.Textbox(label="Answer", lines=5, interactive=False)
                    with gr.Accordion("Retrieved context", open=False):
                        qa_retrieved = gr.Markdown(elem_classes=["retrieved-docs"])
                    qa_comparison = gr.Markdown()

            qa_btn.click(
                fn=qa_mode,
                inputs=[qa_image, qa_question, retriever_choice],
                outputs=[qa_answer, qa_retrieved, qa_comparison],
            )

        # ── Tab 3: Model Comparison ───────────────────────────────────────────
        with gr.Tab("⚖️ ColPali vs CLIP Comparison"):
            gr.Markdown(
                "Run the same query through both retrievers and compare their answers. "
                "This demonstrates the difference between **patch-level** (ColPali) "
                "and **global embedding** (CLIP) retrieval."
            )
            with gr.Row():
                with gr.Column():
                    cmp_image = gr.Image(type="pil", label="Chest X-Ray", height=300)
                    cmp_question = gr.Textbox(
                        label="Question",
                        value="What are the main findings on this chest X-ray?",
                        lines=2,
                    )
                    cmp_btn = gr.Button("Compare Models", variant="primary", size="lg")

            with gr.Row():
                colpali_out = gr.Markdown(label="ColPali")
                clip_out = gr.Markdown(label="CLIP")

            cmp_btn.click(
                fn=compare_retrievers,
                inputs=[cmp_image, cmp_question],
                outputs=[colpali_out, clip_out],
            )

    gr.Markdown(
        "---\n*Model: MedGemma (google/medgemma-4b-it) | "
        "Retriever: ColPali (vidore/colpali-v1.2) / CLIP (openai/clip-vit-base-patch32) | "
        "Dataset: MIMIC-CXR*"
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
