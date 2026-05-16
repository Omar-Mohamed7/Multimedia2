"""
RAG Pipeline for Chest X-Ray QA
================================

Retrieval-Augmented Generation (RAG) flow for QA mode:

  Query (image + question)
       │
       ▼
  Retriever (ColPali or CLIP)
       │
       ▼
  Top-K relevant reports  ──► Context string
       │
       ▼
  MedGemma (conditioned on image + context)
       │
       ▼
  Grounded answer

Design notes
------------
- ColPali is used as the primary retriever (image-native, patch-level matching)
- CLIP is used as a fallback / comparison baseline
- The RAG context window is capped to avoid exceeding MedGemma's token limit
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from PIL import Image


@dataclass
class RAGResult:
    """Container for a RAG QA result."""
    question: str
    answer: str
    retrieved_docs: list[dict]     # [{rank, score, text, image?}]
    retriever_used: str            # "colpali" | "clip"
    context_used: str              # The actual context fed to the LLM


class RAGPipeline:
    """
    Full RAG pipeline: retrieval → context building → answer generation.

    Parameters
    ----------
    generator    : MedGemmaModel instance
    retriever    : ColPaliRetriever or CLIPRetriever instance
    retriever_name : "colpali" or "clip" (for logging/comparison)
    top_k        : number of documents to retrieve
    max_context_chars : cap on context length passed to MedGemma

    Usage
    -----
    >>> pipeline = RAGPipeline(generator=medgemma, retriever=colpali)
    >>> result = pipeline.answer(xray_image, "Is there cardiomegaly?")
    >>> print(result.answer)
    """

    def __init__(
        self,
        generator,
        retriever,
        retriever_name: Literal["colpali", "clip"] = "colpali",
        top_k: int = 3,
        max_context_chars: int = 1200,
    ):
        self.generator = generator
        self.retriever = retriever
        self.retriever_name = retriever_name
        self.top_k = top_k
        self.max_context_chars = max_context_chars

    # ── Core methods ──────────────────────────────────────────────────────────

    def retrieve(self, query_image: Image.Image, query_text: Optional[str] = None) -> list[dict]:
        """Retrieve relevant documents for the query."""
        if self.retriever_name == "colpali":
            if query_text:
                # Optionally fuse image + text retrieval
                img_results = self.retriever.retrieve(query_image, top_k=self.top_k)
                txt_results = self.retriever.retrieve_by_text(query_text, top_k=self.top_k)
                # Interleave unique results
                seen = set()
                combined = []
                for r in img_results + txt_results:
                    key = r["text"][:50]
                    if key not in seen:
                        seen.add(key)
                        combined.append(r)
                return combined[: self.top_k]
            else:
                return self.retriever.retrieve(query_image, top_k=self.top_k)

        elif self.retriever_name == "clip":
            return self.retriever.retrieve(
                query_image,
                top_k=self.top_k,
                query_text=query_text,
                text_weight=0.4 if query_text else 0.0,
            )

        else:
            raise ValueError(f"Unknown retriever: {self.retriever_name}")

    def build_context(self, retrieved_docs: list[dict]) -> str:
        """
        Build a context string from retrieved documents.

        Truncates to max_context_chars and labels each document with its rank
        so the LLM can reference it.
        """
        parts = []
        total_chars = 0

        for doc in retrieved_docs:
            header = f"[Document {doc['rank']} — Retrieval score: {doc['score']:.3f}]\n"
            text = doc["text"].strip()

            remaining = self.max_context_chars - total_chars - len(header)
            if remaining <= 50:
                break

            truncated = text[:remaining]
            if len(truncated) < len(text):
                truncated += " …"

            part = header + truncated
            parts.append(part)
            total_chars += len(part) + 2  # +2 for \n\n

        return "\n\n".join(parts)

    def answer(
        self,
        image: Image.Image,
        question: str,
        max_new_tokens: int = 256,
    ) -> RAGResult:
        """
        Full RAG pipeline: retrieve → build context → generate answer.

        Parameters
        ----------
        image    : the chest X-ray image
        question : the clinical question
        max_new_tokens : generation length

        Returns
        -------
        RAGResult
        """
        # 1. Retrieve
        retrieved_docs = self.retrieve(image, query_text=question)

        # 2. Build context
        context = self.build_context(retrieved_docs)

        # 3. Generate
        answer = self.generator.answer_question(
            image=image,
            question=question,
            context=context,
            max_new_tokens=max_new_tokens,
        )

        return RAGResult(
            question=question,
            answer=answer,
            retrieved_docs=retrieved_docs,
            retriever_used=self.retriever_name,
            context_used=context,
        )

    def generate_report(
        self,
        image: Image.Image,
        max_new_tokens: int = 512,
    ) -> dict:
        """
        Report generation mode (no retrieval needed).
        Wraps generator.generate_report and parses sections.

        Returns
        -------
        dict with keys: raw_text, findings, impression, recommendations
        """
        raw = self.generator.generate_report(image, max_new_tokens=max_new_tokens)
        sections = self.generator.parse_report_sections(raw)
        return {"raw_text": raw, **sections}


# ── Comparison runner ─────────────────────────────────────────────────────────

class PipelineComparison:
    """
    Runs the same queries through multiple pipelines and collects results
    for side-by-side comparison (ColPali vs CLIP).

    Usage
    -----
    >>> comp = PipelineComparison(colpali_pipeline, clip_pipeline)
    >>> results = comp.compare(image, "Is there cardiomegaly?")
    """

    def __init__(self, *pipelines: RAGPipeline):
        self.pipelines = pipelines

    def compare(
        self,
        image: Image.Image,
        question: str,
    ) -> list[RAGResult]:
        """Run all pipelines on the same query and return their results."""
        return [p.answer(image, question) for p in self.pipelines]

    def compare_report(self, image: Image.Image) -> list[dict]:
        """Run report generation across all pipelines."""
        return [p.generate_report(image) for p in self.pipelines]
