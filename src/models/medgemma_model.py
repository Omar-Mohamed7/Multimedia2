"""
MedGemma model wrapper for:
  - Report generation  (image → structured report)
  - QA generation      (image + question → grounded answer)

Model: google/medgemma-4b-it
Requires: transformers >= 4.40, a HuggingFace token with medgemma access
"""

from __future__ import annotations

import os
import re
from typing import Optional

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText


# ── Prompt templates ──────────────────────────────────────────────────────────

REPORT_PROMPT = """You are an experienced radiologist. Analyze the provided chest X-ray and generate a structured radiology report.

Your report MUST follow this exact format:

FINDINGS:
[Describe what is visible: lung fields, cardiac silhouette, mediastinum, bones, soft tissues, any abnormalities]

IMPRESSION:
[Concise clinical interpretation — list key diagnoses or normal finding]

RECOMMENDATIONS:
[Follow-up or clinical action if warranted, or "No further imaging recommended."]

Be precise, use standard radiological terminology, and do not speculate beyond what is visible.
"""

QA_PROMPT_TEMPLATE = """You are an expert radiologist assistant. You are given a chest X-ray image and a retrieved clinical context.

Retrieved context:
{context}

Question: {question}

Answer the question based on the image and context above. Be concise, clinically accurate, and cite relevant findings.

Answer:"""


# ── Model class ───────────────────────────────────────────────────────────────

class MedGemmaModel:
    """
    Wraps google/medgemma-4b-it for report generation and QA.

    Usage
    -----
    >>> model = MedGemmaModel()
    >>> report = model.generate_report(image)
    >>> answer = model.answer_question(image, "Is there cardiomegaly?", context)
    """

    MODEL_ID = "google/medgemma-4b-it"

    def __init__(
        self,
        device: Optional[str] = None,
        load_in_8bit: bool = False,
        load_in_4bit: bool = True,
        hf_token: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hf_token = hf_token or os.getenv("HF_TOKEN")

        if self.hf_token is None:
            raise ValueError(
                "A HuggingFace token is required for MedGemma. "
                "Set HF_TOKEN env var or pass hf_token=..."
            )

        print(f"[MedGemma] Loading on {self.device} "
              f"(4-bit={load_in_4bit}, 8-bit={load_in_8bit}) …")

        quant_kwargs: dict = {}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            quant_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        elif load_in_8bit:
            from transformers import BitsAndBytesConfig
            quant_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

        self.processor = AutoProcessor.from_pretrained(
            self.MODEL_ID, token=self.hf_token
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="auto" if self.device != "cpu" else None,
            token=self.hf_token,
            **quant_kwargs,
        )
        self.model.eval()
        print("[MedGemma] Model loaded ✓")

    # ── Report generation ─────────────────────────────────────────────────────

    def generate_report(
        self,
        image: Image.Image,
        max_new_tokens: int = 512,
        temperature: float = 0.3,
    ) -> str:
        """
        Generate a structured radiology report from a chest X-ray.

        Parameters
        ----------
        image : PIL.Image.Image
            The chest X-ray image.
        max_new_tokens : int
            Maximum tokens to generate.
        temperature : float
            Sampling temperature (lower = more deterministic).

        Returns
        -------
        str
            Structured report text.
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": REPORT_PROMPT},
                ],
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
            )

        # Decode only new tokens
        generated = output_ids[0][inputs["input_ids"].shape[-1]:]
        return self.processor.decode(generated, skip_special_tokens=True).strip()

    # ── QA mode ───────────────────────────────────────────────────────────────

    def answer_question(
        self,
        image: Image.Image,
        question: str,
        context: str = "",
        max_new_tokens: int = 256,
        temperature: float = 0.2,
    ) -> str:
        """
        Answer a clinical question about a chest X-ray (RAG-augmented).

        Parameters
        ----------
        image : PIL.Image.Image
            The chest X-ray image.
        question : str
            The clinical question.
        context : str
            Retrieved report text to ground the answer.
        max_new_tokens : int
        temperature : float

        Returns
        -------
        str
            The model's answer.
        """
        prompt = QA_PROMPT_TEMPLATE.format(
            context=context if context else "No additional context retrieved.",
            question=question,
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
            )

        generated = output_ids[0][inputs["input_ids"].shape[-1]:]
        return self.processor.decode(generated, skip_special_tokens=True).strip()

    # ── Utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def parse_report_sections(report_text: str) -> dict[str, str]:
        """
        Parse structured sections from a generated report.

        Returns
        -------
        dict with keys: findings, impression, recommendations
        """
        sections = {"findings": "", "impression": "", "recommendations": ""}
        patterns = {
            "findings": r"FINDINGS:\s*(.*?)(?=IMPRESSION:|RECOMMENDATIONS:|$)",
            "impression": r"IMPRESSION:\s*(.*?)(?=RECOMMENDATIONS:|$)",
            "recommendations": r"RECOMMENDATIONS:\s*(.*?)$",
        }
        for key, pattern in patterns.items():
            match = re.search(pattern, report_text, re.DOTALL | re.IGNORECASE)
            if match:
                sections[key] = match.group(1).strip()
        return sections
