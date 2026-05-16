"""
CLIP model wrapper — used as a retrieval baseline to compare against ColPali.

Unlike ColPali (which retains patch-level embeddings), CLIP produces a single
global embedding per image/text. This makes it simpler and faster but loses
local spatial information — important for medical images where specific
anatomical regions carry clinical meaning.

Model: openai/clip-vit-base-patch32
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class CLIPRetriever:
    """
    Wraps CLIP for image→text retrieval as a baseline comparison.

    Unlike ColPali, CLIP:
    - Produces a single fixed-size embedding per image (no patch tokens)
    - Uses cosine similarity instead of MaxSim
    - Is faster but less precise for document/medical retrieval

    Usage
    -----
    >>> retriever = CLIPRetriever()
    >>> retriever.index_corpus(images, texts)
    >>> results = retriever.retrieve(query_image, top_k=3)
    """

    MODEL_ID = "openai/clip-vit-base-patch32"

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[CLIP] Loading on {self.device} …")

        self.model = CLIPModel.from_pretrained(self.MODEL_ID).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(self.MODEL_ID)

        self._corpus_image_embeddings: Optional[np.ndarray] = None
        self._corpus_text_embeddings: Optional[np.ndarray] = None
        self._corpus_texts: list[str] = []

        print("[CLIP] Model loaded ✓")

    # ── Encoding ──────────────────────────────────────────────────────────────

    def encode_images(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        """Encode images to unit-norm embeddings. Returns (N, 512)."""
        embeddings = []
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt", padding=True).to(self.device)
            with torch.inference_mode():
                emb = self.model.get_image_features(**inputs)
            emb = torch.nn.functional.normalize(emb, dim=-1)
            embeddings.append(emb.cpu().numpy())
        return np.vstack(embeddings)

    def encode_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Encode texts to unit-norm embeddings. Returns (N, 512)."""
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            # CLIP has a 77-token limit — truncate long reports
            batch_truncated = [t[:300] for t in batch]
            inputs = self.processor(text=batch_truncated, return_tensors="pt", padding=True, truncation=True).to(self.device)
            with torch.inference_mode():
                emb = self.model.get_text_features(**inputs)
            emb = torch.nn.functional.normalize(emb, dim=-1)
            embeddings.append(emb.cpu().numpy())
        return np.vstack(embeddings)

    # ── Index & Retrieve ──────────────────────────────────────────────────────

    def index_corpus(
        self,
        images: list[Image.Image],
        texts: list[str],
        batch_size: int = 16,
    ) -> None:
        """Index a corpus of (image, text) pairs."""
        assert len(images) == len(texts)
        print(f"[CLIP] Indexing {len(images)} documents …")
        self._corpus_image_embeddings = self.encode_images(images, batch_size)
        self._corpus_text_embeddings = self.encode_texts(texts, batch_size)
        self._corpus_texts = texts
        print("[CLIP] Indexing complete ✓")

    def retrieve(
        self,
        query_image: Image.Image,
        top_k: int = 3,
        query_text: Optional[str] = None,
        text_weight: float = 0.5,
    ) -> list[dict]:
        """
        Retrieve top-k reports for a query.

        If query_text is provided, scores are a weighted combination of
        image-similarity and text-similarity (useful for QA mode).

        Parameters
        ----------
        query_image   : PIL.Image
        top_k         : int
        query_text    : optional text query for fusion
        text_weight   : weight for text similarity (0 = image-only, 1 = text-only)

        Returns
        -------
        list of dicts: rank, score, text
        """
        assert self._corpus_image_embeddings is not None, "Call index_corpus first."

        query_img_emb = self.encode_images([query_image])  # (1, 512)
        img_scores = (query_img_emb @ self._corpus_image_embeddings.T).squeeze()  # (N,)

        if query_text and self._corpus_text_embeddings is not None:
            query_txt_emb = self.encode_texts([query_text])
            txt_scores = (query_txt_emb @ self._corpus_text_embeddings.T).squeeze()
            scores = (1 - text_weight) * img_scores + text_weight * txt_scores
        else:
            scores = img_scores

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {"rank": r + 1, "score": float(scores[i]), "text": self._corpus_texts[i]}
            for r, i in enumerate(top_indices)
        ]

    def zero_shot_classify(
        self,
        image: Image.Image,
        candidate_labels: list[str],
    ) -> dict[str, float]:
        """
        Zero-shot image classification using text labels.

        Useful for quickly checking if an X-ray shows specific pathologies.

        Example
        -------
        >>> scores = model.zero_shot_classify(xray, [
        ...     "normal chest X-ray",
        ...     "pneumonia",
        ...     "pleural effusion",
        ...     "cardiomegaly",
        ... ])
        """
        img_emb = self.encode_images([image])  # (1, 512)
        txt_emb = self.encode_texts(candidate_labels)  # (K, 512)

        logit_scale = self.model.logit_scale.exp().item()
        logits = logit_scale * (img_emb @ txt_emb.T).squeeze()
        probs = torch.softmax(torch.tensor(logits), dim=0).numpy()

        return dict(zip(candidate_labels, probs.tolist()))
