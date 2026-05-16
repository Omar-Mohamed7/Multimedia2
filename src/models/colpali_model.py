"""
ColPali wrapper for multimodal document retrieval.

ColPali encodes document pages (or X-ray images) directly as patch embeddings
using a vision-language model, enabling image-to-text retrieval without OCR.

Model: vidore/colpali-v1.2
Paper: https://arxiv.org/abs/2407.01449

Key idea
--------
Instead of extracting text from images first, ColPali:
1. Encodes the query as text patch tokens
2. Encodes each document page as image patch tokens
3. Computes a MaxSim score (max over patch similarities) for ranking

This is especially powerful for chest X-rays where the "text" (report) is
retrieved using the image itself as the query.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import numpy as np
from PIL import Image

try:
    from colpali_engine.models import ColPali, ColPaliProcessor
    COLPALI_AVAILABLE = True
except ImportError:
    COLPALI_AVAILABLE = False
    print("[ColPali] colpali-engine not installed. Run: pip install colpali-engine")


class ColPaliRetriever:
    """
    Wraps vidore/colpali-v1.2 for image→text retrieval.

    Typical workflow
    ----------------
    1. ``index_corpus(images, texts)``  — encode a corpus of (image, report) pairs
    2. ``retrieve(query_image, top_k)`` — retrieve top-k reports for a new X-ray

    Usage
    -----
    >>> retriever = ColPaliRetriever()
    >>> retriever.index_corpus(corpus_images, corpus_reports)
    >>> results = retriever.retrieve(new_xray_image, top_k=3)
    """

    MODEL_ID = "vidore/colpali-v1.2"

    def __init__(
        self,
        device: Optional[str] = None,
        hf_token: Optional[str] = None,
    ):
        if not COLPALI_AVAILABLE:
            raise ImportError("Install colpali-engine: pip install colpali-engine")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[ColPali] Loading on {self.device} …")

        self.model = ColPali.from_pretrained(
            self.MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
            token=hf_token,
        ).eval()

        self.processor = ColPaliProcessor.from_pretrained(
            self.MODEL_ID,
            token=hf_token,
        )

        # Corpus storage
        self._corpus_embeddings: Optional[torch.Tensor] = None  # (N, seq, dim)
        self._corpus_texts: list[str] = []
        self._corpus_images: list[Image.Image] = []

        print("[ColPali] Model loaded ✓")

    # ── Encoding ──────────────────────────────────────────────────────────────

    def encode_images(self, images: list[Image.Image], batch_size: int = 4) -> torch.Tensor:
        """
        Encode a list of images into ColPali patch embeddings.

        Returns
        -------
        torch.Tensor of shape (N, num_patches, embedding_dim)
        """
        all_embeddings = []

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            with torch.inference_mode():
                inputs = self.processor.process_images(batch).to(self.device)
                embeddings = self.model(**inputs)  # (B, patches, dim)
            all_embeddings.append(embeddings.cpu())

        return torch.cat(all_embeddings, dim=0)

    def encode_queries(self, queries: list[str], batch_size: int = 8) -> torch.Tensor:
        """
        Encode text queries into ColPali patch embeddings.

        Returns
        -------
        torch.Tensor of shape (N, num_patches, embedding_dim)
        """
        all_embeddings = []

        for i in range(0, len(queries), batch_size):
            batch = queries[i : i + batch_size]
            with torch.inference_mode():
                inputs = self.processor.process_queries(batch).to(self.device)
                embeddings = self.model(**inputs)
            all_embeddings.append(embeddings.cpu())

        return torch.cat(all_embeddings, dim=0)

    # ── MaxSim scoring ────────────────────────────────────────────────────────

    @staticmethod
    def max_sim_score(
        query_emb: torch.Tensor,   # (q_patches, dim)
        doc_emb: torch.Tensor,     # (d_patches, dim)
    ) -> float:
        """
        Compute MaxSim score between a query and document embedding.

        For each query patch, find its maximum cosine similarity across all
        document patches, then sum these max values.

        This is the core ColPali scoring function.
        """
        # Normalize
        q = torch.nn.functional.normalize(query_emb.float(), dim=-1)
        d = torch.nn.functional.normalize(doc_emb.float(), dim=-1)

        # Similarity matrix: (q_patches, d_patches)
        sim = torch.matmul(q, d.T)

        # For each query patch: max similarity over document patches
        return sim.max(dim=1).values.sum().item()

    def score_corpus(
        self, query_emb: torch.Tensor  # (1, q_patches, dim)
    ) -> np.ndarray:
        """
        Score all corpus documents against a single query.

        Returns
        -------
        np.ndarray of shape (N,) with MaxSim scores
        """
        assert self._corpus_embeddings is not None, "Call index_corpus first."
        q = query_emb.squeeze(0)
        scores = []
        for doc_emb in self._corpus_embeddings:
            scores.append(self.max_sim_score(q, doc_emb))
        return np.array(scores)

    # ── Index & Retrieve ──────────────────────────────────────────────────────

    def index_corpus(
        self,
        images: list[Image.Image],
        texts: list[str],
        batch_size: int = 4,
    ) -> None:
        """
        Encode and store a corpus of (image, report) pairs.

        Parameters
        ----------
        images : list of PIL Images — the X-ray images
        texts  : list of str       — corresponding radiology reports
        """
        assert len(images) == len(texts)
        print(f"[ColPali] Indexing {len(images)} documents …")
        self._corpus_embeddings = self.encode_images(images, batch_size=batch_size)
        self._corpus_texts = texts
        self._corpus_images = images
        print("[ColPali] Indexing complete ✓")

    def retrieve(
        self,
        query_image: Image.Image,
        top_k: int = 3,
    ) -> list[dict]:
        """
        Retrieve the top-k most relevant reports for a query X-ray.

        Parameters
        ----------
        query_image : PIL.Image.Image
        top_k : int

        Returns
        -------
        list of dicts with keys: rank, score, text, image
        """
        assert self._corpus_embeddings is not None, "Call index_corpus first."

        query_emb = self.encode_images([query_image])  # (1, patches, dim)
        scores = self.score_corpus(query_emb)

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for rank, idx in enumerate(top_indices):
            results.append(
                {
                    "rank": rank + 1,
                    "score": float(scores[idx]),
                    "text": self._corpus_texts[idx],
                    "image": self._corpus_images[idx],
                }
            )
        return results

    def retrieve_by_text(
        self,
        query_text: str,
        top_k: int = 3,
    ) -> list[dict]:
        """
        Retrieve the top-k most relevant reports using a text query.
        Useful for pure-text QA retrieval as a comparison baseline.
        """
        assert self._corpus_embeddings is not None, "Call index_corpus first."

        query_emb = self.encode_queries([query_text])  # (1, patches, dim)
        scores = self.score_corpus(query_emb)

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for rank, idx in enumerate(top_indices):
            results.append(
                {
                    "rank": rank + 1,
                    "score": float(scores[idx]),
                    "text": self._corpus_texts[idx],
                    "image": self._corpus_images[idx],
                }
            )
        return results

    # ── Persistence ───────────────────────────────────────────────────────────

    def save_index(self, path: str | Path) -> None:
        """Save corpus embeddings and texts to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self._corpus_embeddings, path / "embeddings.pt")
        import json
        (path / "texts.json").write_text(json.dumps(self._corpus_texts))
        print(f"[ColPali] Index saved to {path}")

    def load_index(self, path: str | Path) -> None:
        """Load corpus embeddings and texts from disk."""
        path = Path(path)
        self._corpus_embeddings = torch.load(path / "embeddings.pt", map_location="cpu")
        import json
        self._corpus_texts = json.loads((path / "texts.json").read_text())
        print(f"[ColPali] Index loaded from {path} ({len(self._corpus_texts)} docs)")
