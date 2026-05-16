"""
Vector Store Builder
====================

Reads MIMIC-CXR CSV, loads X-ray images, and indexes them with both
ColPali and CLIP so the RAG pipeline can retrieve at inference time.

Usage
-----
python src/retrieval/vector_store.py \
    --reports data/mimic_cxr.csv \
    --images-dir data/images \
    --colpali-index data/colpali_index \
    --clip-index data/clip_index \
    --max-docs 1000
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


def load_images_from_df(
    df: pd.DataFrame,
    image_col: str,
    images_dir: str,
    max_size: int = 512,
) -> tuple[list[Image.Image], list[int]]:
    """
    Load images referenced in the DataFrame.

    Images are resized to max_size (preserving aspect ratio) and converted
    to RGB. Returns the loaded images and the indices of successfully loaded rows.
    """
    images = []
    valid_indices = []
    images_dir = Path(images_dir)

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Loading images"):
        img_path = images_dir / str(row[image_col])
        try:
            img = Image.open(img_path).convert("RGB")
            # Resize while preserving aspect ratio
            img.thumbnail((max_size, max_size), Image.LANCZOS)
            images.append(img)
            valid_indices.append(idx)
        except Exception as e:
            print(f"  Warning: could not load {img_path}: {e}")

    return images, valid_indices


def build_colpali_index(
    images: list[Image.Image],
    texts: list[str],
    output_path: str,
    hf_token: str | None = None,
    batch_size: int = 4,
) -> None:
    """Build and save a ColPali index."""
    from src.models.colpali_model import ColPaliRetriever

    retriever = ColPaliRetriever(hf_token=hf_token)
    retriever.index_corpus(images, texts, batch_size=batch_size)
    retriever.save_index(output_path)
    print(f"[ColPali] Index saved: {output_path}")


def build_clip_index(
    images: list[Image.Image],
    texts: list[str],
    output_path: str,
    batch_size: int = 32,
) -> None:
    """Build and save a CLIP index."""
    from src.models.clip_model import CLIPRetriever

    retriever = CLIPRetriever()

    print("[CLIP] Encoding images …")
    img_emb = retriever.encode_images(images, batch_size=batch_size)

    print("[CLIP] Encoding texts …")
    txt_emb = retriever.encode_texts(texts, batch_size=batch_size)

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    np.save(output_path / "image_emb.npy", img_emb)
    np.save(output_path / "text_emb.npy", txt_emb)
    (output_path / "texts.json").write_text(json.dumps(texts))
    print(f"[CLIP] Index saved: {output_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build retrieval indexes for MIMIC-CXR")
    parser.add_argument("--reports", required=True, help="Path to mimic_cxr.csv")
    parser.add_argument("--images-dir", default="data/images", help="Directory with X-ray images")
    parser.add_argument("--image-col", default="image_path", help="CSV column with image filenames")
    parser.add_argument("--text-col", default="text", help="CSV column with report text")
    parser.add_argument("--colpali-index", default="data/colpali_index")
    parser.add_argument("--clip-index", default="data/clip_index")
    parser.add_argument("--max-docs", type=int, default=None, help="Limit corpus size")
    parser.add_argument("--skip-colpali", action="store_true")
    parser.add_argument("--skip-clip", action="store_true")
    args = parser.parse_args()

    # Load dataframe
    df = pd.read_csv(args.reports).dropna(subset=[args.text_col])
    if args.max_docs:
        df = df.head(args.max_docs)

    print(f"Processing {len(df)} reports …")

    # Load images
    images, valid_idx = load_images_from_df(df, args.image_col, args.images_dir)
    texts = [df.loc[i, args.text_col] for i in valid_idx]

    print(f"Successfully loaded {len(images)} images.")

    hf_token = os.getenv("HF_TOKEN")

    if not args.skip_colpali:
        build_colpali_index(images, texts, args.colpali_index, hf_token=hf_token)

    if not args.skip_clip:
        build_clip_index(images, texts, args.clip_index)

    print("\nAll indexes built successfully.")
