"""
Evaluation utilities for comparing model outputs.

Metrics computed
----------------
Report Generation mode:
  - BLEU-1, BLEU-4   (n-gram overlap with reference reports)
  - ROUGE-L           (longest common subsequence)
  - BERTScore         (semantic similarity via BERT)

QA / Retrieval mode:
  - Precision@K       (fraction of top-K retrieved docs that are relevant)
  - MRR               (Mean Reciprocal Rank)
  - Answer ROUGE-L    (generated answer vs gold answer)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np


# ── BLEU ─────────────────────────────────────────────────────────────────────

def compute_bleu(hypotheses: list[str], references: list[str]) -> dict[str, float]:
    """
    Compute corpus-level BLEU-1 and BLEU-4.

    Parameters
    ----------
    hypotheses : model-generated texts
    references : ground-truth texts

    Returns
    -------
    dict with bleu_1 and bleu_4
    """
    from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

    smoothie = SmoothingFunction().method4
    ref_tokenised = [[ref.lower().split()] for ref in references]
    hyp_tokenised = [hyp.lower().split() for hyp in hypotheses]

    return {
        "bleu_1": corpus_bleu(ref_tokenised, hyp_tokenised, weights=(1, 0, 0, 0), smoothing_function=smoothie),
        "bleu_4": corpus_bleu(ref_tokenised, hyp_tokenised, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie),
    }


# ── ROUGE ─────────────────────────────────────────────────────────────────────

def compute_rouge(hypotheses: list[str], references: list[str]) -> dict[str, float]:
    """
    Compute ROUGE-1, ROUGE-2, ROUGE-L.

    Returns
    -------
    dict with rouge_1, rouge_2, rouge_l (F1 scores)
    """
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = {"rouge_1": [], "rouge_2": [], "rouge_l": []}

    for hyp, ref in zip(hypotheses, references):
        result = scorer.score(ref, hyp)
        scores["rouge_1"].append(result["rouge1"].fmeasure)
        scores["rouge_2"].append(result["rouge2"].fmeasure)
        scores["rouge_l"].append(result["rougeL"].fmeasure)

    return {k: float(np.mean(v)) for k, v in scores.items()}


# ── BERTScore ─────────────────────────────────────────────────────────────────

def compute_bertscore(
    hypotheses: list[str],
    references: list[str],
    model_type: str = "distilbert-base-uncased",
) -> dict[str, float]:
    """
    Compute BERTScore (precision, recall, F1).

    Uses distilbert by default for speed; swap to a medical BERT
    (e.g. 'emilyalsentzer/Bio_ClinicalBERT') for domain-appropriate scoring.

    Returns
    -------
    dict with bert_p, bert_r, bert_f1
    """
    from bert_score import score as bert_score_fn

    P, R, F1 = bert_score_fn(hypotheses, references, model_type=model_type, verbose=False)
    return {
        "bert_p":  float(P.mean()),
        "bert_r":  float(R.mean()),
        "bert_f1": float(F1.mean()),
    }


# ── Retrieval metrics ─────────────────────────────────────────────────────────

def precision_at_k(retrieved_ids: list[list[str]], relevant_ids: list[list[str]], k: int) -> float:
    """
    Compute mean Precision@K.

    Parameters
    ----------
    retrieved_ids : list of [list of retrieved doc IDs per query]
    relevant_ids  : list of [list of relevant doc IDs per query]
    k             : cutoff rank

    Returns
    -------
    float — mean P@K across queries
    """
    scores = []
    for ret, rel in zip(retrieved_ids, relevant_ids):
        top_k = ret[:k]
        rel_set = set(rel)
        hits = sum(1 for doc_id in top_k if doc_id in rel_set)
        scores.append(hits / k)
    return float(np.mean(scores))


def mean_reciprocal_rank(retrieved_ids: list[list[str]], relevant_ids: list[list[str]]) -> float:
    """
    Compute Mean Reciprocal Rank (MRR).

    Returns
    -------
    float — MRR across queries
    """
    reciprocal_ranks = []
    for ret, rel in zip(retrieved_ids, relevant_ids):
        rel_set = set(rel)
        rr = 0.0
        for rank, doc_id in enumerate(ret, start=1):
            if doc_id in rel_set:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)
    return float(np.mean(reciprocal_ranks))


# ── Aggregate evaluation ──────────────────────────────────────────────────────

def evaluate_reports(
    hypotheses: list[str],
    references: list[str],
    compute_bert: bool = True,
    bert_model: str = "distilbert-base-uncased",
) -> dict[str, float]:
    """
    Run all report generation metrics.

    Returns
    -------
    dict with all metric scores
    """
    results: dict[str, float] = {}
    results.update(compute_bleu(hypotheses, references))
    results.update(compute_rouge(hypotheses, references))
    if compute_bert:
        results.update(compute_bertscore(hypotheses, references, bert_model))
    return results


def print_comparison_table(
    model_names: list[str],
    metric_dicts: list[dict[str, float]],
) -> None:
    """Pretty-print a comparison table of model metrics."""
    if not metric_dicts:
        return

    all_metrics = list(metric_dicts[0].keys())
    col_w = max(len(m) for m in all_metrics) + 2
    name_w = max(len(n) for n in model_names) + 2

    # Header
    header = f"{'Metric':<{col_w}}" + "".join(f"{n:>{name_w}}" for n in model_names)
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))

    for metric in all_metrics:
        row = f"{metric:<{col_w}}"
        for md in metric_dicts:
            val = md.get(metric, 0.0)
            row += f"{val:>{name_w}.4f}"
        print(row)

    print("=" * len(header) + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate model predictions")
    parser.add_argument("--predictions", required=True, help="JSON with list of {hypothesis, reference}")
    parser.add_argument("--no-bert", action="store_true", help="Skip BERTScore (slow)")
    args = parser.parse_args()

    with open(args.predictions) as f:
        data = json.load(f)

    hyps = [d["hypothesis"] for d in data]
    refs = [d["reference"] for d in data]

    print(f"Evaluating {len(hyps)} predictions …")
    metrics = evaluate_reports(hyps, refs, compute_bert=not args.no_bert)

    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
