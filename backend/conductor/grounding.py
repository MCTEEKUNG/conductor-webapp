"""Inference-time grounding check for sentence outputs (honest failure instead of hallucination).

Same idea as the training gate ``research.train_sentence_colab.assess_grounding``: a translation that
does not change when the hands are masked was not produced from the hands. At inference we run the
model a second time with ``mask_hands=True`` and compare the two outputs; if they are (near) identical
the output is rejected.
"""
from __future__ import annotations

from collections import Counter
from typing import Any


def _norm(text: str) -> str:
    return "".join(str(text or "").split())


def char_ngram_f(hyp: str, ref: str, *, max_n: int = 6, beta: float = 2.0) -> float:
    """chrF-style character n-gram F-score in [0, 100], whitespace ignored."""
    h, r = _norm(hyp), _norm(ref)
    precisions: list[float] = []
    recalls: list[float] = []
    for n in range(1, max_n + 1):
        hn = Counter(h[i : i + n] for i in range(len(h) - n + 1))
        rn = Counter(r[i : i + n] for i in range(len(r) - n + 1))
        if not hn or not rn:
            continue
        overlap = sum((hn & rn).values())
        precisions.append(overlap / sum(hn.values()))
        recalls.append(overlap / sum(rn.values()))
    if not precisions:
        return 0.0
    p = sum(precisions) / len(precisions)
    rc = sum(recalls) / len(recalls)
    if p + rc == 0:
        return 0.0
    return 100.0 * (1 + beta**2) * p * rc / (beta**2 * p + rc)


def grounding_check(full: str, masked: str, *, max_similarity: float) -> dict[str, Any]:
    """Compare the normal output with the hands-masked output.

    ``similarity`` is 100 for identical text (after removing whitespace), else the chrF-style score of
    the masked output against the normal one. ``grounded`` is ``similarity < max_similarity``.
    An empty masked output counts as grounded (masking the hands removed the translation).
    An empty normal output is never grounded (there is nothing to show).
    """
    if not _norm(full):
        return {"checked": True, "similarity": 100.0, "max_similarity": float(max_similarity),
                "grounded": False, "masked_text": masked}
    if _norm(full) == _norm(masked):
        similarity = 100.0
    else:
        similarity = char_ngram_f(masked, full)
    return {
        "checked": True,
        "similarity": round(similarity, 1),
        "max_similarity": float(max_similarity),
        "grounded": similarity < float(max_similarity),
        "masked_text": masked,
    }
