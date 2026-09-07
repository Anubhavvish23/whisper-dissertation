from __future__ import annotations

from jiwer import Compose, RemoveMultipleSpaces, RemovePunctuation, Strip, ToLowerCase, process_words, wer


NORMALIZER = Compose(
    [
        ToLowerCase(),
        RemovePunctuation(),
        RemoveMultipleSpaces(),
        Strip(),
    ]
)


def calculate_wer(reference_text: str, hypothesis_text: str) -> dict:
    reference = (reference_text or "").strip()
    hypothesis = (hypothesis_text or "").strip()

    if not reference:
        return {
            "wer": None,
            "wer_percent": None,
            "substitutions": 0,
            "insertions": 0,
            "deletions": 0,
            "hits": 0,
            "reference_words": 0,
            "hypothesis_words": 0,
            "error_taxonomy": [],
            "message": "Provide a reference transcript to calculate WER.",
        }

    if not hypothesis:
        return {
            "wer": 1.0,
            "wer_percent": 100.0,
            "substitutions": 0,
            "insertions": 0,
            "deletions": 0,
            "hits": 0,
            "reference_words": len(NORMALIZER(reference).split()),
            "hypothesis_words": 0,
            "error_taxonomy": [{"type": "deletion", "count": len(NORMALIZER(reference).split())}],
            "message": "Hypothesis transcript is empty.",
        }

    reference_norm = NORMALIZER(reference)
    hypothesis_norm = NORMALIZER(hypothesis)
    score = wer(reference_norm, hypothesis_norm)
    details = process_words(reference_norm, hypothesis_norm)

    taxonomy = [
        {"type": "substitution", "count": int(details.substitutions)},
        {"type": "insertion", "count": int(details.insertions)},
        {"type": "deletion", "count": int(details.deletions)},
        {"type": "hit", "count": int(details.hits)},
    ]

    return {
        "wer": float(score),
        "wer_percent": round(float(score) * 100, 2),
        "substitutions": int(details.substitutions),
        "insertions": int(details.insertions),
        "deletions": int(details.deletions),
        "hits": int(details.hits),
        "reference_words": int(details.truth_word_count) if hasattr(details, "truth_word_count") else len(reference_norm.split()),
        "hypothesis_words": int(details.hypothesis_word_count) if hasattr(details, "hypothesis_word_count") else len(hypothesis_norm.split()),
        "error_taxonomy": taxonomy,
        "message": "WER calculated successfully.",
    }
