from __future__ import annotations

from src.wer_analysis import calculate_wer


def analyze_transcript_errors(reference_text: str, hypothesis_text: str) -> dict:
    return calculate_wer(reference_text, hypothesis_text)


if __name__ == "__main__":
    sample = analyze_transcript_errors(
        "the quick brown fox jumps over the lazy dog",
        "the quick brown fox jump over lazy dog",
    )
    print(sample)
