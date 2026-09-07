from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import whisper
from datasets import load_from_disk
from jiwer import Compose, RemoveMultipleSpaces, RemovePunctuation, Strip, ToLowerCase, wer

from src.wer_analysis import calculate_wer

normalizer = Compose(
    [ToLowerCase(), RemovePunctuation(), RemoveMultipleSpaces(), Strip()]
)

print("Loading whisper tiny + LibriSpeech cache...")
model = whisper.load_model("tiny")
ds = load_from_disk("dataset/librispeech_eval")

preds = []
refs = []
rows = []

for i in range(len(ds)):
    row = ds[i]
    audio = np.asarray(row["audio"]["array"], dtype=np.float32)
    hyp = (
        model.transcribe(audio, language="en", task="transcribe").get("text") or ""
    ).strip()
    ref = row["sentence"].strip()
    detail = calculate_wer(ref, hyp)
    preds.append(normalizer(hyp))
    refs.append(normalizer(ref))
    rows.append(
        {
            "index": i,
            "reference": ref,
            "hypothesis": hyp,
            "wer_percent": detail["wer_percent"],
        }
    )
    print(f"{i + 1}/{len(ds)} WER={detail['wer_percent']}%")

overall = float(wer(refs, preds))
summary = {
    "model": "openai-whisper tiny",
    "mode": "evaluation_only_no_training",
    "results": [
        {
            "dataset": "LibriSpeech clean test",
            "samples": len(rows),
            "wer_percent": round(overall * 100, 2),
        },
        {
            "dataset": "Mozilla Common Voice",
            "samples": None,
            "wer_percent": None,
            "error": (
                "Official Common Voice moved to Mozilla Data Collective "
                "(needs account). FLEURS fallback timed out on network."
            ),
        },
    ],
    "details": {"librispeech_examples": rows[:5], "all_librispeech_rows": rows},
}

out = Path("output/dataset_eval_results.json")
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print("OVERALL_LIBRI", round(overall * 100, 2))
print(json.dumps(summary["results"], indent=2))
print("Saved", out)
