from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import whisper
from datasets import load_from_disk
from jiwer import Compose, RemoveMultipleSpaces, RemovePunctuation, Strip, ToLowerCase, wer

from setup_dataset import (
    LIBRI_DIR,
    download_common_voice_eval,
    download_librispeech_eval,
)
from src.wer_analysis import calculate_wer


NORMALIZER = Compose(
    [
        ToLowerCase(),
        RemovePunctuation(),
        RemoveMultipleSpaces(),
        Strip(),
    ]
)

OUTPUT_PATH = Path("output/dataset_eval_results.json")


def load_eval_dataset(path: Path, downloader):
    if path.exists() and any(path.iterdir()):
        print(f"Loading cached dataset from {path}")
        return load_from_disk(str(path))
    return downloader()


def transcribe_array(model, audio_array, sampling_rate: int = 16000) -> str:
    audio = np.asarray(audio_array, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp_path = tmp.name
        sf.write(tmp_path, audio, sampling_rate)
    try:
        result = model.transcribe(tmp_path, task="transcribe")
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return (result.get("text") or "").strip()


def evaluate_dataset(name: str, dataset, model, language_hint: str | None = None) -> dict:
    preds = []
    refs = []
    rows = []

    for i in range(len(dataset)):
        row = dataset[i]
        audio = row["audio"]
        reference = (row.get("sentence") or row.get("text") or "").strip()
        if not reference:
            continue

        if language_hint:
            result = model.transcribe(
                np.asarray(audio["array"], dtype=np.float32),
                language=language_hint,
                task="transcribe",
            )
            hypothesis = (result.get("text") or "").strip()
        else:
            hypothesis = transcribe_array(model, audio["array"], audio["sampling_rate"])

        detail = calculate_wer(reference, hypothesis)
        preds.append(NORMALIZER(hypothesis))
        refs.append(NORMALIZER(reference))
        rows.append(
            {
                "index": i,
                "reference": reference,
                "hypothesis": hypothesis,
                "wer_percent": detail["wer_percent"],
                "substitutions": detail["substitutions"],
                "insertions": detail["insertions"],
                "deletions": detail["deletions"],
            }
        )
        print(f"[{name} {i+1}/{len(dataset)}] WER={detail['wer_percent']}%")
        print(f"  REF: {reference[:90]}")
        print(f"  HYP: {hypothesis[:90]}")

    overall = float(wer(refs, preds)) if refs else None
    return {
        "dataset": name,
        "samples": len(rows),
        "wer": overall,
        "wer_percent": None if overall is None else round(overall * 100, 2),
        "examples": rows[:5],
        "all_rows": rows,
    }


def main(model_size: str = "tiny", max_samples: int = 40):
    print(f"Loading Whisper model: {model_size}")
    model = whisper.load_model(model_size)

    results = []

    libri = load_eval_dataset(
        LIBRI_DIR,
        lambda: download_librispeech_eval(num_samples=max_samples),
    )
    results.append(evaluate_dataset("LibriSpeech test.clean", libri, model, language_hint="en"))

    try:
        cv_en_dir = Path("dataset/common_voice_en_eval")
        cv_en = load_eval_dataset(
            cv_en_dir,
            lambda: download_common_voice_eval("en", num_samples=max_samples, save_dir=cv_en_dir),
        )
        source = "Mozilla Common Voice / FLEURS fallback EN"
        meta_path = cv_en_dir / "source_meta.json"
        if meta_path.exists():
            import json as _json

            meta = _json.loads(meta_path.read_text(encoding="utf-8"))
            source = f"{meta.get('kind')} ({meta.get('source_repo')}) EN"
        results.append(evaluate_dataset(source, cv_en, model, language_hint="en"))
    except Exception as exc:
        results.append(
            {
                "dataset": "Mozilla Common Voice EN",
                "error": str(exc),
                "wer_percent": None,
                "note": "Official Common Voice now requires Mozilla Data Collective access.",
            }
        )

    try:
        cv_hi_dir = Path("dataset/common_voice_hi_eval")
        cv_hi = load_eval_dataset(
            cv_hi_dir,
            lambda: download_common_voice_eval("hi", num_samples=max_samples, save_dir=cv_hi_dir),
        )
        source = "Mozilla Common Voice / FLEURS fallback HI"
        meta_path = cv_hi_dir / "source_meta.json"
        if meta_path.exists():
            import json as _json

            meta = _json.loads(meta_path.read_text(encoding="utf-8"))
            source = f"{meta.get('kind')} ({meta.get('source_repo')}) HI"
        results.append(evaluate_dataset(source, cv_hi, model, language_hint="hi"))
    except Exception as exc:
        results.append(
            {
                "dataset": "Mozilla Common Voice HI",
                "error": str(exc),
                "wer_percent": None,
                "note": "Official Common Voice now requires Mozilla Data Collective access.",
            }
        )

    summary = {
        "model": f"openai-whisper {model_size}",
        "mode": "evaluation_only_no_training",
        "results": [
            {
                "dataset": r.get("dataset"),
                "samples": r.get("samples"),
                "wer_percent": r.get("wer_percent"),
                "error": r.get("error"),
            }
            for r in results
        ],
        "details": results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n===== SUMMARY =====")
    print(json.dumps(summary["results"], indent=2))
    print(f"Saved full results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main(model_size="tiny", max_samples=30)
