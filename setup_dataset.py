from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, Dataset, load_dataset


LIBRI_DIR = Path("dataset/librispeech_eval")
EVAL_SAMPLES = 30


def decode_audio_row(row: dict) -> dict:
    audio = row["audio"]
    if isinstance(audio, dict) and audio.get("array") is not None:
        array = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio.get("sampling_rate") or 16000)
    elif isinstance(audio, dict) and audio.get("bytes"):
        array, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        if array.ndim > 1:
            array = array.mean(axis=1)
    elif isinstance(audio, dict) and audio.get("path"):
        array, sr = sf.read(audio["path"], dtype="float32")
        if array.ndim > 1:
            array = array.mean(axis=1)
    else:
        raise ValueError("Unsupported audio format in dataset row")

    if sr != 16000:
        import librosa

        array = librosa.resample(array, orig_sr=sr, target_sr=16000)
        sr = 16000

    sentence = row.get("sentence") or row.get("text") or row.get("transcription") or ""
    return {
        "audio": {"array": array.astype(np.float32), "sampling_rate": sr},
        "sentence": str(sentence).strip(),
        "id": str(row.get("id") or row.get("path") or ""),
    }


def _materialize_streaming(stream, num_samples: int) -> Dataset:
    rows = []
    for i, row in enumerate(stream):
        if i >= num_samples:
            break
        rows.append(decode_audio_row(row))
        if (i + 1) % 5 == 0:
            print(f"  collected {i + 1}/{num_samples}")
    if not rows:
        raise RuntimeError("No samples collected from streaming dataset")
    return Dataset.from_list(rows)


def download_librispeech_eval(num_samples: int = EVAL_SAMPLES, save_dir: Path = LIBRI_DIR):
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Streaming LibriSpeech clean test ({num_samples} samples)...")
    stream = load_dataset(
        "openslr/librispeech_asr",
        "clean",
        split="test",
        streaming=True,
    )
    stream = stream.cast_column("audio", Audio(sampling_rate=16000, decode=False))
    ds = _materialize_streaming(stream, num_samples)
    ds.save_to_disk(str(save_dir))
    print(f"Saved LibriSpeech eval samples={len(ds)} to {save_dir}")
    return ds


def download_common_voice_eval(
    language: str = "en",
    num_samples: int = EVAL_SAMPLES,
    save_dir: Path | None = None,
):
    if save_dir is None:
        save_dir = Path(f"dataset/common_voice_{language}_eval")
    save_dir.mkdir(parents=True, exist_ok=True)

    fleurs_lang = {
        "en": "en_us",
        "hi": "hi_in",
    }.get(language)

    candidates = []
    if fleurs_lang:
        candidates.append(("google/fleurs", fleurs_lang, "test", "fleurs_proxy_for_common_voice_style"))
    candidates.extend(
        [
            ("mozilla-foundation/common_voice_17_0", language, "test", "common_voice"),
            ("mozilla-foundation/common_voice_16_1", language, "test", "common_voice"),
            ("mozilla-foundation/common_voice_13_0", language, "test", "common_voice"),
        ]
    )

    last_error = None
    for repo, config, split, kind in candidates:
        try:
            print(f"Streaming {repo} config={config} ({num_samples} samples) [{kind}]...")
            stream = load_dataset(repo, config, split=split, streaming=True)
            stream = stream.cast_column("audio", Audio(sampling_rate=16000, decode=False))

            rows = []
            for i, row in enumerate(stream):
                if i >= num_samples:
                    break
                if "transcription" in row and "sentence" not in row and "text" not in row:
                    row = dict(row)
                    row["sentence"] = row["transcription"]
                rows.append(decode_audio_row(row))
                if (i + 1) % 5 == 0:
                    print(f"  collected {i + 1}/{num_samples}")

            ds = Dataset.from_list(rows)
            ds.save_to_disk(str(save_dir))
            meta = {"source_repo": repo, "config": config, "kind": kind, "language": language}
            (save_dir / "source_meta.json").write_text(
                __import__("json").dumps(meta, indent=2),
                encoding="utf-8",
            )
            print(f"Saved {kind} ({language}) samples={len(ds)} to {save_dir}")
            return ds
        except Exception as exc:
            last_error = exc
            print(f"Failed {repo}: {exc}")

    raise RuntimeError(
        "Could not download Common Voice / speech eval set. "
        "Official Mozilla Common Voice moved to Mozilla Data Collective (needs account). "
        "Tried FLEURS as fallback."
    ) from last_error


if __name__ == "__main__":
    download_librispeech_eval()
    for lang in ("en", "hi"):
        try:
            download_common_voice_eval(lang)
        except Exception as exc:
            print(f"Speech eval set {lang} skipped: {exc}")
