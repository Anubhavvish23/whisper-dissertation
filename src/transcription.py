from __future__ import annotations

import tempfile
from pathlib import Path

import whisper


LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "eo": "Esperanto",
}


def load_whisper_model(model_size: str = "base"):
    return whisper.load_model(model_size)


def transcribe_audio(model, audio_bytes: bytes, filename: str = "audio.wav") -> dict:
    suffix = Path(filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        result = model.transcribe(tmp_path, task="transcribe")
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    language_code = (result.get("language") or "en").lower()
    return {
        "transcript": (result.get("text") or "").strip(),
        "language_code": language_code,
        "language_name": LANGUAGE_NAMES.get(language_code, language_code.upper()),
        "segments": result.get("segments") or [],
    }
