from __future__ import annotations

from src.ner_analysis import extract_entities
from src.sentiment_analysis import analyze_sentiment
from src.transcription import transcribe_audio
from src.translation import translate_to_english
from src.wer_analysis import calculate_wer


def run_pipeline(
    whisper_model,
    translator,
    nlp,
    audio_bytes: bytes,
    filename: str,
    reference_text: str = "",
) -> dict:
    transcription = transcribe_audio(whisper_model, audio_bytes, filename)
    transcript = transcription["transcript"]
    language_code = transcription["language_code"]

    wer_result = calculate_wer(reference_text, transcript)
    translation = translate_to_english(translator, transcript, language_code)

    english_text = translation["translated_text"] or transcript
    sentiment = analyze_sentiment(english_text)
    ner = extract_entities(nlp, english_text)

    return {
        "transcription": transcription,
        "wer": wer_result,
        "translation": translation,
        "sentiment": sentiment,
        "ner": ner,
        "english_text_for_nlp": english_text,
    }
