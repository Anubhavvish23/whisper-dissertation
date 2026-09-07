from __future__ import annotations

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


NLLB_MODEL_NAME = "facebook/nllb-200-distilled-600M"

WHISPER_TO_NLLB = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "eo": "epo_Latn",
}


def load_translation_pipeline(model_name: str = NLLB_MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()
    return {"tokenizer": tokenizer, "model": model}


def _get_lang_id(tokenizer, lang_code: str) -> int:
    if hasattr(tokenizer, "lang_code_to_id") and lang_code in tokenizer.lang_code_to_id:
        return tokenizer.lang_code_to_id[lang_code]
    if hasattr(tokenizer, "get_lang_id"):
        return tokenizer.get_lang_id(lang_code)
    return tokenizer.convert_tokens_to_ids(lang_code)


def translate_to_english(translator, text: str, source_language_code: str) -> dict:
    cleaned = (text or "").strip()
    source_code = (source_language_code or "en").lower()

    if not cleaned:
        return {
            "translated_text": "",
            "source_nllb": None,
            "target_nllb": "eng_Latn",
            "skipped": True,
            "message": "No text available for translation.",
        }

    if source_code == "en":
        return {
            "translated_text": cleaned,
            "source_nllb": "eng_Latn",
            "target_nllb": "eng_Latn",
            "skipped": True,
            "message": "Text is already English.",
        }

    source_nllb = WHISPER_TO_NLLB.get(source_code)
    if source_nllb is None:
        return {
            "translated_text": cleaned,
            "source_nllb": None,
            "target_nllb": "eng_Latn",
            "skipped": True,
            "message": f"No NLLB mapping for language '{source_code}'. Showing original text.",
        }

    tokenizer = translator["tokenizer"]
    model = translator["model"]

    tokenizer.src_lang = source_nllb
    inputs = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=512)
    forced_bos_token_id = _get_lang_id(tokenizer, "eng_Latn")

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_length=512,
        )

    translated = tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()

    return {
        "translated_text": translated,
        "source_nllb": source_nllb,
        "target_nllb": "eng_Latn",
        "skipped": False,
        "message": "Translation completed.",
    }
