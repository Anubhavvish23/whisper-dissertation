from __future__ import annotations

import spacy


def load_spacy_model(model_name: str = "en_core_web_sm"):
    try:
        return spacy.load(model_name)
    except OSError:
        from spacy.cli import download

        download(model_name)
        return spacy.load(model_name)


def extract_entities(nlp, text: str) -> dict:
    cleaned = (text or "").strip()
    if not cleaned:
        return {
            "entities": [],
            "count": 0,
            "message": "No text available for NER.",
        }

    doc = nlp(cleaned)
    entities = [
        {
            "text": ent.text,
            "label": ent.label_,
            "description": spacy.explain(ent.label_) or ent.label_,
            "start": ent.start_char,
            "end": ent.end_char,
        }
        for ent in doc.ents
    ]

    return {
        "entities": entities,
        "count": len(entities),
        "message": "Named entity recognition completed.",
    }
