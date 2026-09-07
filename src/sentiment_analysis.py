from __future__ import annotations

from textblob import TextBlob


def analyze_sentiment(text: str) -> dict:
    cleaned = (text or "").strip()
    if not cleaned:
        return {
            "label": "neutral",
            "polarity": 0.0,
            "subjectivity": 0.0,
            "message": "No text available for sentiment analysis.",
        }

    blob = TextBlob(cleaned)
    polarity = float(blob.sentiment.polarity)
    subjectivity = float(blob.sentiment.subjectivity)

    if polarity > 0.1:
        label = "positive"
    elif polarity < -0.1:
        label = "negative"
    else:
        label = "neutral"

    return {
        "label": label,
        "polarity": round(polarity, 4),
        "subjectivity": round(subjectivity, 4),
        "message": "Sentiment analysis completed.",
    }
