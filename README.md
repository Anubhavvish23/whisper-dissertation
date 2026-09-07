# Multilingual NLP Audio Lab

A Streamlit web app for multilingual speech and NLP analysis.

Upload English / Hindi / Esperanto audio and get transcription, WER, sentiment, named entities, and English translation on one dashboard.

---

## Project flow

```
START
  ↓
User uploads audio (English / Hindi / Esperanto)
  ↓
Whisper → language detection + speech-to-text
  ↓
WER + Error Taxonomy (substitutions / insertions / deletions)
  ↓
Sentiment Analysis (TextBlob)
  ↓
Named Entity Recognition (spaCy)
  ↓
Translation to English (NLLB) — if not already English
  ↓
Results shown on Streamlit frontend dashboard
```

---

## Features

| Stage | Tool | What it does |
|-------|------|--------------|
| Speech-to-Text | OpenAI Whisper | Detects language and transcribes audio |
| Evaluation | jiwer | Calculates WER and error taxonomy |
| Sentiment | TextBlob | Positive / negative / neutral |
| NER | spaCy (`en_core_web_sm`) | Names, places, organizations |
| Translation | NLLB-200 distilled 600M | Translates non-English text to English |
| UI | Streamlit | Frontend dashboard (not raw JSON) |

---

## Tech stack

- Python 3.13
- Streamlit
- openai-whisper
- torch / torchaudio
- transformers (NLLB)
- jiwer
- spaCy + TextBlob
- Hugging Face `datasets` (LibriSpeech evaluation)

---

## Dataset evaluation

### LibriSpeech
- Used **LibriSpeech clean test** subset (30 samples)
- Model: Whisper `tiny`
- Mode: **evaluation only** (no fine-tuning for handover)
- **Overall WER: 6.29%**

### Mozilla Common Voice
- Official Common Voice is no longer freely downloadable from Hugging Face
- It now requires **Mozilla Data Collective** account / terms access
- So evaluation was done on **LibriSpeech** instead for now

Results are shown in the Streamlit UI. Offline eval JSON is also written locally to `output/dataset_eval_results.json` (gitignored).

---

## Project structure

```
whisper-dissertation/
├── app.py                  # Streamlit frontend dashboard
├── config.py               # Model / dataset settings
├── requirements.txt
├── setup_dataset.py        # Download LibriSpeech eval subset
├── evaluate.py             # Dataset WER evaluation script
├── analyze_errors.py       # WER / error taxonomy helper
├── finetune_whisper.py     # Optional fine-tune script (not required to run app)
├── src/
│   ├── transcription.py    # Whisper
│   ├── wer_analysis.py     # WER + taxonomy
│   ├── sentiment_analysis.py
│   ├── ner_analysis.py
│   ├── translation.py      # NLLB
│   └── pipeline.py         # Full pipeline
├── dataset/                # Local eval data (gitignored)
└── output/                 # Metrics / results (gitignored)
```

---

## Setup (Windows)

```powershell
cd whisper-dissertation
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

---

## Run the app

```powershell
venv\Scripts\activate
streamlit run app.py
```

Open: [http://localhost:8501](http://localhost:8501)

1. Upload an audio file  
2. (Optional) paste a reference transcript for real WER  
3. Click **Run full pipeline**  
4. View transcript, WER, sentiment, NER, and English translation on the dashboard  

First run downloads models and can take a few minutes.

---

## Evaluate on LibriSpeech

```powershell
venv\Scripts\activate
python setup_dataset.py
python evaluate.py
```

Or reuse cached LibriSpeech samples:

```powershell
python finalize_libri_eval.py
```

---

## Important notes

- App uses **pretrained** models by default (good for demo + project transfer)
- Fine-tuning script exists but is **optional**
- WER needs a **reference transcript** (or dataset labels) to be meaningful
- NER/sentiment run on English text (original if English, else translation)
- Planned deployment target: Hugging Face Spaces

---

## Team / academic use

Built as a multilingual NLP dissertation / lab project demonstrating:

1. Automatic speech recognition (Whisper)
2. Quantitative evaluation (WER on LibriSpeech)
3. Downstream NLP (sentiment + NER)
4. Multilingual translation (NLLB)
5. User-facing frontend (Streamlit)
