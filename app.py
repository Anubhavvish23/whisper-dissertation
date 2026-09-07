from __future__ import annotations

import streamlit as st

from src.ner_analysis import load_spacy_model
from src.pipeline import run_pipeline
from src.transcription import load_whisper_model
from src.translation import load_translation_pipeline


st.set_page_config(
    page_title="Multilingual NLP Audio Lab",
    page_icon="🎙️",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_whisper_model(model_size: str):
    return load_whisper_model(model_size)


@st.cache_resource(show_spinner=False)
def get_translator():
    return load_translation_pipeline()


@st.cache_resource(show_spinner=False)
def get_nlp():
    return load_spacy_model("en_core_web_sm")


def render_header():
    st.title("Multilingual NLP Audio Lab")
    st.caption(
        "Upload English / Hindi / Esperanto audio → Whisper transcription → "
        "WER + Error Taxonomy → Sentiment → NER → English translation"
    )


def render_sidebar():
    with st.sidebar:
        st.header("Settings")
        whisper_size = st.selectbox(
            "Whisper model",
            options=["tiny", "base", "small"],
            index=1,
            help="tiny/base are best for laptops and free hosting.",
        )
        st.markdown("---")
        st.markdown("**Pipeline**")
        st.markdown(
            "1. Whisper language detection + transcription  \n"
            "2. WER + substitutions / insertions / deletions  \n"
            "3. Sentiment (TextBlob on English text)  \n"
            "4. NER (spaCy English)  \n"
            "5. NLLB translation to English"
        )
        st.markdown("---")
        st.markdown("**Datasets for research mode**")
        st.markdown("Mozilla Common Voice · LibriSpeech (use sample clips + reference text)")
        return whisper_size


def main():
    render_header()
    whisper_size = render_sidebar()

    left, right = st.columns([1, 1])

    with left:
        st.subheader("1. Upload audio")
        audio_file = st.file_uploader(
            "Audio file",
            type=["wav", "mp3", "m4a", "flac", "ogg", "webm"],
        )
        reference_text = st.text_area(
            "Optional reference transcript (needed for real WER)",
            height=120,
            placeholder="Paste the correct transcript here to calculate WER...",
        )
        run_button = st.button("Run full pipeline", type="primary", use_container_width=True)

    with right:
        st.subheader("2. Live preview")
        if audio_file is not None:
            st.audio(audio_file)
            st.write(f"File: `{audio_file.name}`")
        else:
            st.info("Upload an audio file to begin.")

    if not run_button:
        st.markdown("---")
        st.markdown(
            "Tip: for a strong demo, upload a short clip and paste its correct transcript "
            "so WER and the error taxonomy show real numbers."
        )
        return

    if audio_file is None:
        st.error("Please upload an audio file first.")
        return

    with st.spinner("Loading models (first run can take a few minutes)..."):
        whisper_model = get_whisper_model(whisper_size)
        translator = get_translator()
        nlp = get_nlp()

    audio_bytes = audio_file.getvalue()

    with st.spinner("Running Whisper → WER → Sentiment → NER → Translation..."):
        result = run_pipeline(
            whisper_model=whisper_model,
            translator=translator,
            nlp=nlp,
            audio_bytes=audio_bytes,
            filename=audio_file.name,
            reference_text=reference_text,
        )

    transcription = result["transcription"]
    wer_result = result["wer"]
    translation = result["translation"]
    sentiment = result["sentiment"]
    ner = result["ner"]

    st.success("Pipeline finished.")
    st.markdown("---")
    st.subheader("Results dashboard")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Detected language", transcription["language_name"])
    m2.metric(
        "WER %",
        "—" if wer_result["wer_percent"] is None else f"{wer_result['wer_percent']}%",
    )
    m3.metric("Sentiment", sentiment["label"].title())
    m4.metric("Entities found", ner["count"])

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("#### Transcript (Whisper)")
        st.write(transcription["transcript"] or "_No speech detected_")
    with t2:
        st.markdown("#### English translation (NLLB)")
        st.write(translation["translated_text"] or "_No translation_")
        st.caption(translation["message"])

    st.markdown("#### WER + Error Taxonomy")
    if wer_result["wer"] is None:
        st.warning(wer_result["message"])
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Substitutions", wer_result["substitutions"])
        c2.metric("Insertions", wer_result["insertions"])
        c3.metric("Deletions", wer_result["deletions"])
        c4.metric("Hits (correct)", wer_result["hits"])
        st.caption(wer_result["message"])

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("#### Sentiment Analysis (TextBlob)")
        st.write(
            {
                "label": sentiment["label"],
                "polarity": sentiment["polarity"],
                "subjectivity": sentiment["subjectivity"],
            }
        )
        st.caption("Polarity: -1 negative → +1 positive. Subjectivity: 0 objective → 1 subjective.")
    with s2:
        st.markdown("#### Named Entity Recognition (spaCy)")
        if ner["entities"]:
            st.dataframe(ner["entities"], use_container_width=True)
        else:
            st.info("No named entities detected in the English text.")

    with st.expander("Raw pipeline output"):
        st.json(result)


if __name__ == "__main__":
    main()
