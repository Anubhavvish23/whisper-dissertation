from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import evaluate
import torch
from datasets import Audio, DatasetDict, load_from_disk
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from setup_dataset import DATASET_DIR, download_librispeech_subset


BASE_MODEL = "openai/whisper-tiny"
OUTPUT_DIR = Path("output/whisper_finetuned_tiny")
METRICS_PATH = Path("output/finetune_metrics.json")


@dataclass
class data_collator_speech_seq2seq_with_padding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def prepare_dataset(batch, processor):
    audio = batch["audio"]
    batch["input_features"] = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
    ).input_features[0]
    batch["labels"] = processor.tokenizer(batch["text"]).input_ids
    return batch


def load_or_download_dataset() -> DatasetDict:
    if (DATASET_DIR / "dataset_dict.json").exists() or (DATASET_DIR / "train").exists():
        print(f"Loading dataset from {DATASET_DIR}")
        dataset = load_from_disk(str(DATASET_DIR))
    else:
        dataset = download_librispeech_subset()
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    return dataset


def compute_wer_on_split(model, processor, dataset, device, max_samples: int = 50) -> float:
    wer_metric = evaluate.load("wer")
    model.eval()
    preds = []
    refs = []
    n = min(max_samples, len(dataset))

    for i in range(n):
        row = dataset[i]
        audio = row["audio"]
        inputs = processor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
            return_tensors="pt",
        ).input_features.to(device)

        with torch.no_grad():
            predicted_ids = model.generate(inputs, language="en", task="transcribe", max_new_tokens=128)

        pred_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip().lower()
        ref_text = row["text"].strip().lower()
        preds.append(pred_text)
        refs.append(ref_text)
        print(f"[{i+1}/{n}] REF: {ref_text[:80]}")
        print(f"         HYP: {pred_text[:80]}")

    score = wer_metric.compute(predictions=preds, references=refs)
    return float(score)


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = load_or_download_dataset()
    processor = WhisperProcessor.from_pretrained(BASE_MODEL, language="en", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
    model.generation_config.language = "en"
    model.generation_config.task = "transcribe"
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    print("Measuring WER before fine-tuning...")
    wer_before = compute_wer_on_split(model, processor, dataset["eval"], device, max_samples=len(dataset["eval"]))
    print(f"WER before: {wer_before:.4f} ({wer_before * 100:.2f}%)")

    print("Preparing features...")
    train_dataset = dataset["train"].map(
        lambda batch: prepare_dataset(batch, processor),
        remove_columns=dataset["train"].column_names,
        num_proc=1,
        desc="train features",
    )
    eval_dataset = dataset["eval"].map(
        lambda batch: prepare_dataset(batch, processor),
        remove_columns=dataset["eval"].column_names,
        num_proc=1,
        desc="eval features",
    )

    data_collator = data_collator_speech_seq2seq_with_padding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        return {"wer": wer_metric.compute(predictions=pred_str, references=label_str)}

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(OUTPUT_DIR),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=1e-5,
        warmup_steps=20,
        max_steps=100,
        fp16=False,
        eval_strategy="steps",
        eval_steps=50,
        save_steps=50,
        logging_steps=10,
        predict_with_generate=True,
        generation_max_length=128,
        report_to=[],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )

    print("Starting fine-tuning (CPU will be slow)...")
    trainer.train()
    trainer.save_model(str(OUTPUT_DIR))
    processor.save_pretrained(str(OUTPUT_DIR))

    print("Measuring WER after fine-tuning...")
    finetuned = WhisperForConditionalGeneration.from_pretrained(str(OUTPUT_DIR))
    finetuned.generation_config.language = "en"
    finetuned.generation_config.task = "transcribe"
    wer_after = compute_wer_on_split(
        finetuned,
        processor,
        dataset["eval"],
        device,
        max_samples=len(dataset["eval"]),
    )
    print(f"WER after: {wer_after:.4f} ({wer_after * 100:.2f}%)")

    metrics = {
        "base_model": BASE_MODEL,
        "dataset": "LibriSpeech clean validation subset",
        "train_samples": len(dataset["train"]),
        "eval_samples": len(dataset["eval"]),
        "max_steps": 100,
        "wer_before": wer_before,
        "wer_before_percent": round(wer_before * 100, 2),
        "wer_after": wer_after,
        "wer_after_percent": round(wer_after * 100, 2),
        "output_dir": str(OUTPUT_DIR),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics to {METRICS_PATH}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train()
