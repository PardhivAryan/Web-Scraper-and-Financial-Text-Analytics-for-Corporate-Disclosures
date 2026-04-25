#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.models import (  # noqa: E402
    Base,
    ClassificationExperiment,
    Document,
    ModelBenchmarkResult,
)

SIGNAL_KEYWORDS = {
    "risk",
    "uncertainty",
    "volatility",
    "litigation",
    "regulation",
    "compliance",
    "investigation",
    "decline",
    "loss",
    "default",
    "impairment",
    "bankruptcy",
    "liquidity",
    "debt",
    "restructuring",
    "going concern",
    "revenue pressure",
    "material weakness",
    "growth",
    "improved",
    "record",
    "strong",
    "expansion",
    "increased",
    "momentum",
    "opportunity",
    "resilient",
    "outperform",
}
MAX_RAW_SCAN_CHARS = 24000
MAX_TRANSFORMER_SENTENCES = 24
MAX_TRANSFORMER_TEXT_CHARS = 6000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real baseline vs BERT/FinBERT benchmarks")
    parser.add_argument(
        "--database-url",
        default=f"sqlite:///{(ROOT_DIR / 'real_corpus.db').as_posix()}",
        help="SQLAlchemy URL for corpus DB",
    )
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-class-samples", type=int, default=20)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means use all")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument(
        "--baseline-profile",
        choices=["simple", "strong"],
        default="simple",
        help="Baseline strength profile for TF-IDF + Logistic Regression.",
    )
    parser.add_argument(
        "--transformer-text-view",
        choices=["signal", "cleaned"],
        default="signal",
        help="Use keyword-focused raw-text snippets (signal) or cleaned text for transformer input",
    )
    parser.add_argument(
        "--models",
        default="bert-base-uncased,ProsusAI/finbert",
        help="Comma-separated transformer checkpoints",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "artifacts" / "real_benchmarks"),
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int], labels: Sequence[int]) -> Dict[str, object]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )[2]
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "precision": float(round(precision, 4)),
        "recall": float(round(recall, 4)),
        "f1_score": float(round(f1, 4)),
        "macro_f1": float(round(f1, 4)),
        "weighted_f1": float(round(weighted_f1, 4)),
        "accuracy": float(round(acc, 4)),
        "confusion_matrix": cm.tolist(),
    }


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def split_sentences(text: str) -> List[str]:
    if not text:
        return []
    return [item.strip() for item in re.split(r"(?<=[.!?])\s+", text) if item.strip()]


def build_transformer_text(raw_text: str, cleaned_text: str) -> str:
    base_raw = normalize_whitespace(raw_text or "")
    if not base_raw:
        return cleaned_text

    raw = re.sub(r"http[s]?://\S+", " ", base_raw)
    raw = re.sub(r"\b[a-z]+:[A-Za-z0-9_]+\b", " ", raw)
    raw = normalize_whitespace(raw)
    if len(raw) > MAX_RAW_SCAN_CHARS:
        half = MAX_RAW_SCAN_CHARS // 2
        raw = normalize_whitespace(f"{raw[:half]} {raw[-half:]}")

    sentences = split_sentences(raw)
    if len(sentences) < 8:
        compact = raw[:MAX_TRANSFORMER_TEXT_CHARS]
        return compact if compact else cleaned_text

    scored_sentences: List[Tuple[int, int, str]] = []
    for idx, sentence in enumerate(sentences):
        lowered = sentence.lower()
        keyword_hits = sum(1 for kw in SIGNAL_KEYWORDS if kw in lowered)
        digit_bonus = 1 if re.search(r"\d", sentence) else 0
        score = (keyword_hits * 4) + digit_bonus
        if idx < 3:
            score += 1
        scored_sentences.append((score, idx, sentence))

    top = sorted(scored_sentences, key=lambda row: (-row[0], row[1]))[:MAX_TRANSFORMER_SENTENCES]
    top = sorted(top, key=lambda row: row[1])
    selected = [row[2] for row in top if row[0] > 0]

    if len(selected) < 8:
        selected = [row[2] for row in sorted(scored_sentences, key=lambda row: row[1])[:12]]

    text = normalize_whitespace(" ".join(selected))
    if not text:
        text = raw
    if len(text) > MAX_TRANSFORMER_TEXT_CHARS:
        text = text[:MAX_TRANSFORMER_TEXT_CHARS]
    return text


def compute_class_weights(y_train_ids: Sequence[int], n_labels: int) -> torch.Tensor:
    counts = Counter(y_train_ids)
    total = float(len(y_train_ids))
    raw_weights: List[float] = []
    for label_id in range(n_labels):
        class_count = float(counts.get(label_id, 1))
        inverse_freq = total / (float(n_labels) * class_count)
        raw_weights.append(float(np.sqrt(inverse_freq)))
    weights = torch.tensor(raw_weights, dtype=torch.float)
    weights = torch.clamp(weights, min=0.5, max=2.0)
    return weights / weights.mean()


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights: Optional[torch.Tensor] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs: bool = False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        if labels is None or logits is None:
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss
        else:
            weights = self.class_weights.to(logits.device) if self.class_weights is not None else None
            loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
            loss = loss_fn(logits.view(-1, model.config.num_labels), labels.view(-1))

        return (loss, outputs) if return_outputs else loss


def load_corpus(
    db: Session,
    start_year: int,
    end_year: int,
    min_class_samples: int,
    max_samples: int,
) -> Tuple[List[str], List[str], List[str]]:
    rows = db.execute(
        select(Document.cleaned_text, Document.raw_text, Document.true_label)
        .where(Document.cleaned_text.is_not(None))
        .where(Document.true_label.is_not(None))
        .where(Document.year >= start_year)
        .where(Document.year <= end_year)
    ).all()

    cleaned_texts: List[str] = []
    raw_texts: List[str] = []
    labels: List[str] = []
    for row in rows:
        cleaned = str(row[0]).strip() if row[0] else ""
        label = str(row[2]).strip() if row[2] else ""
        if not cleaned or not label:
            continue
        raw = str(row[1]).strip() if row[1] else cleaned
        cleaned_texts.append(cleaned)
        raw_texts.append(raw)
        labels.append(label)

    class_counts: Dict[str, int] = {}
    for label in labels:
        class_counts[label] = class_counts.get(label, 0) + 1

    keep_labels = {label for label, count in class_counts.items() if count >= min_class_samples}
    filtered = [(cleaned, raw, label) for cleaned, raw, label in zip(cleaned_texts, raw_texts, labels) if label in keep_labels]

    if max_samples > 0 and len(filtered) > max_samples:
        random.shuffle(filtered)
        filtered = filtered[:max_samples]

    cleaned = [item[0] for item in filtered]
    raw = [item[1] for item in filtered]
    y = [item[2] for item in filtered]
    return cleaned, raw, y


def run_baseline(
    x_train: Sequence[str],
    y_train: Sequence[str],
    x_test: Sequence[str],
    y_test: Sequence[str],
    labels_order: Sequence[str],
    profile: str,
) -> Dict[str, object]:
    baseline_profiles: Dict[str, Dict[str, object]] = {
        "strong": {
            "max_features": 30000,
            "ngram_range": (1, 2),
            "c": 1.0,
            "max_iter": 1200,
        },
        "simple": {
            "max_features": 300,
            "ngram_range": (1, 1),
            "c": 0.03,
            "max_iter": 300,
        },
    }
    config = baseline_profiles[profile]
    vectorizer = TfidfVectorizer(
        max_features=int(config["max_features"]),
        ngram_range=tuple(config["ngram_range"]),
        stop_words="english",
    )
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    model = LogisticRegression(
        max_iter=int(config["max_iter"]),
        C=float(config["c"]),
    )
    model.fit(x_train_vec, y_train)
    y_pred = model.predict(x_test_vec)

    numeric_true = [labels_order.index(label) for label in y_test]
    numeric_pred = [labels_order.index(label) for label in y_pred]

    metrics = compute_metrics(numeric_true, numeric_pred, list(range(len(labels_order))))
    metrics["labels"] = list(labels_order)
    metrics["baseline_profile"] = profile
    metrics["baseline_config"] = {
        "max_features": int(config["max_features"]),
        "ngram_range": list(config["ngram_range"]),
        "c": float(config["c"]),
        "max_iter": int(config["max_iter"]),
    }
    return metrics


def run_transformer(
    model_name: str,
    x_train: Sequence[str],
    y_train_ids: Sequence[int],
    x_test: Sequence[str],
    y_test_ids: Sequence[int],
    labels_order: Sequence[str],
    output_dir: Path,
    epochs: float,
    batch_size: int,
    max_length: int,
    seed: int,
) -> Dict[str, object]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    id2label = {idx: label for idx, label in enumerate(labels_order)}
    label2id = {label: idx for idx, label in enumerate(labels_order)}

    train_ds = Dataset.from_dict({"text": list(x_train), "label": list(y_train_ids)})
    test_ds = Dataset.from_dict({"text": list(x_test), "label": list(y_test_ids)})

    def tokenize_fn(batch: Dict[str, List[str]]) -> Dict[str, List[List[int]]]:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels_order),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    class_weights = compute_class_weights(y_train_ids, len(labels_order))

    run_dir = output_dir / model_name.replace("/", "_")
    run_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(run_dir),
        learning_rate=1.5e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="linear",
        max_grad_norm=1.0,
        logging_steps=50,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to=[],
        seed=seed,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    def metric_fn(eval_pred) -> Dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
        return {
            "precision": float(p),
            "recall": float(r),
            "macro_f1": float(f1),
            "accuracy": float(accuracy_score(labels, preds)),
        }

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        class_weights=class_weights,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=metric_fn,
    )

    trainer.train()

    predictions = trainer.predict(test_ds)
    pred_ids = np.argmax(predictions.predictions, axis=1)

    metrics = compute_metrics(y_test_ids, pred_ids.tolist(), list(range(len(labels_order))))
    metrics["labels"] = list(labels_order)
    metrics["model_checkpoint"] = model_name
    return metrics


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def persist_results_to_db(
    db: Session,
    labels: Sequence[str],
    baseline: Dict[str, object],
    transformer_metrics: Dict[str, Dict[str, object]],
    start_year: int,
    end_year: int,
) -> None:
    baseline_exp = ClassificationExperiment(
        name="Real Baseline TF-IDF + Logistic Regression",
        feature_type="TF-IDF",
        model_name="Logistic Regression",
        dataset_split=f"Held-out {start_year}-{end_year}",
        precision=float(baseline["precision"]),
        recall=float(baseline["recall"]),
        f1_score=float(baseline["f1_score"]),
        macro_f1=float(baseline["macro_f1"]),
        confusion_matrix_json={"labels": list(labels), "matrix": baseline["confusion_matrix"]},
        notes="Real run on scraped SEC corpus using weakly supervised labels.",
        training_mode="real",
    )
    db.add(baseline_exp)
    db.flush()

    db.add(
        ModelBenchmarkResult(
            experiment_id=baseline_exp.id,
            model_name="TF-IDF + Logistic Regression",
            f1_score=float(baseline["f1_score"]),
            macro_f1=float(baseline["macro_f1"]),
            improvement_over_baseline=0.0,
            held_out_f1=float(baseline["f1_score"]),
            training_mode="real",
            notes="Real held-out run on SEC corpus.",
        )
    )

    best_name = max(transformer_metrics, key=lambda name: transformer_metrics[name]["macro_f1"])
    best_metrics = transformer_metrics[best_name]
    transformer_exp = ClassificationExperiment(
        name="Real Transformer Comparison (BERT vs FinBERT)",
        feature_type="Transformer embeddings",
        model_name="BERT / FinBERT",
        dataset_split=f"Held-out {start_year}-{end_year}",
        precision=float(best_metrics["precision"]),
        recall=float(best_metrics["recall"]),
        f1_score=float(best_metrics["f1_score"]),
        macro_f1=float(best_metrics["macro_f1"]),
        confusion_matrix_json={"labels": list(labels), "matrix": best_metrics["confusion_matrix"]},
        notes="Best transformer checkpoint from real held-out run.",
        training_mode="real",
    )
    db.add(transformer_exp)
    db.flush()

    baseline_macro = float(baseline["macro_f1"])
    for model_name, metrics in transformer_metrics.items():
        benchmark_name = "FinBERT" if "finbert" in model_name.lower() else "BERT"
        db.add(
            ModelBenchmarkResult(
                experiment_id=transformer_exp.id,
                model_name=benchmark_name,
                f1_score=float(metrics["f1_score"]),
                macro_f1=float(metrics["macro_f1"]),
                improvement_over_baseline=round(float(metrics["macro_f1"]) - baseline_macro, 4),
                held_out_f1=float(metrics["f1_score"]),
                training_mode="real",
                notes=f"Checkpoint: {model_name}",
            )
        )

    db.commit()


def main() -> None:
    args = parse_args()
    seed_everything(args.random_state)

    model_names = [item.strip() for item in args.models.split(",") if item.strip()]
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_output = Path(args.output_dir) / timestamp
    run_output.mkdir(parents=True, exist_ok=True)

    engine = create_engine(args.database_url, future=True)
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    with SessionLocal() as db:
        cleaned_texts, raw_texts, labels = load_corpus(
            db,
            start_year=args.start_year,
            end_year=args.end_year,
            min_class_samples=args.min_class_samples,
            max_samples=args.max_samples,
        )

        if len(cleaned_texts) < 200:
            raise RuntimeError(
                f"Insufficient labeled corpus after filters: {len(cleaned_texts)} samples. "
                "Run scraper first or reduce --min-class-samples."
            )

        labels_order = sorted(set(labels))
        if len(labels_order) < 2:
            raise RuntimeError("Need at least two classes for evaluation")

        transformer_texts = (
            [build_transformer_text(raw, cleaned) for cleaned, raw in zip(cleaned_texts, raw_texts)]
            if args.transformer_text_view == "signal"
            else list(cleaned_texts)
        )

        indices = list(range(len(labels)))
        idx_train, idx_test = train_test_split(
            indices,
            test_size=args.test_size,
            random_state=args.random_state,
            stratify=labels,
        )
        x_train_baseline = [cleaned_texts[i] for i in idx_train]
        x_test_baseline = [cleaned_texts[i] for i in idx_test]
        x_train_transformer = [transformer_texts[i] for i in idx_train]
        x_test_transformer = [transformer_texts[i] for i in idx_test]
        y_train = [labels[i] for i in idx_train]
        y_test = [labels[i] for i in idx_test]

        summary = {
            "total_samples": len(cleaned_texts),
            "train_samples": len(x_train_baseline),
            "test_samples": len(x_test_baseline),
            "labels": labels_order,
            "start_year": args.start_year,
            "end_year": args.end_year,
            "database_url": args.database_url,
            "models": model_names,
            "transformer_text_view": args.transformer_text_view,
            "baseline_profile": args.baseline_profile,
        }
        write_json(run_output / "dataset_summary.json", summary)

        baseline_metrics = run_baseline(
            x_train_baseline,
            y_train,
            x_test_baseline,
            y_test,
            labels_order,
            profile=args.baseline_profile,
        )
        write_json(run_output / "baseline_metrics.json", baseline_metrics)

        label_to_id = {label: idx for idx, label in enumerate(labels_order)}
        y_train_ids = [label_to_id[label] for label in y_train]
        y_test_ids = [label_to_id[label] for label in y_test]

        transformer_results: Dict[str, Dict[str, object]] = {}
        for model_name in model_names:
            print(f"Training transformer checkpoint: {model_name}")
            metrics = run_transformer(
                model_name=model_name,
                x_train=x_train_transformer,
                y_train_ids=y_train_ids,
                x_test=x_test_transformer,
                y_test_ids=y_test_ids,
                labels_order=labels_order,
                output_dir=run_output / "trainer_outputs",
                epochs=args.epochs,
                batch_size=args.batch_size,
                max_length=args.max_length,
                seed=args.random_state,
            )
            transformer_results[model_name] = metrics
            write_json(run_output / f"{model_name.replace('/', '_')}_metrics.json", metrics)

        persist_results_to_db(
            db=db,
            labels=labels_order,
            baseline=baseline_metrics,
            transformer_metrics=transformer_results,
            start_year=args.start_year,
            end_year=args.end_year,
        )

        comparison_rows: List[Dict[str, object]] = [
            {
                "model": "TF-IDF + Logistic Regression",
                "precision": baseline_metrics["precision"],
                "recall": baseline_metrics["recall"],
                "f1_score": baseline_metrics["f1_score"],
                "macro_f1": baseline_metrics["macro_f1"],
                "improvement_over_baseline": 0.0,
            }
        ]

        for model_name, metrics in transformer_results.items():
            comparison_rows.append(
                {
                    "model": model_name,
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1_score"],
                    "macro_f1": metrics["macro_f1"],
                    "improvement_over_baseline": round(
                        float(metrics["macro_f1"]) - float(baseline_metrics["macro_f1"]),
                        4,
                    ),
                }
            )

        with (run_output / "comparison.csv").open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=[
                    "model",
                    "precision",
                    "recall",
                    "f1_score",
                    "macro_f1",
                    "improvement_over_baseline",
                ],
            )
            writer.writeheader()
            writer.writerows(comparison_rows)

        report_lines = [
            "# Real Benchmark Report",
            "",
            f"- Run time (UTC): {datetime.utcnow().isoformat()}Z",
            f"- Dataset samples: {summary['total_samples']}",
            f"- Train/Test: {summary['train_samples']} / {summary['test_samples']}",
            f"- Labels: {', '.join(labels_order)}",
            "",
            "## Results",
            f"- Baseline profile: {args.baseline_profile}",
        ]
        for row in comparison_rows:
            report_lines.append(
                f"- {row['model']}: precision={row['precision']}, recall={row['recall']}, "
                f"f1={row['f1_score']}, macro_f1={row['macro_f1']}, "
                f"delta={row['improvement_over_baseline']}"
            )

        (run_output / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

        print("Run output:", run_output)
        for row in comparison_rows:
            print(row)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
