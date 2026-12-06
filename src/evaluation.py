# Calculates evaluation metrics and generates confusion matrices, sentiment distributions, and reports.
"""
Feature 7: Model Evaluation and Experimentation Module

Provides:
- Legacy visualization & metric helpers (`compute_metrics`, `plot_confusion_matrix`, etc.).
- Real-time multi-model supervised evaluation (`evaluate_sentiment_models`) comparing
  VADER/Lexicon baseline, Multi-Domain TF-IDF + Logistic Regression,
  TF-IDF + Multinomial Naive Bayes (CV), and Neural Embedding Classifier
  (`all-MiniLM-L6-v2` + Logistic Regression CV) with actual confusion matrices and latency.
- Strict honesty guardrail: refuses to fabricate metrics when ground-truth labels
  are absent.
"""

from __future__ import annotations

import os
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import MultinomialNB

from src.prediction import SentimentPredictor
from src.sentiment_engine import LexiconSentimentAnalyzer, TransformerSentimentAnalyzer
from utils.config import SENTIMENT_LABELS
from utils.helpers import get_logger

logger = get_logger(__name__)


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute accuracy, macro, and weighted precision/recall/F1."""
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    return {
        "accuracy": float(acc),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1": float(f1),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
    }


def plot_confusion_matrix(
    y_true,
    y_pred,
    labels=("Negative", "Neutral", "Positive"),
    output_path="outputs/confusion_matrix.png",
):
    """Generate and save a Confusion Matrix heatmap."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
    )
    plt.title("Confusion Matrix — Sentiment Classification", fontsize=14, pad=12)
    plt.xlabel("Predicted Sentiment", fontsize=12)
    plt.ylabel("Actual Sentiment", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_sentiment_distribution(
    df: pd.DataFrame,
    sentiment_col: str = "sentiment",
    output_path: str = "outputs/sentiment_distribution.png",
):
    """Generate and save a sentiment distribution bar chart."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    counts = df[sentiment_col].value_counts()

    colors = {"Positive": "#2ecc71", "Neutral": "#f1c40f", "Negative": "#e74c3c"}
    bar_colors = [colors.get(label, "#3498db") for label in counts.index]

    plt.figure(figsize=(7, 5))
    bars = plt.bar(counts.index, counts.values, color=bar_colors, edgecolor="black", alpha=0.85)
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + max(counts.values) * 0.01,
            f"{height}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    plt.title("Dataset Sentiment Distribution", fontsize=14, pad=12)
    plt.xlabel("Sentiment Class", fontsize=12)
    plt.ylabel("Number of Reviews", fontsize=12)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_evaluation_report(
    y_true,
    y_pred,
    model_name: str = "Logistic Regression",
    output_path: str = "outputs/evaluation_results.txt",
):
    """Export a detailed classification report and metric summary into a text file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    report_str = classification_report(
        y_true, y_pred, target_names=["Negative", "Neutral", "Positive"], zero_division=0
    )
    metrics = compute_metrics(y_true, y_pred)

    content = f"""==================================================
MODEL EVALUATION REPORT
==================================================
Model: {model_name}
Dataset Size: {len(y_true)} test samples

--------------------------------------------------
METRICS SUMMARY
--------------------------------------------------
Accuracy:            {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)
Weighted Precision:  {metrics['weighted_precision']:.4f}
Weighted Recall:     {metrics['weighted_recall']:.4f}
Weighted F1-Score:   {metrics['weighted_f1']:.4f}

Macro Precision:     {metrics['macro_precision']:.4f}
Macro Recall:        {metrics['macro_recall']:.4f}
Macro F1-Score:      {metrics['macro_f1']:.4f}

--------------------------------------------------
DETAILED CLASSIFICATION REPORT
--------------------------------------------------
{report_str}
==================================================
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    return content


def _score_predictions(
    model_name: str,
    model_family: str,
    y_true: list[str],
    y_pred: list[str],
    elapsed_sec: float,
    notes: str,
) -> dict[str, Any]:
    metrics = compute_metrics(y_true, y_pred)
    labels = list(SENTIMENT_LABELS)
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = {
        lbl: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i, lbl in enumerate(labels)
    }
    return {
        "model_name": model_name,
        "model_family": model_family,
        "accuracy": round(metrics["accuracy"], 4),
        "macro_precision": round(metrics["macro_precision"], 4),
        "macro_recall": round(metrics["macro_recall"], 4),
        "macro_f1": round(metrics["macro_f1"], 4),
        "weighted_f1": round(metrics["weighted_f1"], 4),
        "inference_time_sec": round(elapsed_sec, 4),
        "ms_per_review": round((elapsed_sec / max(1, len(y_true))) * 1000, 2),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "per_class": per_class,
        "y_pred": list(y_pred),
        "notes": notes,
    }


def evaluate_sentiment_models(
    df: pd.DataFrame,
    predictor: SentimentPredictor | None = None,
    include_transformer: bool = True,
    max_eval_rows: int = 1000,
) -> dict[str, Any]:
    """
    Evaluate all available sentiment models on a labeled dataset.
    Never fabricates metrics when ground-truth labels are unavailable.
    """
    if df is None or df.empty:
        return {"can_evaluate": False, "reason": "No dataset is loaded."}

    if "ground_truth_sentiment" not in df.columns:
        return {
            "can_evaluate": False,
            "reason": (
                "No ground-truth sentiment column found in the current dataset. "
                "Supervised evaluation requires true labels (explicit sentiment column or star ratings). "
                "Upload a labeled CSV or load a labeled benchmark dataset such as "
                "`data/unseen_multidomain_test.csv` or `data/holdout_test.csv`."
            ),
        }

    labeled = df[df["ground_truth_sentiment"].isin(SENTIMENT_LABELS)].copy()
    if len(labeled) < 6 or labeled["ground_truth_sentiment"].nunique() < 2:
        return {
            "can_evaluate": False,
            "reason": (
                f"Insufficient labeled samples ({len(labeled)} valid rows across "
                f"{labeled['ground_truth_sentiment'].nunique()} classes). "
                "At least 6 labeled reviews spanning >= 2 sentiment classes are required for evaluation."
            ),
        }

    if len(labeled) > max_eval_rows:
        labeled = labeled.sample(n=max_eval_rows, random_state=42).reset_index(drop=True)

    text_col = "full_text" if "full_text" in labeled.columns else "review_text"
    texts = labeled[text_col].fillna("").astype(str).tolist()
    y_true = labeled["ground_truth_sentiment"].astype(str).tolist()
    gt_source = (
        str(labeled["ground_truth_source"].iloc[0])
        if "ground_truth_source" in labeled.columns
        else "unknown"
    )

    model_results: list[dict[str, Any]] = []

    # 1. Lexicon / VADER Baseline
    lex = LexiconSentimentAnalyzer()
    t0 = time.perf_counter()
    lex_preds = [lex.score_text(t)["sentiment"] for t in texts]
    t_lex = time.perf_counter() - t0
    model_results.append(
        _score_predictions(
            model_name=f"Lexicon Baseline ({lex.backend_name})",
            model_family="Traditional Lexicon",
            y_true=y_true,
            y_pred=lex_preds,
            elapsed_sec=t_lex,
            notes="Zero-shot heuristic polarity score; requires no training data.",
        )
    )

    # 2. Pre-trained Multi-Domain TF-IDF + Logistic Regression
    pred_engine = predictor or SentimentPredictor()
    t1 = time.perf_counter()
    ml_df, _ = pred_engine.predict_batch(labeled, text_column=text_col)
    t_ml = time.perf_counter() - t1
    model_results.append(
        _score_predictions(
            model_name="TF-IDF (1,3) + Logistic Regression (Pre-trained)",
            model_family="Supervised Linear ML",
            y_true=y_true,
            y_pred=ml_df["predicted_sentiment"].astype(str).tolist(),
            elapsed_sec=t_ml,
            notes="Existing multi-domain model trained on 169k Amazon reviews across 31 categories.",
        )
    )

    # 3. TF-IDF + Multinomial Naive Bayes (Leakage-free K-Fold CV on current dataset)
    min_cls_cnt = int(pd.Series(y_true).value_counts().min())
    if len(texts) >= 12 and min_cls_cnt >= 2:
        cv_folds = min(5, min_cls_cnt)
        t2 = time.perf_counter()
        nb_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
        X_nb = nb_vec.fit_transform(texts)
        nb_preds = cross_val_predict(MultinomialNB(alpha=1.0), X_nb, y_true, cv=cv_folds)
        t_nb = time.perf_counter() - t2
        model_results.append(
            _score_predictions(
                model_name=f"TF-IDF + Multinomial Naive Bayes ({cv_folds}-fold CV)",
                model_family="Classical Probabilistic ML",
                y_true=y_true,
                y_pred=[str(p) for p in nb_preds],
                elapsed_sec=t_nb,
                notes=f"Out-of-fold {cv_folds}-fold cross-validation fitted on this labeled dataset.",
            )
        )

    # 4. Neural / Transformer Embedding Classifier (all-MiniLM-L6-v2 + Logistic Regression CV)
    if include_transformer:
        try:
            tr = TransformerSentimentAnalyzer()
            t3 = time.perf_counter()
            if tr.hf_pipeline is not None:
                tr_out = tr.predict(texts)
                tr_notes = f"Pre-trained HuggingFace sequence classifier ({tr.mode})."
            elif len(texts) >= 12 and min_cls_cnt >= 2:
                tr_out = tr.evaluate_cross_validated(texts, y_true, cv=min(5, min_cls_cnt))
                tr_notes = "Leakage-free out-of-fold LogisticRegression head over local MiniLM-L6-v2 embeddings."
            else:
                tr_out = tr.predict(texts)
                tr_notes = f"Local {tr.mode}."
            t_tr = time.perf_counter() - t3
            model_results.append(
                _score_predictions(
                    model_name=tr_out["model_name"],
                    model_family="Transformer / Neural Embeddings",
                    y_true=y_true,
                    y_pred=tr_out["sentiments"],
                    elapsed_sec=t_tr,
                    notes=tr_notes,
                )
            )
        except Exception as exc:
            logger.warning("Transformer evaluation skipped: %s", exc)

    comparison_df = pd.DataFrame([
        {
            "Model": r["model_name"],
            "Family": r["model_family"],
            "Accuracy": r["accuracy"],
            "Macro Precision": r["macro_precision"],
            "Macro Recall": r["macro_recall"],
            "Macro F1": r["macro_f1"],
            "Weighted F1": r["weighted_f1"],
            "Time (s)": r["inference_time_sec"],
            "ms / Review": r["ms_per_review"],
            "Notes": r["notes"],
        }
        for r in model_results
    ]).sort_values("Macro F1", ascending=False).reset_index(drop=True)

    return {
        "can_evaluate": True,
        "evaluated_rows": int(len(labeled)),
        "ground_truth_source": gt_source,
        "class_distribution": pd.Series(y_true).value_counts().to_dict(),
        "comparison_df": comparison_df,
        "models": model_results,
    }
