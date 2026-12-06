"""
Feature 1: Data Ingestion and Preprocessing Module

Provides CSV loading, automatic column detection with manual mapping support,
missing-value handling, duplicate removal, context-preserving text cleaning,
rating/date normalization, dataset statistics, and preprocessing operation logs.
"""

from dataclasses import dataclass, field
import html
import io
import re
from typing import Any

import numpy as np
import pandas as pd

from utils.helpers import get_logger

logger = get_logger(__name__)


COLUMN_CANDIDATES = {
    "review_text": [
        "review_body", "reviewtext", "review_text", "review", "text",
        "comment", "feedback", "body", "content", "description",
    ],
    "review_title": [
        "review_title", "summary", "title", "headline", "subject",
    ],
    "rating": [
        "stars", "overall", "rating", "star_rating", "score", "rate",
    ],
    "product_name": [
        "product_name", "product_title", "product", "item_name", "asin", "product_id", "item",
    ],
    "category": [
        "product_category", "category", "domain", "department", "product_type",
    ],
    "date": [
        "reviewtime", "review_date", "date", "created_at", "timestamp", "unixreviewtime", "time",
    ],
    "sentiment": [
        "sentiment", "expected_sentiment", "actual_sentiment", "label", "polarity",
    ],
}


@dataclass
class IngestionReport:
    """Tracks dataset statistics and every preprocessing step applied."""

    raw_rows: int = 0
    raw_columns: int = 0
    clean_rows: int = 0
    missing_text_dropped: int = 0
    duplicates_removed: int = 0
    empty_after_clean_dropped: int = 0
    column_mapping: dict[str, str | None] = field(default_factory=dict)
    operations_log: list[dict[str, Any]] = field(default_factory=list)
    dataset_stats: dict[str, Any] = field(default_factory=dict)


def load_csv_source(source: Any, max_rows: int | None = None) -> pd.DataFrame:
    """Load a CSV from a file path or uploaded file buffer with encoding fallback."""
    encodings = ("utf-8", "utf-8-sig", "latin-1")
    last_err = None

    if isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        for enc in encodings:
            try:
                return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, nrows=max_rows)
            except Exception as exc:
                last_err = exc
    elif hasattr(source, "read"):
        raw_bytes = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8", errors="replace")
        for enc in encodings:
            try:
                return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, nrows=max_rows)
            except Exception as exc:
                last_err = exc
    else:
        for enc in encodings:
            try:
                return pd.read_csv(source, encoding=enc, nrows=max_rows)
            except Exception as exc:
                last_err = exc

    raise ValueError(f"Could not parse CSV file: {last_err}")


def detect_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Automatically detect standard review dataset columns case-insensitively."""
    lower_to_actual = {str(col).strip().lower(): str(col) for col in df.columns}
    mapping: dict[str, str | None] = {}
    used_cols: set[str] = set()

    for role, candidates in COLUMN_CANDIDATES.items():
        matched = None
        for cand in candidates:
            if cand in lower_to_actual and lower_to_actual[cand] not in used_cols:
                matched = lower_to_actual[cand]
                break
        mapping[role] = matched
        if matched:
            used_cols.add(matched)

    # Fallback heuristic for review_text: pick longest average string column not yet assigned
    if mapping["review_text"] is None:
        text_cols = [
            str(c) for c in df.select_dtypes(include=["object", "string"]).columns
            if str(c) not in used_cols
        ]
        if text_cols:
            avg_lens = {
                c: df[c].dropna().astype(str).str.len().mean() if not df[c].dropna().empty else 0.0
                for c in text_cols
            }
            best_col = max(avg_lens, key=avg_lens.get)
            if avg_lens[best_col] > 0:
                mapping["review_text"] = best_col

    return mapping


def clean_review_context(text: str) -> str:
    """
    Clean noisy markup/URLs/whitespace while preserving punctuation, casing cues,
    numbers (e.g., '2 days', '100%'), and negation words needed by downstream NLP/LLMs.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    value = html.unescape(str(text))
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"[\r\n\t]+", " ", value)
    value = re.sub(r"\s{2,}", " ", value).strip()
    return value


def normalize_sentiment_label(value: Any) -> str | None:
    """Normalize arbitrary sentiment labels into Negative / Neutral / Positive."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    val = str(value).strip().lower()
    if val in {"pos", "positive", "1", "good", "satisfied"}:
        return "Positive"
    if val in {"neg", "negative", "-1", "bad", "unsatisfied"}:
        return "Negative"
    if val in {"neu", "neutral", "0", "mixed"}:
        return "Neutral"
    return None


def map_rating_to_sentiment(rating: Any) -> str | None:
    """Map standard 1-5 star ratings into Negative / Neutral / Positive."""
    if rating is None or (isinstance(rating, float) and np.isnan(rating)):
        return None
    try:
        num = float(rating)
    except (TypeError, ValueError):
        return None
    if num <= 2.5:
        return "Negative"
    if num < 3.5:
        return "Neutral"
    return "Positive"


def parse_dates_flexible(series: pd.Series) -> pd.Series:
    """Parse ISO/human date strings or Unix timestamps into pandas datetime."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series, unit="s", errors="coerce")
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.notna().sum() == 0:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().sum() > 0:
            parsed = pd.to_datetime(numeric, unit="s", errors="coerce")
    return parsed


def preprocess_dataset(
    df: pd.DataFrame,
    column_mapping: dict[str, str | None] | None = None,
    drop_duplicates: bool = True,
    derive_sentiment_from_rating: bool = True,
) -> tuple[pd.DataFrame, IngestionReport]:
    """
    Standardize, clean, deduplicate, and audit an uploaded review dataframe.

    Returns (cleaned_dataframe, IngestionReport).
    """
    if df is None or df.empty:
        raise ValueError("Uploaded dataset is empty.")

    auto_map = detect_columns(df)
    mapping = {**auto_map, **(column_mapping or {})}
    text_col = mapping.get("review_text")
    if not text_col or text_col not in df.columns:
        raise ValueError("No valid review text column selected or detected.")

    report = IngestionReport(
        raw_rows=int(len(df)),
        raw_columns=int(len(df.columns)),
        column_mapping=mapping,
    )

    work = df.copy()
    report.operations_log.append({
        "step": "Load Raw Dataset",
        "rows_before": len(work),
        "rows_after": len(work),
        "details": f"Loaded {len(work):,} rows and {len(work.columns)} columns. Mapped text column='{text_col}'.",
    })

    # 1. Handle missing review text
    before_missing = len(work)
    work[text_col] = work[text_col].replace({"": np.nan, "nan": np.nan, "None": np.nan})
    work = work.dropna(subset=[text_col]).copy()
    work["review_text"] = work[text_col].astype(str).apply(clean_review_context)
    work = work[work["review_text"].str.len() > 0].copy()
    report.missing_text_dropped = int(before_missing - len(work))
    report.operations_log.append({
        "step": "Handle Missing & Empty Reviews",
        "rows_before": before_missing,
        "rows_after": len(work),
        "details": f"Dropped {report.missing_text_dropped:,} rows with missing or empty review text.",
    })

    # 2. Optional title normalization & combined full_text
    title_col = mapping.get("review_title")
    if title_col and title_col in work.columns:
        work["review_title"] = work[title_col].fillna("").astype(str).apply(clean_review_context)
        work["full_text"] = np.where(
            work["review_title"].str.len() > 0,
            work["review_title"] + " - " + work["review_text"],
            work["review_text"],
        )
        report.operations_log.append({
            "step": "Combine Title & Review Text",
            "rows_before": len(work),
            "rows_after": len(work),
            "details": f"Cleaned '{title_col}' and merged with '{text_col}' into 'full_text'.",
        })
    else:
        work["review_title"] = ""
        work["full_text"] = work["review_text"]

    # 3. Duplicate review removal (normalized lowercase whitespace key)
    if drop_duplicates:
        before_dup = len(work)
        work["_dedup_key"] = (
            work["full_text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        )
        work = work.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"])
        report.duplicates_removed = int(before_dup - len(work))
        report.operations_log.append({
            "step": "Deduplicate Reviews",
            "rows_before": before_dup,
            "rows_after": len(work),
            "details": f"Removed {report.duplicates_removed:,} exact/normalized duplicate reviews.",
        })

    # 4. Normalize rating
    rating_col = mapping.get("rating")
    if rating_col and rating_col in work.columns:
        work["rating"] = pd.to_numeric(work[rating_col], errors="coerce")
        valid_ratings = int(work["rating"].notna().sum())
        report.operations_log.append({
            "step": "Normalize Numeric Ratings",
            "rows_before": len(work),
            "rows_after": len(work),
            "details": f"Parsed '{rating_col}' into numeric 'rating' ({valid_ratings:,} valid values).",
        })
    else:
        work["rating"] = np.nan

    # 5. Normalize ground truth sentiment (explicit column or optionally rating-derived)
    sent_col = mapping.get("sentiment")
    if sent_col and sent_col in work.columns:
        work["ground_truth_sentiment"] = work[sent_col].apply(normalize_sentiment_label)
        work["ground_truth_source"] = "explicit_label"
        report.operations_log.append({
            "step": "Normalize Ground-Truth Labels",
            "rows_before": len(work),
            "rows_after": len(work),
            "details": f"Normalized explicit sentiment labels from '{sent_col}'.",
        })
    elif derive_sentiment_from_rating and work["rating"].notna().any():
        work["ground_truth_sentiment"] = work["rating"].apply(map_rating_to_sentiment)
        work["ground_truth_source"] = "derived_from_rating"
        report.operations_log.append({
            "step": "Derive Proxy Sentiment from Ratings",
            "rows_before": len(work),
            "rows_after": len(work),
            "details": "Mapped ratings (<=2 Negative, 3 Neutral, >=4 Positive) as rating-derived labels.",
        })
    else:
        work["ground_truth_sentiment"] = None
        work["ground_truth_source"] = "none"

    # 6. Product / category / date metadata
    prod_col = mapping.get("product_name")
    if prod_col and prod_col in work.columns:
        work["product_name"] = work[prod_col].fillna("Unspecified Product").astype(str).str.strip()
    else:
        work["product_name"] = "Uploaded Product"

    cat_col = mapping.get("category")
    if cat_col and cat_col in work.columns:
        work["category"] = work[cat_col].fillna("General").astype(str).str.strip()
    else:
        work["category"] = "General"

    date_col = mapping.get("date")
    if date_col and date_col in work.columns:
        work["review_date"] = parse_dates_flexible(work[date_col])
        valid_dates = int(work["review_date"].notna().sum())
        report.operations_log.append({
            "step": "Parse Review Dates",
            "rows_before": len(work),
            "rows_after": len(work),
            "details": f"Parsed '{date_col}' into datetime ({valid_dates:,} valid timestamps).",
        })
    else:
        work["review_date"] = pd.NaT

    # 7. Assign stable review IDs and basic length features
    work = work.reset_index(drop=True)
    work["review_id"] = [f"REV-{i + 1:05d}" for i in range(len(work))]
    work["word_count"] = work["review_text"].str.split().str.len().fillna(0).astype(int)
    work["char_count"] = work["review_text"].str.len().fillna(0).astype(int)

    report.clean_rows = int(len(work))
    report.dataset_stats = compute_dataset_statistics(work)

    logger.info(
        "Ingestion complete: raw=%d -> clean=%d (dropped_missing=%d, dropped_dup=%d)",
        report.raw_rows,
        report.clean_rows,
        report.missing_text_dropped,
        report.duplicates_removed,
    )
    return work, report


def compute_dataset_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive summary metrics for a standardized review dataframe."""
    if df is None or df.empty:
        return {}

    avg_rating = float(df["rating"].mean()) if "rating" in df.columns and df["rating"].notna().any() else None
    valid_dates = df["review_date"].dropna() if "review_date" in df.columns else pd.Series(dtype="datetime64[ns]")
    date_range = (
        f"{valid_dates.min().strftime('%Y-%m-%d')} to {valid_dates.max().strftime('%Y-%m-%d')}"
        if not valid_dates.empty
        else "Not available"
    )
    gt_count = int(df["ground_truth_sentiment"].notna().sum()) if "ground_truth_sentiment" in df.columns else 0

    return {
        "total_reviews": int(len(df)),
        "avg_rating": round(avg_rating, 2) if avg_rating is not None else None,
        "avg_word_count": round(float(df["word_count"].mean()), 1) if "word_count" in df.columns else 0.0,
        "median_word_count": float(df["word_count"].median()) if "word_count" in df.columns else 0.0,
        "unique_products": int(df["product_name"].nunique()) if "product_name" in df.columns else 1,
        "unique_categories": int(df["category"].nunique()) if "category" in df.columns else 1,
        "date_range": date_range,
        "has_dates": bool(not valid_dates.empty),
        "ground_truth_count": gt_count,
        "ground_truth_source": (
            str(df["ground_truth_source"].iloc[0]) if "ground_truth_source" in df.columns and len(df) > 0 else "none"
        ),
    }

