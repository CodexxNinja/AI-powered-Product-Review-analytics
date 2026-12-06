"""Tests for NLP preprocessing, domain validation, and CSV data ingestion."""

import pandas as pd

from src.data_ingestion import detect_columns, preprocess_dataset
from src.domain_validation import validate_product_feedback_domain
from src.preprocessing import clean_text, preprocess_pipeline


def test_negation_preserved_in_preprocessing():
    cleaned = clean_text("I don't like this product at all.")
    assert "not" in cleaned
    processed = preprocess_pipeline("I don't like this product.")
    assert "not" in processed.split()


def test_domain_validation_blocks_health_allows_product():
    ood = validate_product_feedback_domain("I am not feeling well")
    assert ood["is_product_feedback"] is False

    valid = validate_product_feedback_domain("Battery life is terrible and delivery was late.")
    assert valid["is_product_feedback"] is True


def test_data_ingestion_cleaning_dedup_and_logging():
    df = pd.DataFrame({
        "reviewText": [
            "Great battery life and fast shipping!",
            "Great battery life and fast shipping!",  # exact duplicate
            None,                                     # missing text
            "   ",                                    # whitespace only
            "Stopped working after two days.",
        ],
        "summary": ["Awesome", "Awesome", "Empty", "Blank", "Broken"],
        "overall": [5, 5, 1, 3, 1],
        "reviewTime": ["2024-01-10", "2024-01-10", "2024-01-11", "2024-01-12", "2024-02-01"],
        "asin": ["P1", "P1", "P1", "P1", "P2"],
    })

    detected = detect_columns(df)
    assert detected["review_text"] == "reviewText"
    assert detected["review_title"] == "summary"
    assert detected["rating"] == "overall"
    assert detected["date"] == "reviewTime"

    clean_df, report = preprocess_dataset(df)
    assert report.raw_rows == 5
    assert report.missing_text_dropped == 2
    assert report.duplicates_removed == 1
    assert report.clean_rows == 2
    assert len(clean_df) == 2
    assert len(report.operations_log) >= 4
    assert clean_df["review_date"].notna().all()
    assert set(clean_df["ground_truth_sentiment"]) == {"Positive", "Negative"}

