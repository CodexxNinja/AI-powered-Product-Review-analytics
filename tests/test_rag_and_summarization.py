"""Tests for embeddings, vector store, RAG chatbot grounding, and AI summarization."""

import pandas as pd

from src.aspect_analysis import AspectSentimentAnalyzer
from src.complaint_extraction import extract_complaints_from_dataframe
from src.embeddings import EmbeddingEngine
from src.rag_pipeline import ReviewRAGPipeline, chunk_review_text
from src.sentiment_engine import build_sentiment_summary
from src.summarization import generate_ai_summary
from src.vector_store import VectorStore


def test_chunk_review_text_splits_long_reviews():
    short = "Works great and arrived on time."
    assert chunk_review_text(short, chunk_words=50) == [short]

    long_txt = " ".join(f"word{i}" for i in range(250))
    chunks = chunk_review_text(long_txt, chunk_words=100, overlap_words=20)
    assert len(chunks) >= 3


def test_rag_retrieves_relevant_and_refuses_unrelated():
    df = pd.DataFrame({
        "review_id": ["REV-00001", "REV-00002", "REV-00003", "REV-00004"],
        "full_text": [
            "Battery drains quickly and dies before afternoon.",
            "The battery lasts only two hours, terrible battery life.",
            "Delivery was fast and packaging was sturdy.",
            "Screen display is bright and crisp for watching movies.",
        ],
        "predicted_sentiment": ["Negative", "Negative", "Positive", "Positive"],
        "rating": [1.0, 1.0, 5.0, 5.0],
    })

    embedder = EmbeddingEngine()
    rag = ReviewRAGPipeline(embedder=embedder, vector_store=VectorStore())
    stats = rag.index_dataframe(df)
    assert stats["indexed_reviews"] == 4

    ans_batt = rag.answer_question("Is battery life a major issue?")
    assert ans_batt["has_sufficient_evidence"] is True
    top_ids = [ev["review_id"] for ev in ans_batt["retrieved_evidence"][:2]]
    assert "REV-00001" in top_ids or "REV-00002" in top_ids

    ans_ood = rag.answer_question("What is the capital of France and GDP of Japan?")
    assert ans_ood["has_sufficient_evidence"] is False
    assert "insufficient evidence" in ans_ood["answer"].lower()


def test_grounded_summary_contains_required_sections_and_low_data_notice():
    df = pd.DataFrame({
        "review_id": ["REV-00001", "REV-00002", "REV-00003"],
        "full_text": [
            "Battery drains quickly and product heats up.",
            "Great camera quality and fast delivery!",
            "Packaging was torn on arrival.",
        ],
        "review_text": [
            "Battery drains quickly and product heats up.",
            "Great camera quality and fast delivery!",
            "Packaging was torn on arrival.",
        ],
        "predicted_sentiment": ["Negative", "Positive", "Negative"],
        "rating": [1.0, 5.0, 2.0],
    })
    summary = build_sentiment_summary(df)
    absa = AspectSentimentAnalyzer().analyze_dataframe(df)
    cmps = extract_complaints_from_dataframe(df)

    res = generate_ai_summary(df, summary, absa, cmps)
    md = res["summary_markdown"]
    for heading in [
        "### Overall Summary",
        "### Positive Feedback",
        "### Negative Feedback",
        "### Frequently Mentioned Issues",
        "### Product Strengths",
        "### Suggested Improvements",
        "### Overall Customer Satisfaction",
    ]:
        assert heading in md
    assert "Insufficient Sample Size Notice" in md

