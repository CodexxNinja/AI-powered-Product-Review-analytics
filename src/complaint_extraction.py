"""
Feature 4: Complaint and Topic Extraction Module

Identifies recurring customer complaints and latent themes using:
1. Complaint Taxonomy & Phrase Extraction (counts, % share, sentiment mix, severity priority).
2. Critical Review N-gram Frequency Analysis (unigrams & bigrams).
3. Unsupervised Topic Modeling via TF-IDF + NMF (Non-negative Matrix Factorization).
4. Optional LLM-based structured complaint extraction with deterministic fallback.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import preprocess_pipeline
from utils.config import PROMPTS_DIR
from utils.helpers import get_logger, truncate_text

logger = get_logger(__name__)


COMPLAINT_PATTERNS: dict[str, dict[str, Any]] = {
    "Defective / Stopped Working": {
        "category": "Reliability & Defects",
        "patterns": [
            r"\bstopped\s+working\b", r"\bdefective\b", r"\bdefect\b", r"\bbroke\b",
            r"\bbroken\b", r"\bdied\b", r"\bdead\b", r"\bfailed\b", r"\bfail\b",
            r"\bunresponsive\b", r"\bdoes\s+not\s+work\b", r"\bdid\s+not\s+work\b",
            r"\bdoesn'?t\s+work\b", r"\bnot\s+working\b", r"\buseless\b", r"\bjunk\b",
        ],
    },
    "Battery Drains / Charging Failure": {
        "category": "Battery & Power",
        "patterns": [
            r"\bbattery\s+(?:life\s+)?(?:is\s+)?(?:terrible|awful|bad|poor|weak)\b",
            r"\bbattery\s+drain(?:s|ed|ing)?\b", r"\bdrains?\s+(?:fast|quickly|rapidly)\b",
            r"\bnot\s+charg(?:e|ing)\b", r"\bwon'?t\s+charge\b", r"\bcharger\s+(?:missing|broken|stopped|failed)\b",
            r"\bcharging\s+port\b", r"\bstopped\s+holding\s+charge\b",
        ],
    },
    "Product Overheating": {
        "category": "Thermal & Safety",
        "patterns": [
            r"\boverheat(?:s|ed|ing)?\b", r"\bheats?\s+up\b", r"\bgets?\s+(?:too\s+|very\s+|extremely\s+)?hot\b",
            r"\bmelted\b", r"\bburnt\b", r"\bsmoked\b",
        ],
    },
    "Connectivity / Compatibility Problems": {
        "category": "Connectivity & Compatibility",
        "patterns": [
            r"\bdisconnect(?:s|ed|ing)?\b", r"\bwon'?t\s+(?:pair|connect|recognize)\b",
            r"\bnot\s+recognized\b", r"\b(?:wifi|wi-fi|bluetooth|signal|reception)\s+(?:issue|problem|drop|terrible|poor|bad)\b",
            r"\bconnectivity\s+(?:issue|problem|problems)\b", r"\bincompatible\b", r"\bnot\s+compatible\b",
        ],
    },
    "Poor Packaging / Damaged Arrival": {
        "category": "Packaging & Fulfillment",
        "patterns": [
            r"\bpoor\s+packaging\b", r"\btorn\s+packaging\b", r"\bdamaged\s+(?:package|packaging|box|item)\b",
            r"\barrived\s+(?:broken|damaged|crushed|opened|expired)\b", r"\bcrushed\b",
            r"\bmissing\s+(?:part|parts|cable|charger|piece|item)\b", r"\bleak(?:s|ed|ing)?\b",
        ],
    },
    "Slow / Delayed Delivery": {
        "category": "Delivery & Logistics",
        "patterns": [
            r"\bslow\s+(?:delivery|shipping)\b", r"\blate\s+(?:delivery|shipping|arrival)\b",
            r"\bdelayed\b", r"\barrived\s+late\b", r"\bnever\s+arrived\b", r"\bwrong\s+item\b",
        ],
    },
    "Poor Build / Material Quality": {
        "category": "Build & Material Quality",
        "patterns": [
            r"\bpoor\s+(?:quality|plastic|material|build)\b", r"\bcheap\s+(?:quality|plastic|material)\b",
            r"\bflimsy\b", r"\bsnapped\b", r"\bcracked\b", r"\bpeeling\b", r"\bfaded\b",
            r"\bshrunk\b", r"\bripped\b", r"\bbent\b",
        ],
    },
    "Poor Customer Service / Refund Hassle": {
        "category": "Customer Service",
        "patterns": [
            r"\bworst\s+(?:customer\s+)?(?:service|support)\b", r"\bterrible\s+(?:customer\s+)?(?:service|support)\b",
            r"\bno\s+(?:response|reply|refund)\b", r"\brefund\b", r"\breturned\b", r"\breturning\b",
            r"\bwaste\s+of\s+money\b", r"\brip\s*off\b",
        ],
    },
    "Performance / Speed Lag": {
        "category": "Performance",
        "patterns": [
            r"\bslow\s+(?:speed|transfer|performance)\b", r"\blag(?:s|gy|ging)?\b",
            r"\bfreez(?:e|es|ing)\b", r"\bcorrupted\b", r"\blost\s+(?:all\s+)?(?:data|files)\b",
            r"\bdistorted\b", r"\bstatic\s+noise\b",
        ],
    },
}

_COMPILED_COMPLAINTS = {
    label: {
        "category": info["category"],
        "regexes": [re.compile(p, flags=re.IGNORECASE) for p in info["patterns"]],
    }
    for label, info in COMPLAINT_PATTERNS.items()
}


def extract_complaints_from_dataframe(
    df: pd.DataFrame,
    text_col: str = "full_text",
    sentiment_col: str = "predicted_sentiment",
    n_topics: int = 5,
) -> dict[str, Any]:
    """
    Extract complaint frequencies, severity priorities, critical n-grams,
    and NMF topic clusters from an analyzed review dataframe.
    """
    if df is None or df.empty:
        return {
            "complaint_summary_df": pd.DataFrame(),
            "top_ngrams_df": pd.DataFrame(),
            "topics": [],
            "complaint_records_df": pd.DataFrame(),
            "critical_review_count": 0,
        }

    col = text_col if text_col in df.columns else "review_text"
    sent_col = sentiment_col if sentiment_col in df.columns else (
        "ground_truth_sentiment" if "ground_truth_sentiment" in df.columns else None
    )

    records: list[dict[str, Any]] = []
    total_reviews = len(df)

    for idx, row in df.iterrows():
        text = str(row.get(col, "") or "")
        sent = str(row.get(sent_col, "Unknown")) if sent_col else "Unknown"
        rev_id = row.get("review_id", f"REV-{idx}")
        review_date = row.get("review_date", pd.NaT)

        for label, meta in _COMPILED_COMPLAINTS.items():
            if any(rx.search(text) for rx in meta["regexes"]):
                records.append({
                    "review_id": rev_id,
                    "complaint": label,
                    "category": meta["category"],
                    "sentiment": sent,
                    "review_date": review_date,
                    "excerpt": truncate_text(text, 220),
                })

    records_df = pd.DataFrame(records)
    summary_df = _summarize_complaints(records_df, total_reviews)

    # Filter critical/negative reviews for n-gram & topic modeling
    if sent_col:
        crit_df = df[df[sent_col].isin(["Negative", "Neutral"])].copy()
        if len(crit_df) < 5:
            crit_df = df.copy()
    else:
        crit_df = df.copy()

    crit_texts = crit_df[col].fillna("").astype(str).tolist()
    top_ngrams_df = extract_top_complaint_ngrams(crit_texts, top_n=15)
    topics = discover_nmf_topics(crit_df, text_col=col, sentiment_col=sent_col, n_topics=n_topics)

    return {
        "complaint_summary_df": summary_df,
        "top_ngrams_df": top_ngrams_df,
        "topics": topics,
        "complaint_records_df": records_df,
        "critical_review_count": int(len(crit_df)),
    }


def _summarize_complaints(records_df: pd.DataFrame, total_reviews: int) -> pd.DataFrame:
    """Build complaint frequency, sentiment breakdown, and priority table."""
    if records_df.empty:
        return pd.DataFrame()

    rows = []
    for (complaint, category), grp in records_df.groupby(["complaint", "category"]):
        count = int(len(grp))
        neg_cnt = int((grp["sentiment"] == "Negative").sum())
        neu_cnt = int((grp["sentiment"] == "Neutral").sum())
        pos_cnt = int((grp["sentiment"] == "Positive").sum())
        neg_share = neg_cnt / count if count else 0.0
        pct_of_reviews = (count / total_reviews) * 100 if total_reviews else 0.0

        # Priority heuristic: combines volume with how strongly complaints correlate with negative reviews
        severity_score = round(pct_of_reviews * (0.5 + neg_share), 2)
        if pct_of_reviews >= 8.0 or (count >= 5 and neg_share >= 0.75):
            priority = "High"
        elif pct_of_reviews >= 3.0 or count >= 3:
            priority = "Medium"
        else:
            priority = "Low"

        rows.append({
            "complaint": complaint,
            "category": category,
            "count": count,
            "pct_of_reviews": round(pct_of_reviews, 2),
            "negative_count": neg_cnt,
            "neutral_count": neu_cnt,
            "positive_count": pos_cnt,
            "negative_share_pct": round(neg_share * 100, 1),
            "severity_score": severity_score,
            "priority": priority,
            "sample_evidence": grp["excerpt"].iloc[0],
        })

    return (
        pd.DataFrame(rows)
        .sort_values(["count", "severity_score"], ascending=[False, False])
        .reset_index(drop=True)
    )


def extract_top_complaint_ngrams(texts: list[str], top_n: int = 15) -> pd.DataFrame:
    """Compute top unigrams & bigrams in critical reviews after negation-preserving preprocessing."""
    cleaned = [preprocess_pipeline(t) for t in texts if str(t or "").strip()]
    cleaned = [c for c in cleaned if c.strip()]
    if len(cleaned) < 2:
        return pd.DataFrame()

    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=300, min_df=1)
        mat = vec.fit_transform(cleaned)
        scores = np.asarray(mat.sum(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        top_idx = np.argsort(scores)[::-1][:top_n]
        return pd.DataFrame([
            {"phrase": str(terms[i]), "tfidf_weight": round(float(scores[i]), 3)}
            for i in top_idx
            if scores[i] > 0
        ])
    except Exception:
        return pd.DataFrame()


def discover_nmf_topics(
    df: pd.DataFrame,
    text_col: str,
    sentiment_col: str | None = None,
    n_topics: int = 5,
) -> list[dict[str, Any]]:
    """Run TF-IDF + NMF topic discovery on critical reviews."""
    if df is None or len(df) < 6:
        return []

    raw_texts = df[text_col].fillna("").astype(str).tolist()
    cleaned = [preprocess_pipeline(t) for t in raw_texts]
    valid_indices = [i for i, c in enumerate(cleaned) if len(c.split()) >= 2]
    if len(valid_indices) < 6:
        return []

    valid_cleaned = [cleaned[i] for i in valid_indices]
    k = min(n_topics, max(2, len(valid_cleaned) // 4))

    try:
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=1000,
            min_df=2 if len(valid_cleaned) >= 20 else 1,
            max_df=0.85,
        )
        X = vec.fit_transform(valid_cleaned)
        if X.shape[1] < k:
            return []

        nmf = NMF(n_components=k, random_state=42, max_iter=300)
        W = nmf.fit_transform(X)
        H = nmf.components_
        feature_names = vec.get_feature_names_out()

        dominant_topic = np.argmax(W, axis=1)
        topics_out = []
        for topic_idx in range(k):
            top_term_ids = H[topic_idx].argsort()[::-1][:6]
            keywords = [str(feature_names[tid]) for tid in top_term_ids]
            member_positions = [valid_indices[pos] for pos, t in enumerate(dominant_topic) if t == topic_idx]
            if not member_positions:
                continue

            sub = df.iloc[member_positions]
            neg_cnt = int((sub[sentiment_col] == "Negative").sum()) if sentiment_col and sentiment_col in sub.columns else 0
            sample_txt = truncate_text(str(sub[text_col].iloc[0]), 200)
            topics_out.append({
                "topic_id": f"Topic {topic_idx + 1}",
                "keywords": ", ".join(keywords),
                "review_count": int(len(member_positions)),
                "negative_count": neg_cnt,
                "sample_review": sample_txt,
            })

        return sorted(topics_out, key=lambda x: x["review_count"], reverse=True)
    except Exception as exc:
        logger.warning("Topic modeling skipped due to input sparsity: %s", exc)
        return []


def extract_complaints_llm(
    reviews: list[str],
    llm_client=None,
    max_reviews: int = 35,
) -> dict[str, Any]:
    """
    Optional LLM-based structured complaint extraction over sampled negative reviews.
    Falls back transparently when no external LLM is available.
    """
    sample = [truncate_text(r, 260) for r in reviews[:max_reviews] if str(r).strip()]
    if not sample:
        return {"mode": "No reviews provided", "complaints": [], "raw_response": None}

    if llm_client is None or not llm_client.is_external_available():
        temp_df = pd.DataFrame({"review_text": sample, "predicted_sentiment": ["Negative"] * len(sample)})
        res = extract_complaints_from_dataframe(temp_df, text_col="review_text")
        records = res["complaint_summary_df"].to_dict(orient="records") if not res["complaint_summary_df"].empty else []
        return {
            "mode": "Local Taxonomy Complaint Extraction Fallback",
            "complaints": records,
            "raw_response": None,
        }

    prompt_path = Path(PROMPTS_DIR) / "complaint_prompt.txt"
    template = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else (
        "Identify recurring customer complaints as JSON list from these reviews:\n{reviews_block}"
    )
    reviews_block = "\n".join(f"- [{i + 1}] {txt}" for i, txt in enumerate(sample))
    prompt = template.replace("{reviews_block}", reviews_block)
    resp = llm_client.generate(prompt, temperature=0.1, max_tokens=700)

    if not resp.get("ok"):
        return {
            "mode": f"Local Fallback ({resp.get('error', 'LLM error')})",
            "complaints": [],
            "raw_response": None,
        }

    raw = resp["text"].strip()
    try:
        match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
        parsed = json.loads(match.group(0)) if match else json.loads(raw)
        if isinstance(parsed, list):
            return {
                "mode": f"LLM Structured Extraction ({resp['provider']}:{resp['model']})",
                "complaints": parsed,
                "raw_response": raw,
            }
    except Exception:
        pass

    return {
        "mode": f"LLM Raw Extraction ({resp['provider']}:{resp['model']})",
        "complaints": [],
        "raw_response": raw,
    }

