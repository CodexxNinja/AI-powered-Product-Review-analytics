"""
Feature 3: Aspect-Based Sentiment Analysis (ABSA)

Identifies product aspects mentioned in customer reviews and predicts sentiment
for each aspect using clause-level splitting + aspect lexicons + valence scoring,
with optional LLM-powered structured aspect extraction.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.sentiment_engine import LexiconSentimentAnalyzer
from utils.config import PROMPTS_DIR
from utils.helpers import get_logger

logger = get_logger(__name__)


# Canonical 10 product aspects with sub-aspect keywords for granular + rolled-up reporting
ASPECT_TAXONOMY: dict[str, list[tuple[str, str]]] = {
    "Product quality": [
        ("product quality", "Product quality"),
        ("build quality", "Build quality"),
        ("quality", "Product quality"),
        ("material", "Material"),
        ("plastic", "Material"),
        ("craftsmanship", "Craftsmanship"),
        ("defective", "Defect"),
        ("defect", "Defect"),
        ("flimsy", "Build quality"),
        ("sturdy", "Build quality"),
        ("cheaply made", "Build quality"),
    ],
    "Price/value": [
        ("value for money", "Value for money"),
        ("price", "Price"),
        ("value", "Value"),
        ("cost", "Cost"),
        ("money", "Value"),
        ("expensive", "Price"),
        ("overpriced", "Price"),
        ("affordable", "Price"),
        ("cheap", "Price"),
        ("worth", "Value"),
        ("deal", "Deal"),
    ],
    "Battery": [
        ("battery life", "Battery"),
        ("battery", "Battery"),
        ("charge", "Charging"),
        ("charging", "Charging"),
        ("charger", "Charger"),
        ("power bank", "Battery"),
        ("runtime", "Battery"),
        ("drain", "Battery"),
        ("drains", "Battery"),
    ],
    "Design": [
        ("design", "Design"),
        ("appearance", "Appearance"),
        ("look", "Appearance"),
        ("looks", "Appearance"),
        ("style", "Style"),
        ("color", "Color"),
        ("colour", "Color"),
        ("size", "Size/Fit"),
        ("fit", "Size/Fit"),
        ("fits", "Size/Fit"),
        ("weight", "Weight"),
        ("lightweight", "Weight"),
        ("heavy", "Weight"),
        ("ergonomic", "Ergonomics"),
        ("angle", "Design"),
        ("compact", "Design"),
    ],
    "Performance": [
        ("heats up", "Heating"),
        ("overheats", "Heating"),
        ("overheating", "Heating"),
        ("heating", "Heating"),
        ("heat", "Heating"),
        ("camera", "Camera"),
        ("photo", "Camera"),
        ("video", "Camera"),
        ("performance", "Performance"),
        ("speed", "Speed"),
        ("fast", "Speed"),
        ("slow", "Speed"),
        ("lag", "Responsiveness"),
        ("laggy", "Responsiveness"),
        ("audio", "Audio"),
        ("sound", "Audio"),
        ("speaker", "Audio"),
        ("screen", "Display"),
        ("display", "Display"),
        ("touch", "Touch response"),
        ("motor", "Motor"),
        ("suction", "Suction"),
        ("noise", "Noise"),
        ("loud", "Noise"),
        ("quiet", "Noise"),
        ("works", "Functionality"),
        ("working", "Functionality"),
    ],
    "Delivery": [
        ("delivery", "Delivery"),
        ("shipping", "Shipping"),
        ("shipped", "Shipping"),
        ("arrived", "Arrival"),
        ("arrival", "Arrival"),
        ("courier", "Courier"),
        ("on time", "Timeliness"),
        ("delayed", "Delay"),
        ("late", "Delay"),
    ],
    "Customer service": [
        ("customer service", "Customer service"),
        ("customer support", "Customer support"),
        ("support", "Support"),
        ("seller", "Seller"),
        ("refund", "Refund"),
        ("return", "Return"),
        ("replacement", "Replacement"),
        ("warranty", "Warranty"),
        ("response", "Response"),
    ],
    "Durability": [
        ("durability", "Durability"),
        ("durable", "Durability"),
        ("stopped working", "Reliability"),
        ("lasted", "Longevity"),
        ("lasts", "Longevity"),
        ("broke", "Breakage"),
        ("broken", "Breakage"),
        ("snapped", "Breakage"),
        ("cracked", "Damage"),
        ("peeling", "Wear"),
        ("ripped", "Wear"),
        ("died", "Reliability"),
        ("wear", "Wear"),
    ],
    "Connectivity": [
        ("connectivity", "Connectivity"),
        ("bluetooth", "Bluetooth"),
        ("wifi", "Wi-Fi"),
        ("wi-fi", "Wi-Fi"),
        ("signal", "Signal"),
        ("reception", "Signal"),
        ("connection", "Connection"),
        ("disconnects", "Connection"),
        ("pairing", "Pairing"),
        ("pair", "Pairing"),
        ("usb", "Port/Cable"),
        ("port", "Port/Cable"),
        ("cable", "Port/Cable"),
        ("sync", "Sync"),
        ("recognized", "Recognition"),
    ],
    "Packaging": [
        ("packaging", "Packaging"),
        ("package", "Packaging"),
        ("box", "Box"),
        ("wrapped", "Wrapping"),
        ("sealed", "Seal"),
        ("seal", "Seal"),
        ("crushed", "Package condition"),
        ("torn", "Package condition"),
        ("missing", "Missing item"),
    ],
}

# Precompile patterns longest-phrase-first so multi-word phrases win over single tokens
_COMPILED_ASPECT_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = []
for _aspect, _terms in ASPECT_TAXONOMY.items():
    for _phrase, _sub in sorted(_terms, key=lambda x: len(x[0]), reverse=True):
        _pat = re.compile(rf"\b{re.escape(_phrase)}\b", flags=re.IGNORECASE)
        _COMPILED_ASPECT_PATTERNS.append((_aspect, _sub, _pat))

# Aspect-specific sentiment cues beyond general lexicon (e.g., "heats up" / "drains" / "missing")
ASPECT_NEGATIVE_CUES = re.compile(
    r"\b(heats?\s+up|overheats?|overheating|drains?|drained|cracked|broken|broke|snapped|torn|crushed|"
    r"missing|late|delayed|disconnects|unresponsive|peeling|leaks?|leaking|stopped\s+working|"
    r"flimsy|loud|slow|blurry|dim|scratched|loose|corrupted)\b",
    flags=re.IGNORECASE,
)
ASPECT_POSITIVE_CUES = re.compile(
    r"\b(long[\s-]lasting|lasts\s+all\s+day|fast|crisp|clear|seamless|sturdy|durable|pristine|"
    r"on\s+time|early|helpful|responsive|bright|quiet|smooth|comfortable|accurate|sharp)\b",
    flags=re.IGNORECASE,
)


def split_into_clauses(text: str) -> list[str]:
    """Split review into semantic clauses preserving contrastive boundaries."""
    raw = str(text or "").strip()
    if not raw:
        return []
    parts = re.split(
        r"(?:[.!?;,]+|\b(?:but|however|although|though|yet|whereas|while|and)\b)",
        raw,
        flags=re.IGNORECASE,
    )
    return [p.strip() for p in parts if p and p.strip()]


class AspectSentimentAnalyzer:
    """
    Baseline + clause-level Aspect-Based Sentiment Analysis (ABSA) engine.
    Detects mentioned product aspects and evaluates sentiment locally within each clause.
    """

    def __init__(self, lexicon_analyzer: LexiconSentimentAnalyzer | None = None):
        self.lexicon = lexicon_analyzer or LexiconSentimentAnalyzer()

    def _score_clause_sentiment(self, clause: str) -> tuple[str, float]:
        """Compute clause sentiment label and heuristic score."""
        res = self.lexicon.score_text(clause)
        score = float(res["compound_score"])

        # Apply domain-specific physical failure / quality cues
        has_neg_cue = bool(ASPECT_NEGATIVE_CUES.search(clause))
        has_pos_cue = bool(ASPECT_POSITIVE_CUES.search(clause))
        negated = bool(re.search(r"\b(not|no|never|without|hardly|barely)\b", clause.lower()))

        if has_neg_cue and not negated and score > -0.15:
            score = min(score - 0.45, -0.35)
        elif has_pos_cue and not negated and score < 0.15:
            score = max(score + 0.45, 0.35)

        if score >= 0.05:
            return "Positive", round(score, 4)
        if score <= -0.05:
            return "Negative", round(score, 4)
        return "Neutral", round(score, 4)

    def analyze_review(self, text: str) -> list[dict[str, Any]]:
        """
        Extract aspects and their clause-level sentiments for a single review.
        Returns a list of dicts with keys: aspect, sub_aspect, sentiment, score, clause.
        """
        clauses = split_into_clauses(text)
        extracted: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str]] = set()

        for clause in clauses:
            clause_matches: list[tuple[str, str]] = []
            for aspect, sub_aspect, pat in _COMPILED_ASPECT_PATTERNS:
                if pat.search(clause):
                    # Avoid duplicate sub-aspect triggers within the same clause
                    if (aspect, sub_aspect) not in seen_pairs:
                        clause_matches.append((aspect, sub_aspect))
                        seen_pairs.add((aspect, sub_aspect))

            if not clause_matches:
                continue

            sentiment, score = self._score_clause_sentiment(clause)
            for aspect, sub_aspect in clause_matches:
                extracted.append({
                    "aspect": aspect,
                    "sub_aspect": sub_aspect,
                    "sentiment": sentiment,
                    "score": score,
                    "clause": clause,
                })

        return extracted

    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str = "full_text",
    ) -> dict[str, Any]:
        """
        Run ABSA across all reviews in a dataframe and compute aspect statistics,
        most appreciated aspects, most criticized aspects, and mention-level records.
        """
        if df is None or df.empty:
            return {
                "mentions_df": pd.DataFrame(),
                "aspect_summary_df": pd.DataFrame(),
                "sub_aspect_summary_df": pd.DataFrame(),
                "top_appreciated": [],
                "top_criticized": [],
                "reviews_with_aspects": 0,
            }

        col = text_col if text_col in df.columns else "review_text"
        mention_rows: list[dict[str, Any]] = []
        reviews_with_aspects = 0

        for idx, row in df.iterrows():
            rev_id = row.get("review_id", f"REV-{idx}")
            text = str(row.get(col, "") or "")
            items = self.analyze_review(text)
            if items:
                reviews_with_aspects += 1
            for item in items:
                mention_rows.append({
                    "review_id": rev_id,
                    "aspect": item["aspect"],
                    "sub_aspect": item["sub_aspect"],
                    "aspect_sentiment": item["sentiment"],
                    "clause_score": item["score"],
                    "clause": item["clause"],
                    "review_excerpt": text[:200],
                })

        mentions_df = pd.DataFrame(mention_rows)
        if mentions_df.empty:
            return {
                "mentions_df": mentions_df,
                "aspect_summary_df": pd.DataFrame(),
                "sub_aspect_summary_df": pd.DataFrame(),
                "top_appreciated": [],
                "top_criticized": [],
                "reviews_with_aspects": 0,
            }

        aspect_summary_df = self._aggregate_mentions(mentions_df, group_col="aspect")
        sub_aspect_summary_df = self._aggregate_mentions(mentions_df, group_col="sub_aspect")

        top_appreciated = (
            aspect_summary_df[aspect_summary_df["positive_count"] > 0]
            .sort_values(["positive_count", "positive_pct"], ascending=[False, False])
            .head(5)
            .to_dict(orient="records")
        )
        top_criticized = (
            aspect_summary_df[aspect_summary_df["negative_count"] > 0]
            .sort_values(["negative_count", "negative_pct"], ascending=[False, False])
            .head(5)
            .to_dict(orient="records")
        )

        return {
            "mentions_df": mentions_df,
            "aspect_summary_df": aspect_summary_df,
            "sub_aspect_summary_df": sub_aspect_summary_df,
            "top_appreciated": top_appreciated,
            "top_criticized": top_criticized,
            "reviews_with_aspects": reviews_with_aspects,
        }

    @staticmethod
    def _aggregate_mentions(mentions_df: pd.DataFrame, group_col: str) -> pd.DataFrame:
        grouped = (
            mentions_df.groupby([group_col, "aspect_sentiment"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        for col in ("Positive", "Negative", "Neutral"):
            if col not in grouped.columns:
                grouped[col] = 0

        grouped = grouped.rename(columns={
            "Positive": "positive_count",
            "Negative": "negative_count",
            "Neutral": "neutral_count",
        })
        grouped["total_mentions"] = (
            grouped["positive_count"] + grouped["negative_count"] + grouped["neutral_count"]
        )
        grouped["positive_pct"] = (
            (grouped["positive_count"] / grouped["total_mentions"]) * 100
        ).round(1)
        grouped["negative_pct"] = (
            (grouped["negative_count"] / grouped["total_mentions"]) * 100
        ).round(1)
        grouped["net_sentiment_score"] = (
            (grouped["positive_count"] - grouped["negative_count"]) / grouped["total_mentions"]
        ).round(3)

        return grouped.sort_values("total_mentions", ascending=False).reset_index(drop=True)


def extract_aspects_llm(text: str, llm_client=None) -> dict[str, Any]:
    """
    Optional LLM-powered Aspect-Based Sentiment Extraction.
    Falls back cleanly to `AspectSentimentAnalyzer` when no external LLM is configured.
    """
    baseline = AspectSentimentAnalyzer()
    fallback_items = baseline.analyze_review(text)

    if llm_client is None or not llm_client.is_external_available():
        return {
            "mode": "Local Clause-Based ABSA Fallback",
            "aspects": fallback_items,
            "raw_response": None,
        }

    prompt_path = Path(PROMPTS_DIR) / "aspect_prompt.txt"
    template = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else (
        "Extract product aspects and sentiment (Positive, Negative, Neutral) as JSON from:\n{review_text}"
    )
    prompt = template.replace("{review_text}", text)
    resp = llm_client.generate(prompt, temperature=0.1, max_tokens=500)

    if not resp.get("ok"):
        return {
            "mode": f"Local Clause-Based ABSA Fallback ({resp.get('error', 'LLM error')})",
            "aspects": fallback_items,
            "raw_response": None,
        }

    raw_text = resp["text"].strip()
    try:
        json_match = re.search(r"\[.*\]|\{.*\}", raw_text, flags=re.DOTALL)
        parsed = json.loads(json_match.group(0)) if json_match else json.loads(raw_text)
        if isinstance(parsed, dict) and "aspects" in parsed:
            parsed = parsed["aspects"]
        if isinstance(parsed, list):
            normalized = []
            for item in parsed:
                if isinstance(item, dict) and "aspect" in item and "sentiment" in item:
                    normalized.append({
                        "aspect": str(item["aspect"]),
                        "sub_aspect": str(item.get("sub_aspect", item["aspect"])),
                        "sentiment": str(item["sentiment"]),
                        "score": None,
                        "clause": str(item.get("evidence", "")),
                    })
            if normalized:
                return {
                    "mode": f"LLM ABSA ({resp['provider']}:{resp['model']})",
                    "aspects": normalized,
                    "raw_response": raw_text,
                }
    except Exception:
        pass

    return {
        "mode": "Local Clause-Based ABSA Fallback (Unparseable LLM JSON)",
        "aspects": fallback_items,
        "raw_response": raw_text,
    }

