"""
Feature 5: Generative AI Review Summarization Module

Generates structured 7-section executive insights strictly grounded in verified
dataset statistics, aspect-based sentiment signals, complaint counts, and
representative verbatim review excerpts using modular versioned prompt templates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.llm_client import LLMClient
from utils.config import PROMPTS_DIR
from utils.helpers import get_logger, truncate_text

logger = get_logger(__name__)


SUMMARY_PROMPT_REGISTRY: dict[str, dict[str, str]] = {
    "v3_evidence (Recommended)": {
        "file": "summary_prompt_v3_evidence.txt",
        "strategy": "Evidence-Grounded",
        "description": "Strict grounding, frequency vs isolated-issue distinction, verbatim REV-ID citations, and insufficient-data guardrail.",
    },
    "v2_structured": {
        "file": "summary_prompt_v2_structured.txt",
        "strategy": "Structured",
        "description": "Enforces the 7 structured markdown sections with grounded context.",
    },
    "v1_basic": {
        "file": "summary_prompt_v1_basic.txt",
        "strategy": "Basic Instruction",
        "description": "Minimal baseline instruction prompt (useful for prompt experiment comparison).",
    },
    "role_strategist": {
        "file": "summary_prompt_role.txt",
        "strategy": "Role-Based",
        "description": "Adopts Senior Product QA & Voice-of-Customer Strategist persona.",
    },
    "few_shot_cited": {
        "file": "summary_prompt_fewshot.txt",
        "strategy": "Few-Shot",
        "description": "Demonstrates citation formatting and frequency framing via an inline example.",
    },
}


def load_prompt_template(prompt_key: str = "v3_evidence (Recommended)") -> tuple[str, dict[str, str]]:
    """Load prompt template text and metadata from `prompts/`."""
    meta = SUMMARY_PROMPT_REGISTRY.get(prompt_key) or next(iter(SUMMARY_PROMPT_REGISTRY.values()))
    path = Path(PROMPTS_DIR) / meta["file"]
    if path.exists():
        return path.read_text(encoding="utf-8"), meta
    return "Summarize these product reviews strictly from data:\n{metrics_context}\n{reviews_context}", meta


def build_summary_context(
    df: pd.DataFrame,
    sentiment_summary: dict[str, Any],
    aspect_results: dict[str, Any] | None = None,
    complaint_results: dict[str, Any] | None = None,
    max_samples_per_sentiment: int = 6,
) -> dict[str, str]:
    """Assemble strictly grounded statistical and verbatim review context strings."""
    total = int(sentiment_summary.get("total_reviews", len(df)))
    pos_cnt = int(sentiment_summary.get("positive_count", 0))
    neg_cnt = int(sentiment_summary.get("negative_count", 0))
    neu_cnt = int(sentiment_summary.get("neutral_count", 0))
    pos_pct = sentiment_summary.get("positive_pct", 0.0)
    neg_pct = sentiment_summary.get("negative_pct", 0.0)
    neu_pct = sentiment_summary.get("neutral_pct", 0.0)

    avg_rating = (
        round(float(df["rating"].mean()), 2)
        if "rating" in df.columns and df["rating"].notna().any()
        else "N/A"
    )
    metrics_context = (
        f"- Total Analyzed Reviews: {total}\n"
        f"- Average Star Rating: {avg_rating}\n"
        f"- Positive: {pos_cnt} ({pos_pct}%)\n"
        f"- Negative: {neg_cnt} ({neg_pct}%)\n"
        f"- Neutral: {neu_cnt} ({neu_pct}%)"
    )

    signals_lines = []
    if aspect_results and not aspect_results.get("aspect_summary_df", pd.DataFrame()).empty:
        asp_df = aspect_results["aspect_summary_df"]
        signals_lines.append("Top Aspect Mentions:")
        for _, r in asp_df.head(8).iterrows():
            signals_lines.append(
                f"  * {r['aspect']}: {int(r['total_mentions'])} mentions "
                f"(+{int(r['positive_count'])} / -{int(r['negative_count'])} / ~{int(r['neutral_count'])}, "
                f"Positive {r['positive_pct']}%)"
            )

    if complaint_results and not complaint_results.get("complaint_summary_df", pd.DataFrame()).empty:
        cmp_df = complaint_results["complaint_summary_df"]
        signals_lines.append("\nRecurring Complaints:")
        for _, r in cmp_df.head(8).iterrows():
            signals_lines.append(
                f"  * {r['complaint']} [{r['priority']} Priority]: {int(r['count'])} reviews "
                f"({r['pct_of_reviews']}% of total)"
            )

    signals_context = "\n".join(signals_lines) if signals_lines else "No strong aspect or complaint patterns detected."

    text_col = "full_text" if "full_text" in df.columns else "review_text"
    sent_col = "predicted_sentiment" if "predicted_sentiment" in df.columns else None
    sample_lines = []
    if sent_col:
        for label in ("Positive", "Negative", "Neutral"):
            sub = df[df[sent_col] == label].head(max_samples_per_sentiment)
            for idx, row in sub.iterrows():
                rev_id = row.get("review_id", f"REV-{idx}")
                sample_lines.append(f"[{rev_id}] ({label}) {truncate_text(row.get(text_col, ''), 220)}")
    else:
        for idx, row in df.head(max_samples_per_sentiment * 2).iterrows():
            rev_id = row.get("review_id", f"REV-{idx}")
            sample_lines.append(f"[{rev_id}] {truncate_text(row.get(text_col, ''), 220)}")

    reviews_context = "\n".join(sample_lines) if sample_lines else "No review text available."
    return {
        "metrics_context": metrics_context,
        "signals_context": signals_context,
        "reviews_context": reviews_context,
    }


def render_prompt(template: str, ctx: dict[str, str]) -> str:
    """Substitute context variables into a prompt template safely."""
    return (
        template
        .replace("{metrics_context}", ctx["metrics_context"])
        .replace("{signals_context}", ctx["signals_context"])
        .replace("{reviews_context}", ctx["reviews_context"])
    )


def generate_ai_summary(
    df: pd.DataFrame,
    sentiment_summary: dict[str, Any],
    aspect_results: dict[str, Any] | None = None,
    complaint_results: dict[str, Any] | None = None,
    prompt_key: str = "v3_evidence (Recommended)",
    custom_prompt_template: str | None = None,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    """
    Generate structured 7-section review insights from the analyzed dataset.
    Uses external LLM when configured, or falls back cleanly to a strictly grounded
    deterministic extractive synthesizer clearly labeled as local fallback.
    """
    if df is None or df.empty:
        return {
            "summary_markdown": "Insufficient review data: uploaded dataset is empty.",
            "prompt_key": prompt_key,
            "prompt_text": "",
            "mode": "Empty Dataset",
            "model_used": "None",
            "latency_sec": 0.0,
            "is_fallback": True,
            "source_context": "",
        }

    template, meta = load_prompt_template(prompt_key)
    if custom_prompt_template:
        template = custom_prompt_template

    ctx = build_summary_context(df, sentiment_summary, aspect_results, complaint_results)
    rendered_prompt = render_prompt(template, ctx)
    source_context = f"{ctx['metrics_context']}\n\n{ctx['signals_context']}\n\n{ctx['reviews_context']}"

    client = llm_client or LLMClient()
    if client.is_external_available():
        resp = client.generate(rendered_prompt, temperature=0.2, max_tokens=1100)
        if resp.get("ok") and resp.get("text"):
            return {
                "summary_markdown": resp["text"],
                "prompt_key": prompt_key,
                "prompt_strategy": meta["strategy"],
                "prompt_text": rendered_prompt,
                "mode": f"External LLM ({resp['provider']})",
                "model_used": resp["model"],
                "latency_sec": resp["latency_sec"],
                "is_fallback": False,
                "source_context": source_context,
            }

    fallback_md = _build_extractive_summary(
        df=df,
        sentiment_summary=sentiment_summary,
        aspect_results=aspect_results,
        complaint_results=complaint_results,
        strategy=meta["strategy"],
    )
    return {
        "summary_markdown": fallback_md,
        "prompt_key": prompt_key,
        "prompt_strategy": meta["strategy"],
        "prompt_text": rendered_prompt,
        "mode": "Local Extractive NLP Fallback (No External LLM Key)",
        "model_used": "local-extractive-nlp-fallback",
        "latency_sec": 0.01,
        "is_fallback": True,
        "source_context": source_context,
    }


def _build_extractive_summary(
    df: pd.DataFrame,
    sentiment_summary: dict[str, Any],
    aspect_results: dict[str, Any] | None,
    complaint_results: dict[str, Any] | None,
    strategy: str = "Evidence-Grounded",
) -> str:
    """
    Build a deterministic 7-section summary strictly from observed dataset metrics,
    aspect counts, complaint frequencies, and verbatim review quotes.
    """
    total = int(sentiment_summary.get("total_reviews", len(df)))
    pos_pct = sentiment_summary.get("positive_pct", 0.0)
    neg_pct = sentiment_summary.get("negative_pct", 0.0)
    neu_pct = sentiment_summary.get("neutral_pct", 0.0)
    avg_rating = (
        f"{df['rating'].mean():.2f} / 5.0"
        if "rating" in df.columns and df["rating"].notna().any()
        else "Not provided in dataset"
    )
    text_col = "full_text" if "full_text" in df.columns else "review_text"
    sent_col = "predicted_sentiment" if "predicted_sentiment" in df.columns else None

    low_data_notice = ""
    if total < 5:
        low_data_notice = (
            f"> **Insufficient Sample Size Notice:** Only **{total} reviews** are present; "
            f"observations below reflect very limited evidence and may not represent broader customer consensus.\n\n"
        )

    # Evidence excerpts
    pos_quotes, neg_quotes = [], []
    if sent_col:
        for idx, r in df[df[sent_col] == "Positive"].head(3).iterrows():
            pos_quotes.append(f"[{r.get('review_id', idx)}] \"{truncate_text(r.get(text_col, ''), 180)}\"")
        for idx, r in df[df[sent_col] == "Negative"].head(3).iterrows():
            neg_quotes.append(f"[{r.get('review_id', idx)}] \"{truncate_text(r.get(text_col, ''), 180)}\"")

    asp_df = aspect_results.get("aspect_summary_df", pd.DataFrame()) if aspect_results else pd.DataFrame()
    cmp_df = complaint_results.get("complaint_summary_df", pd.DataFrame()) if complaint_results else pd.DataFrame()

    top_appreciated = aspect_results.get("top_appreciated", []) if aspect_results else []
    top_criticized = aspect_results.get("top_criticized", []) if aspect_results else []

    pos_lines = [
        f"- **{item['aspect']}** received **{int(item['positive_count'])}** positive mentions "
        f"({item['positive_pct']}% positive out of {int(item['total_mentions'])} total mentions)."
        for item in top_appreciated[:4]
    ]
    if pos_quotes:
        pos_lines.append(f"- Supporting customer evidence: {'; '.join(pos_quotes[:2])}.")
    if not pos_lines:
        pos_lines.append("- Limited positive aspect mentions were explicitly isolated in the uploaded sample.")

    neg_lines = [
        f"- **{item['aspect']}** received **{int(item['negative_count'])}** negative mentions "
        f"({item['negative_pct']}% negative out of {int(item['total_mentions'])} total mentions)."
        for item in top_criticized[:4]
    ]
    if neg_quotes:
        neg_lines.append(f"- Supporting customer evidence: {'; '.join(neg_quotes[:2])}.")
    if not neg_lines:
        neg_lines.append("- No major negative aspect patterns were detected in the uploaded sample.")

    # Separate recurring vs isolated complaints
    issue_lines = []
    improvement_lines = []
    if not cmp_df.empty:
        recurring = cmp_df[cmp_df["count"] >= 2]
        isolated = cmp_df[cmp_df["count"] == 1]
        for _, r in recurring.head(5).iterrows():
            issue_lines.append(
                f"- **Recurring — {r['complaint']}**: {int(r['count'])} reviews ({r['pct_of_reviews']}%), "
                f"Priority: **{r['priority']}** (Example: *\"{truncate_text(r['sample_evidence'], 120)}\"*)."
            )
            improvement_lines.append(
                f"- Address **{r['complaint'].lower()}** ({int(r['count'])} reported occurrences; {r['priority']} priority)."
            )
        if not isolated.empty:
            iso_names = ", ".join(isolated["complaint"].head(3).tolist())
            issue_lines.append(
                f"- **Isolated (single-review) reports**: {iso_names} (only 1 occurrence each; monitor before prioritizing)."
            )
    if not issue_lines:
        issue_lines.append("- Insufficient recurring complaint volume to isolate systematic defects.")
    if not improvement_lines:
        improvement_lines.append("- Collect additional detailed negative feedback before committing to product changes.")

    strength_lines = [
        f"- **{item['aspect']}** (Net sentiment: {item['net_sentiment_score']:+.2f}, {int(item['positive_count'])} positive mentions)"
        for item in top_appreciated[:4]
    ]
    if not strength_lines:
        strength_lines.append(f"- Overall positive sentiment share stands at **{pos_pct}%** across {total} reviews.")

    if pos_pct >= 70:
        satisfaction_verdict = f"High overall customer satisfaction ({pos_pct}% Positive, Average Rating: {avg_rating})."
    elif pos_pct >= 45:
        satisfaction_verdict = (
            f"Moderate / mixed customer satisfaction ({pos_pct}% Positive vs {neg_pct}% Negative, "
            f"Average Rating: {avg_rating}); targeted fixes on top complaints can substantially lift sentiment."
        )
    else:
        satisfaction_verdict = (
            f"Low customer satisfaction ({neg_pct}% Negative vs {pos_pct}% Positive, "
            f"Average Rating: {avg_rating}); urgent remediation of recurring complaints is warranted."
        )

    header_note = (
        f"> *[Local Extractive NLP Fallback — {strategy} Template | No External LLM Key Configured. "
        f"All counts and quotes below come directly from the analyzed dataset.]*\n\n"
    )

    return (
        f"{header_note}{low_data_notice}"
        f"### Overall Summary\n"
        f"Analyzed **{total:,} customer reviews** (Average rating: **{avg_rating}**). "
        f"Predicted sentiment distribution is **{pos_pct}% Positive**, **{neg_pct}% Negative**, "
        f"and **{neu_pct}% Neutral**.\n\n"
        f"### Positive Feedback\n" + "\n".join(pos_lines) + "\n\n"
        f"### Negative Feedback\n" + "\n".join(neg_lines) + "\n\n"
        f"### Frequently Mentioned Issues\n" + "\n".join(issue_lines) + "\n\n"
        f"### Product Strengths\n" + "\n".join(strength_lines) + "\n\n"
        f"### Suggested Improvements\n" + "\n".join(improvement_lines) + "\n\n"
        f"### Overall Customer Satisfaction\n"
        f"{satisfaction_verdict}"
    )

