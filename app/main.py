"""
FastAPI Application & REST Backend for the
AI-Powered Product Review Analytics & Intelligent Insights System.

Serves the HTML5 / CSS3 / Vanilla JS 8-tab Analytics Dashboard along with
REST endpoints for ingestion, multi-model sentiment, ABSA, complaint & topic
extraction, GenAI summarization, RAG review Q&A, model evaluation, and prompt
engineering experiments.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Ensure project root is importable when invoked as `python app/main.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.session_store import AnalyticsWorkspaceState, WorkspaceStore, sanitize_records
from src.aspect_analysis import AspectSentimentAnalyzer, extract_aspects_llm
from src.complaint_extraction import extract_complaints_from_dataframe, extract_complaints_llm
from src.data_ingestion import detect_columns, load_csv_source, preprocess_dataset
from src.embeddings import EmbeddingEngine
from src.evaluation import evaluate_sentiment_models
from src.genai_evaluation import (
    EVALUATION_RUBRIC,
    evaluate_genai_heuristic,
    evaluate_with_llm_judge,
    load_genai_evaluation_history,
    log_genai_evaluation,
)
from src.llm_client import LLMClient
from src.prediction import SentimentPredictor
from src.prompt_experiments import load_prompt_experiment_history, run_prompt_experiment
from src.rag_pipeline import ReviewRAGPipeline
from src.sentiment_engine import (
    LexiconSentimentAnalyzer,
    TransformerSentimentAnalyzer,
    analyze_dataframe_sentiment,
    analyze_single_review_multi_model,
    compute_sentiment_trends,
)
from src.summarization import SUMMARY_PROMPT_REGISTRY, generate_ai_summary
from utils.config import LLMConfig, REPORTS_DIR, SAMPLE_DATASETS
from utils.helpers import get_logger, sanitize_filename

logger = get_logger(__name__)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
TEMPLATES_DIR = APP_DIR / "templates"

app = FastAPI(
    title="AI-Powered Product Review Analytics & Intelligent Insights API",
    description="Multi-domain NLP, ABSA, Complaint/Topic Extraction, GenAI Summarization, RAG Q&A, and Model Evaluation API",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ---------------------------------------------------------------------------
# Shared Lazy-Loaded Models & Workspace Store
# ---------------------------------------------------------------------------
workspace_store = WorkspaceStore()

try:
    predictor: SentimentPredictor | None = SentimentPredictor()
except Exception as exc:
    logger.warning("Could not initialize SentimentPredictor: %s", exc)
    predictor = None

lexicon_analyzer = LexiconSentimentAnalyzer()
_embedder_cache: EmbeddingEngine | None = None
_transformer_cache: TransformerSentimentAnalyzer | None = None


def get_embedder() -> EmbeddingEngine:
    global _embedder_cache
    if _embedder_cache is None:
        _embedder_cache = EmbeddingEngine()
    return _embedder_cache


def get_transformer_analyzer() -> TransformerSentimentAnalyzer:
    global _transformer_cache
    if _transformer_cache is None:
        _transformer_cache = TransformerSentimentAnalyzer(embedder=get_embedder())
    return _transformer_cache


def build_llm_client(
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> LLMClient:
    cfg = LLMConfig.from_env(
        override_provider=provider,
        override_api_key=api_key,
        override_model=model,
    )
    return LLMClient(cfg)


def _load_source_df(
    sample_key: str | None,
    upload_bytes: bytes | None,
    max_rows: int = 500,
) -> tuple[pd.DataFrame, str]:
    if upload_bytes is not None:
        df = load_csv_source(upload_bytes, max_rows=max_rows)
        return df, "Uploaded CSV"

    if sample_key and sample_key in SAMPLE_DATASETS:
        path = Path(SAMPLE_DATASETS[sample_key])
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Sample dataset not found: {path.name}")
        return load_csv_source(path, max_rows=max_rows), sample_key

    # Fallback to first available sample dataset
    for label, path in SAMPLE_DATASETS.items():
        if Path(path).exists():
            return load_csv_source(path, max_rows=max_rows), label
    raise HTTPException(status_code=404, detail="No dataset provided and no sample CSV found.")


def _require_analyzed_state(session_id: str = "default") -> AnalyticsWorkspaceState:
    state = workspace_store.get(session_id)
    if state.analyzed_df is None or state.analyzed_df.empty:
        raise HTTPException(
            status_code=400,
            detail="No analyzed dataset is active yet. Please load or upload a dataset first.",
        )
    return state


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------
class ReviewRequest(BaseModel):
    text: str
    include_transformer: bool = False


class SingleABSARequest(BaseModel):
    text: str
    use_llm: bool = False
    llm_provider: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None


class LLMOptionsRequest(BaseModel):
    session_id: str = "default"
    llm_provider: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None


class SummarizeRequest(LLMOptionsRequest):
    prompt_key: str = "v3_evidence (Recommended)"


class RAGAskRequest(LLMOptionsRequest):
    question: str
    top_k: int = 6


class ModelEvalRequest(BaseModel):
    session_id: str = "default"
    include_transformer: bool = True


class PromptExperimentRequest(LLMOptionsRequest):
    prompt_keys: list[str] | None = None
    notes: str = ""


class ManualEvalRequest(BaseModel):
    session_id: str = "default"
    task_type: str = "AI Insights Summary"
    prompt_version: str = "v3_evidence (Recommended)"
    model_used: str = "local-extractive-nlp-fallback"
    relevance: int = 4
    factual_consistency: int = 4
    evidence_coverage: int = 4
    notes: str = ""


# ---------------------------------------------------------------------------
# Web UI & Health Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def get_web_interface():
    index_path = TEMPLATES_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="Frontend template index.html not found.")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health_check():
    llm = build_llm_client()
    return {
        "status": "ok" if predictor is not None else "degraded",
        "model_loaded": predictor is not None,
        "model_path": predictor.model_path if predictor else None,
        "uses_raw_text_features": predictor.uses_raw_text_features if predictor else None,
        "lexicon_backend": lexicon_analyzer.backend_name,
        "llm_provider": llm.active_provider(),
        "llm_model": llm.active_model_label(),
        "llm_external_available": llm.is_external_available(),
    }


# ---------------------------------------------------------------------------
# Preserved Single & Batch Inference Routes
# ---------------------------------------------------------------------------
@app.post("/api/predict/single")
async def predict_single_review(request: ReviewRequest):
    if predictor is None:
        raise HTTPException(status_code=500, detail="Sentiment model is not trained or loaded properly.")
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")

    if request.include_transformer:
        multi = analyze_single_review_multi_model(
            request.text,
            predictor=predictor,
            lexicon=lexicon_analyzer,
            transformer_analyzer=get_transformer_analyzer(),
        )
        base = dict(multi["ml_tfidf_logreg"])
        base["lexicon_baseline"] = multi["lexicon_baseline"]
        base["transformer"] = multi["transformer"]
        return base

    result = predictor.predict_single(request.text)
    result["lexicon_baseline"] = lexicon_analyzer.score_text(request.text)
    return result


@app.post("/api/predict/batch")
async def predict_batch_reviews(
    file: UploadFile = File(...),
    text_column: str | None = Form(default=None),
):
    if predictor is None:
        raise HTTPException(status_code=500, detail="Sentiment model is not trained or loaded properly.")

    safe_name = sanitize_filename(file.filename or "upload.csv")
    if not safe_name.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a CSV file.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        if df.empty:
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

        processed_df, text_col = predictor.predict_batch(df, text_column=text_column or None)
        counts = processed_df["predicted_sentiment"].value_counts().to_dict()
        summary = {
            "total_reviews": int(len(processed_df)),
            "positive_count": int(counts.get("Positive", 0)),
            "negative_count": int(counts.get("Negative", 0)),
            "neutral_count": int(counts.get("Neutral", 0)),
            "detected_text_column": text_col,
        }

        output_filename = f"analyzed_{safe_name}"
        os.makedirs("outputs", exist_ok=True)
        processed_df.to_csv(os.path.join("outputs", output_filename), index=False)

        sample_df = (
            processed_df[[text_col, "predicted_sentiment", "predicted_class_probability"]]
            .head(50)
            .rename(columns={"predicted_class_probability": "confidence"})
            .copy()
        )
        sample_df[text_col] = sample_df[text_col].fillna("").astype(str)
        sample_df["predicted_sentiment"] = sample_df["predicted_sentiment"].fillna("Neutral").astype(str)
        sample_df["confidence"] = pd.to_numeric(sample_df["confidence"], errors="coerce").fillna(0.0)
        sample_rows = sanitize_records(sample_df)

        return {
            "summary": summary,
            "results": sample_rows,
            "download_filename": output_filename,
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error processing CSV file: {str(exc)}")


@app.get("/api/download/{filename}")
async def download_file(filename: str):
    safe_name = sanitize_filename(filename, default_name="")
    if not safe_name or safe_name != filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    file_path = os.path.join("outputs", safe_name)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Requested file not found.")
    return FileResponse(file_path, media_type="text/csv", filename=safe_name)


# ---------------------------------------------------------------------------
# Upgraded Analytics Dashboard REST Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/datasets/samples")
async def list_sample_datasets():
    samples = [
        {"key": k, "filename": Path(v).name}
        for k, v in SAMPLE_DATASETS.items()
        if Path(v).exists()
    ]
    return {
        "samples": samples,
        "prompt_templates": [
            {"key": k, **v} for k, v in SUMMARY_PROMPT_REGISTRY.items()
        ],
        "rubric": EVALUATION_RUBRIC,
    }


@app.post("/api/dataset/inspect")
async def inspect_dataset_schema(
    file: UploadFile | None = File(default=None),
    sample_key: str | None = Form(default=None),
    max_rows: int = Form(default=500),
):
    raw_bytes = None
    source_name = sample_key or ""
    if file is not None and file.filename:
        safe_name = sanitize_filename(file.filename)
        if not safe_name.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")
        raw_bytes = await file.read()
        source_name = safe_name

    try:
        df, resolved_name = _load_source_df(sample_key, raw_bytes, max_rows=max(10, min(max_rows, 5000)))
        if df.empty:
            raise HTTPException(status_code=400, detail="Dataset contains zero rows.")
        detected = detect_columns(df)
        return {
            "source_name": source_name if raw_bytes is not None else resolved_name,
            "row_count": int(len(df)),
            "columns": [str(c) for c in df.columns],
            "detected_mapping": detected,
            "preview": sanitize_records(df, max_rows=10),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not inspect dataset: {exc}")


@app.post("/api/dataset/analyze")
async def analyze_full_dataset(
    file: UploadFile | None = File(default=None),
    sample_key: str | None = Form(default=None),
    session_id: str = Form(default="default"),
    max_rows: int = Form(default=500),
    column_mapping_json: str | None = Form(default=None),
    drop_duplicates: bool = Form(default=True),
    include_transformer: bool = Form(default=False),
):
    if predictor is None:
        raise HTTPException(status_code=500, detail="Sentiment model is not loaded.")

    raw_bytes = None
    source_name = sample_key or ""
    if file is not None and file.filename:
        safe_name = sanitize_filename(file.filename)
        if not safe_name.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")
        raw_bytes = await file.read()
        source_name = safe_name

    try:
        raw_df, resolved_name = _load_source_df(sample_key, raw_bytes, max_rows=max(10, min(max_rows, 5000)))
        col_mapping = json.loads(column_mapping_json) if column_mapping_json else None

        clean_df, ingestion_report = preprocess_dataset(
            raw_df,
            column_mapping=col_mapping,
            drop_duplicates=drop_duplicates,
            derive_sentiment_from_rating=True,
        )
        tr_analyzer = get_transformer_analyzer() if include_transformer else None
        analyzed_df, sent_summary = analyze_dataframe_sentiment(
            clean_df,
            predictor=predictor,
            include_lexicon=True,
            include_transformer=include_transformer,
            transformer_analyzer=tr_analyzer,
        )

        absa_engine = AspectSentimentAnalyzer()
        aspect_results = absa_engine.analyze_dataframe(analyzed_df)
        complaint_results = extract_complaints_from_dataframe(analyzed_df)
        trend_df = compute_sentiment_trends(analyzed_df, freq="M")

        state = AnalyticsWorkspaceState(
            source_name=source_name if raw_bytes is not None else resolved_name,
            raw_df=raw_df,
            analyzed_df=analyzed_df,
            ingestion_report=ingestion_report,
            sentiment_summary=sent_summary,
            aspect_results=aspect_results,
            complaint_results=complaint_results,
        )
        workspace_store.set(session_id, state)

        # Save downloadable analyzed CSV
        os.makedirs("outputs", exist_ok=True)
        download_name = sanitize_filename(f"analyzed_{session_id}.csv")
        analyzed_df.to_csv(os.path.join("outputs", download_name), index=False)

        rating_cross = []
        if "rating" in analyzed_df.columns and analyzed_df["rating"].notna().any():
            sub_r = analyzed_df.dropna(subset=["rating"]).copy()
            sub_r["star_bucket"] = sub_r["rating"].round(0).astype(int).astype(str) + " ★"
            grp = sub_r.groupby(["star_bucket", "predicted_sentiment"]).size().unstack(fill_value=0).reset_index()
            for cls in ("Positive", "Neutral", "Negative"):
                if cls not in grp.columns:
                    grp[cls] = 0
            rating_cross = sanitize_records(grp)

        complaint_trends = []
        cmp_rec = complaint_results.get("complaint_records_df", pd.DataFrame())
        if not cmp_rec.empty and "review_date" in cmp_rec.columns and cmp_rec["review_date"].notna().any():
            dated_c = cmp_rec.dropna(subset=["review_date"]).copy()
            dated_c["period"] = dated_c["review_date"].dt.to_period("M").dt.to_timestamp()
            ct = dated_c.groupby(["period", "complaint"]).size().reset_index(name="count")
            complaint_trends = sanitize_records(ct)

        preview_cols = [
            c
            for c in [
                "review_id", "product_name", "category", "rating", "review_date",
                "predicted_sentiment", "predicted_class_probability",
                "vader_sentiment", "vader_compound_score", "transformer_sentiment",
                "ground_truth_sentiment", "review_text",
            ]
            if c in analyzed_df.columns
        ]

        return {
            "session_id": session_id,
            "source_name": state.source_name,
            "download_filename": download_name,
            "ingestion": {
                "raw_rows": ingestion_report.raw_rows,
                "raw_columns": ingestion_report.raw_columns,
                "clean_rows": ingestion_report.clean_rows,
                "missing_text_dropped": ingestion_report.missing_text_dropped,
                "duplicates_removed": ingestion_report.duplicates_removed,
                "column_mapping": ingestion_report.column_mapping,
                "operations_log": ingestion_report.operations_log,
                "dataset_stats": ingestion_report.dataset_stats,
            },
            "sentiment": {
                "summary": sent_summary,
                "by_rating": rating_cross,
                "trends": sanitize_records(trend_df),
            },
            "aspects": {
                "reviews_with_aspects": aspect_results.get("reviews_with_aspects", 0),
                "summary": sanitize_records(aspect_results.get("aspect_summary_df", pd.DataFrame())),
                "sub_aspects": sanitize_records(aspect_results.get("sub_aspect_summary_df", pd.DataFrame())),
                "top_appreciated": aspect_results.get("top_appreciated", []),
                "top_criticized": aspect_results.get("top_criticized", []),
                "mentions_sample": sanitize_records(aspect_results.get("mentions_df", pd.DataFrame()), max_rows=200),
            },
            "complaints": {
                "critical_review_count": complaint_results.get("critical_review_count", 0),
                "summary": sanitize_records(complaint_results.get("complaint_summary_df", pd.DataFrame())),
                "ngrams": sanitize_records(complaint_results.get("top_ngrams_df", pd.DataFrame())),
                "topics": complaint_results.get("topics", []),
                "trends": complaint_trends,
            },
            "reviews_preview": sanitize_records(analyzed_df[preview_cols], max_rows=200),
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Dataset analysis failed")
        raise HTTPException(status_code=500, detail=f"Analysis error: {exc}")


@app.post("/api/absa/single")
async def analyze_single_absa(request: SingleABSARequest):
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")

    if request.use_llm:
        client = build_llm_client(request.llm_provider, request.llm_api_key, request.llm_model)
        return extract_aspects_llm(request.text, llm_client=client)

    items = AspectSentimentAnalyzer().analyze_review(request.text)
    return {"mode": "Local Clause-Based ABSA", "aspects": items, "raw_response": None}


@app.post("/api/complaints/llm")
async def extract_complaints_via_llm(request: LLMOptionsRequest):
    state = _require_analyzed_state(request.session_id)
    df = state.analyzed_df
    text_col = "full_text" if "full_text" in df.columns else "review_text"
    neg_reviews = df[df["predicted_sentiment"] == "Negative"][text_col].tolist()
    if not neg_reviews:
        neg_reviews = df[text_col].tolist()
    client = build_llm_client(request.llm_provider, request.llm_api_key, request.llm_model)
    return extract_complaints_llm(neg_reviews, llm_client=client)


@app.post("/api/insights/summarize")
async def generate_insights_summary(request: SummarizeRequest):
    state = _require_analyzed_state(request.session_id)
    client = build_llm_client(request.llm_provider, request.llm_api_key, request.llm_model)
    res = generate_ai_summary(
        df=state.analyzed_df,
        sentiment_summary=state.sentiment_summary,
        aspect_results=state.aspect_results,
        complaint_results=state.complaint_results,
        prompt_key=request.prompt_key,
        llm_client=client,
    )
    eval_res = evaluate_genai_heuristic(
        response_text=res["summary_markdown"],
        source_context=res["source_context"],
        task_type="summary",
    )
    state.last_summary_result = res
    state.last_summary_eval = eval_res
    return {"summary": res, "evaluation": eval_res}


@app.post("/api/insights/judge")
async def run_llm_judge(request: LLMOptionsRequest):
    state = _require_analyzed_state(request.session_id)
    if not state.last_summary_result:
        raise HTTPException(status_code=400, detail="Generate AI Insights summary first before running LLM Judge.")
    client = build_llm_client(request.llm_provider, request.llm_api_key, request.llm_model)
    return evaluate_with_llm_judge(
        response_text=state.last_summary_result["summary_markdown"],
        source_context=state.last_summary_result["source_context"],
        llm_client=client,
    )


@app.post("/api/insights/manual-eval")
async def save_manual_evaluation(request: ManualEvalRequest):
    state = _require_analyzed_state(request.session_id)
    history = log_genai_evaluation({
        "task_type": request.task_type,
        "prompt_version": request.prompt_version,
        "model_used": request.model_used,
        "response_time_sec": state.last_summary_result.get("latency_sec", 0.0) if state.last_summary_result else 0.0,
        "automated_scores": state.last_summary_eval,
        "manual_scores": {
            "relevance": request.relevance,
            "factual_consistency": request.factual_consistency,
            "evidence_coverage": request.evidence_coverage,
        },
        "notes": request.notes,
    })
    return {"status": "saved", "total_evaluations": len(history)}


@app.post("/api/rag/ask")
async def ask_rag_chatbot(request: RAGAskRequest):
    state = _require_analyzed_state(request.session_id)
    if state.rag_pipeline is None:
        rag = ReviewRAGPipeline(embedder=get_embedder())
        state.rag_stats = rag.index_dataframe(state.analyzed_df, max_reviews=1500)
        state.rag_pipeline = rag

    client = build_llm_client(request.llm_provider, request.llm_api_key, request.llm_model)
    ans = state.rag_pipeline.answer_question(
        question=request.question,
        llm_client=client,
        top_k=max(1, min(request.top_k, 12)),
    )
    return {"index_stats": state.rag_stats, **ans}


@app.post("/api/evaluate/models")
async def evaluate_models_endpoint(request: ModelEvalRequest):
    state = _require_analyzed_state(request.session_id)
    eval_out = evaluate_sentiment_models(
        state.analyzed_df,
        predictor=predictor,
        include_transformer=request.include_transformer,
    )
    eval_report_path = Path(REPORTS_DIR) / "MULTI_DOMAIN_MODEL_EVALUATION.txt"
    dom_report_path = Path(REPORTS_DIR) / "MULTI_DOMAIN_DOMAIN_EVALUATION.txt"
    precomputed_reports = {
        "model_evaluation": eval_report_path.read_text(encoding="utf-8") if eval_report_path.exists() else "",
        "domain_evaluation": dom_report_path.read_text(encoding="utf-8") if dom_report_path.exists() else "",
    }
    if not eval_out.get("can_evaluate"):
        return {**eval_out, "precomputed_reports": precomputed_reports}

    # Omit raw y_pred lists to keep payload clean
    models_payload = [
        {k: v for k, v in m.items() if k != "y_pred"}
        for m in eval_out["models"]
    ]
    return {
        "can_evaluate": True,
        "evaluated_rows": eval_out["evaluated_rows"],
        "ground_truth_source": eval_out["ground_truth_source"],
        "class_distribution": eval_out["class_distribution"],
        "comparison": sanitize_records(eval_out["comparison_df"]),
        "models": models_payload,
        "precomputed_reports": precomputed_reports,
    }


@app.post("/api/experiments/prompts")
async def run_prompt_experiments_endpoint(request: PromptExperimentRequest):
    state = _require_analyzed_state(request.session_id)
    client = build_llm_client(request.llm_provider, request.llm_api_key, request.llm_model)
    runs = run_prompt_experiment(
        df=state.analyzed_df,
        sentiment_summary=state.sentiment_summary,
        aspect_results=state.aspect_results,
        complaint_results=state.complaint_results,
        prompt_keys=request.prompt_keys,
        notes=request.notes,
        llm_client=client,
    )
    return {"runs": runs}


@app.get("/api/experiments/history")
async def get_experiments_history():
    return {
        "prompt_history": load_prompt_experiment_history(),
        "genai_eval_history": load_genai_evaluation_history(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
