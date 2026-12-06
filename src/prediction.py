# Core inference engine for single and batch sentiment classification with probability calibration and keyword extraction.
"""
Prediction Engine & Inference Module for Product Feedback Analysis

Loads the trained sentiment model and TF-IDF vectorizer to perform:
1. Single review sentiment prediction with Domain Validation and model probability breakdown.
2. Batch review prediction for uploaded CSV datasets with auto-detected text column and NaN safety.
3. Top-word extraction for sentiment-specific feedback insights.
"""

import datetime
import os
import joblib
import numpy as np
import pandas as pd

from src.domain_validation import validate_product_feedback_domain
from src.preprocessing import (
    clean_text,
    lemmatize_tokens,
    preprocess_pipeline,
    remove_stopwords,
    tokenize_text,
)
from utils.helpers import get_logger

logger = get_logger(__name__)


class SentimentPredictor:
    def __init__(self, model_path: str = None, vectorizer_path: str = None):
        # Default to multi_domain artifacts if present, fallback to legacy Model B
        if model_path is None:
            if os.path.exists("models/multi_domain_sentiment_model.pkl"):
                model_path = "models/multi_domain_sentiment_model.pkl"
            else:
                model_path = "models/sentiment_model.pkl"

        if vectorizer_path is None:
            if os.path.exists("models/multi_domain_tfidf_vectorizer.pkl"):
                vectorizer_path = "models/multi_domain_tfidf_vectorizer.pkl"
            else:
                vectorizer_path = "models/tfidf_vectorizer.pkl"

        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.model = None
        self.vectorizer = None
        self.uses_raw_text_features = False
        self.load_resources()

    def load_resources(self):
        """Load saved model and vectorizer from disk and verify feature expectations."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model file not found at: {self.model_path}. Please train the model first."
            )
        if not os.path.exists(self.vectorizer_path):
            raise FileNotFoundError(
                f"Vectorizer file not found at: {self.vectorizer_path}. Please train the model first."
            )

        self.model = joblib.load(self.model_path)
        self.vectorizer = joblib.load(self.vectorizer_path)

        # Detect whether vectorizer was trained on raw text (multi-domain model keeps stopwords
        # and full inflections) or preprocessed/lemmatized tokens (legacy Model B).
        vocab = getattr(self.vectorizer, "vocabulary_", {}) or {}
        self.uses_raw_text_features = (
            "multi_domain" in os.path.basename(self.vectorizer_path)
            or ("the" in vocab and "and" in vocab)
        )

        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(self.model_path)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        meta_path = "models/model_metadata.pkl"
        build_timestamp = mtime
        if not self.uses_raw_text_features and os.path.exists(meta_path):
            meta = joblib.load(meta_path)
            build_timestamp = meta.get("build_timestamp", mtime)

        logger.info(
            "Loaded sentiment model=%s | vectorizer=%s | raw_features=%s | built=%s",
            os.path.basename(self.model_path),
            os.path.basename(self.vectorizer_path),
            self.uses_raw_text_features,
            build_timestamp,
        )

    def _prepare_model_input(self, text: str, processed_text: str, cleaned_text: str) -> str:
        """Match training-time text representation to avoid train-serving skew."""
        if self.uses_raw_text_features:
            return str(text or "").strip()
        return processed_text if processed_text else cleaned_text

    def predict_single(self, text: str) -> dict:
        """
        Predict sentiment for a single user review text string with Domain Validation
        and step-by-step NLP pipeline inspection.
        """
        if not text or not str(text).strip():
            return {
                "is_valid_domain": False,
                "domain_status": "Outside Product Feedback Domain",
                "domain_message": "Input text is empty. Please enter feedback about a product or service.",
                "sentiment": "Neutral",
                "predicted_class_probability": 0.0,
                "confidence": 0.0,
                "probabilities": {"Positive": 0.0, "Negative": 0.0, "Neutral": 0.0},
                "cleaned_text": "",
                "nlp_steps": {},
            }

        text_str = str(text).strip()
        domain_info = validate_product_feedback_domain(text_str)

        cleaned = clean_text(text_str)
        tokens = tokenize_text(text_str)
        filtered = remove_stopwords(tokens)
        lemmas = lemmatize_tokens(filtered)
        processed = " ".join(lemmas)

        model_input = self._prepare_model_input(text_str, processed, cleaned)
        vec = self.vectorizer.transform([model_input])
        nnz_features = vec.nnz
        vocab_size = len(getattr(self.vectorizer, "vocabulary_", {}) or {}) or 5000

        nlp_steps = {
            "original_text": text_str,
            "cleaned_text": cleaned,
            "tokens": tokens,
            "filtered_tokens": filtered,
            "lemmatized_tokens": lemmas,
            "processed_text": processed,
            "model_input_mode": "raw_title_body_trigram" if self.uses_raw_text_features else "lemmatized_tokens",
            "num_tokens": len(tokens),
            "num_nonzero_features": int(nnz_features),
            "vocabulary_size": int(vocab_size),
            "model_used": "TF-IDF + Logistic Regression (class_weight='balanced')",
        }

        if not domain_info["is_product_feedback"]:
            return {
                "is_valid_domain": False,
                "domain_status": domain_info["domain_status"],
                "domain_message": domain_info["message"],
                "sentiment": None,
                "predicted_class_probability": 0.0,
                "confidence": 0.0,
                "probabilities": {"Positive": 0.0, "Negative": 0.0, "Neutral": 0.0},
                "cleaned_text": cleaned,
                "nlp_steps": nlp_steps,
            }

        pred_label = str(self.model.predict(vec)[0])

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(vec)[0]
            classes = self.model.classes_
            prob_dict = {str(cls): float(prob) for cls, prob in zip(classes, probs)}
            max_prob = float(np.max(probs))
        else:
            prob_dict = {pred_label: 1.0}
            max_prob = 1.0

        prob_dict_percent = {k: round(v * 100, 2) for k, v in prob_dict.items()}
        max_prob_percent = round(max_prob * 100, 2)

        return {
            "is_valid_domain": True,
            "domain_status": domain_info["domain_status"],
            "domain_message": domain_info["message"],
            "sentiment": pred_label,
            "predicted_class_probability": max_prob_percent,
            "confidence": max_prob_percent,  # Backward compatibility key
            "probabilities": prob_dict_percent,
            "cleaned_text": processed if processed else cleaned,
            "nlp_steps": nlp_steps,
        }

    def predict_batch(
        self,
        df: pd.DataFrame,
        text_column: str = None,
        title_column: str = None,
    ) -> tuple:
        """
        Auto-detect text column if not specified, prepare texts consistently with
        the loaded model, predict sentiment, and append prediction/probability columns.
        Returns (processed_df, detected_column_name).
        """
        possible_cols = [
            "review_body",
            "reviewText",
            "review_text",
            "review",
            "text",
            "comment",
            "feedback",
            "summary",
            "body",
        ]

        selected_col = text_column
        if not selected_col:
            for col in possible_cols:
                if col in df.columns:
                    selected_col = col
                    break

        if not selected_col:
            string_cols = df.select_dtypes(include=["object", "string"]).columns
            if len(string_cols) > 0:
                selected_col = string_cols[0]
            else:
                raise ValueError(
                    "No text column found in CSV. Please ensure your file has a review column."
                )

        if selected_col not in df.columns:
            raise ValueError(f"Selected text column '{selected_col}' not found in dataframe.")

        out_df = df.copy()
        body_series = out_df[selected_col].fillna("").astype(str).str.strip()

        if title_column and title_column in out_df.columns:
            title_series = out_df[title_column].fillna("").astype(str).str.strip()
            combined_series = (title_series + " " + body_series).str.strip()
        else:
            combined_series = body_series

        if self.uses_raw_text_features:
            model_inputs = combined_series
        else:
            model_inputs = combined_series.apply(preprocess_pipeline)

        vecs = self.vectorizer.transform(model_inputs)
        preds = self.model.predict(vecs)
        out_df["predicted_sentiment"] = preds

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(vecs)
            classes = [str(c) for c in self.model.classes_]
            max_probs = np.max(probs, axis=1) * 100
            out_df["predicted_class_probability"] = np.round(max_probs, 2)
            out_df["confidence"] = out_df["predicted_class_probability"]
            for idx, cls_name in enumerate(classes):
                out_df[f"prob_{cls_name.lower()}"] = np.round(probs[:, idx] * 100, 2)
        else:
            out_df["predicted_class_probability"] = np.nan
            out_df["confidence"] = np.nan

        return out_df, selected_col

    def extract_top_words(
        self,
        df: pd.DataFrame,
        sentiment_label: str,
        text_col: str = "processed_text",
        top_n: int = 10,
    ) -> dict:
        """Extract most frequent words for a given sentiment category."""
        if text_col not in df.columns:
            return {}

        target_col = "sentiment" if "sentiment" in df.columns else "predicted_sentiment"
        if target_col not in df.columns:
            return {}

        sub_df = df[df[target_col] == sentiment_label]
        if sub_df.empty:
            return {}

        all_words = " ".join(sub_df[text_col].dropna().astype(str)).split()
        if not all_words:
            return {}

        freq_series = pd.Series(all_words).value_counts()
        return freq_series.head(top_n).to_dict()
