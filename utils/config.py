"""
Centralized configuration and environment settings for the
AI-Powered Product Review Analytics & Intelligent Insights System.
"""

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
EXPERIMENTS_DIR = OUTPUTS_DIR / "experiments"
VECTOR_STORE_DIR = OUTPUTS_DIR / "vector_store"

SENTIMENT_LABELS = ("Negative", "Neutral", "Positive")

# Pre-bundled sample datasets for immediate demonstration in the dashboard
SAMPLE_DATASETS = {
    "SanDisk Amazon Reviews (4,915 rows, dated)": PROJECT_ROOT / "amazon_reviews.csv",
    "Unseen Multi-Domain Benchmark (136 labeled rows)": DATA_DIR / "unseen_multidomain_test.csv",
    "Holdout Sanity Benchmark (20 labeled rows)": DATA_DIR / "holdout_test.csv",
    "Augmented Product Reviews (41 labeled rows)": DATA_DIR / "augmented_reviews.csv",
}


@dataclass
class LLMConfig:
    """Resolved runtime configuration for Generative AI providers."""

    provider: str
    gemini_api_key: str
    gemini_model: str
    groq_api_key: str
    groq_model: str
    openai_api_key: str
    openai_base_url: str
    openai_model: str
    ollama_base_url: str
    ollama_model: str

    @classmethod
    def from_env(
        cls,
        override_provider: str | None = None,
        override_api_key: str | None = None,
        override_model: str | None = None,
    ) -> "LLMConfig":
        """Load LLM config from environment variables with optional runtime overrides."""
        provider = (override_provider or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()

        if override_api_key:
            key = override_api_key.strip()
            if provider == "gemini":
                gemini_key = key
            elif provider == "groq":
                groq_key = key
            elif provider == "openai":
                openai_key = key
            elif provider == "auto":
                if key.startswith("AIza"):
                    gemini_key = key
                elif key.startswith("gsk_"):
                    groq_key = key
                else:
                    openai_key = key

        gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
        groq_model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
        openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2").strip()

        if override_model:
            model_name = override_model.strip()
            if provider == "gemini":
                gemini_model = model_name
            elif provider == "groq":
                groq_model = model_name
            elif provider == "openai":
                openai_model = model_name
            elif provider == "ollama":
                ollama_model = model_name

        return cls(
            provider=provider,
            gemini_api_key=gemini_key,
            gemini_model=gemini_model,
            groq_api_key=groq_key,
            groq_model=groq_model,
            openai_api_key=openai_key,
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/"),
            openai_model=openai_model,
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/"),
            ollama_model=ollama_model,
        )

    def active_provider(self) -> str:
        """Resolve which provider will be attempted based on configured credentials."""
        if self.provider in {"fallback", "local", "extractive"}:
            return "fallback"
        if self.provider == "gemini":
            return "gemini" if self.gemini_api_key else "fallback"
        if self.provider == "groq":
            return "groq" if self.groq_api_key else "fallback"
        if self.provider == "openai":
            return "openai" if self.openai_api_key else "fallback"
        if self.provider == "ollama":
            return "ollama"

        # Auto priority: Gemini -> Groq -> OpenAI -> Local Fallback
        if self.gemini_api_key:
            return "gemini"
        if self.groq_api_key:
            return "groq"
        if self.openai_api_key:
            return "openai"
        return "fallback"


def get_embedding_model_name() -> str:
    """Return configured local/HF sentence embedding model identifier."""
    return os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()


def get_transformer_sentiment_model_name() -> str:
    """Return configured HF sequence classification sentiment model identifier."""
    return os.getenv("TRANSFORMER_SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest").strip()


def get_log_level() -> str:
    """Return configured logging level."""
    return os.getenv("LOG_LEVEL", "INFO").strip().upper()

