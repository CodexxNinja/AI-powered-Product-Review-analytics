<div align="center"><img width="100%" src="https://capsule-render.vercel.app/api?type=venom&height=240&text=REVIEW%20INTELLIGENCE&fontSize=42&fontColor=ffffff&color=0:090979,50:2457C5,100:00D4FF&stroke=00D4FF&strokeWidth=1&animation=twinkling&desc=AI-powered%20Product%20Review%20Analytics&descAlignY=70&descSize=17" /><a href="#">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=19&duration=2600&pause=900&color=00D4FF&center=true&vCenter=true&width=850&height=55&lines=Turn+thousands+of+reviews+into+clear+insights.;Discover+what+customers+love+and+what+needs+work.;Ask+questions.+Find+evidence.+Make+better+decisions.;NLP+%7C+Machine+Learning+%7C+RAG+%7C+Generative+AI" alt="Animated project tagline" />
</a>
<img src="https://img.shields.io/badge/PROJECT-AI%20%26%20NLP-111827?style=for-the-badge&labelColor=111827&color=2457C5" />
<img src="https://img.shields.io/badge/BACKEND-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
<img src="https://img.shields.io/badge/ML-Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
<img src="https://img.shields.io/badge/GENAI-RAG%20%2B%20LLM-7C3AED?style=for-the-badge" />


# AI-Powered Product Review Analytics & Intelligent Insights System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Frontend](https://img.shields.io/badge/UI-HTML5%20%2F%20CSS3%20%2F%20Vanilla%20JS-E34F26.svg)](https://developer.mozilla.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg)](https://scikit-learn.org/)
[![Transformers](https://img.shields.io/badge/NLP-HuggingFace%20Transformers-FFD21E.svg)](https://huggingface.co/)

An end-to-end **NLP, Generative AI, RAG, and Model Evaluation** system that transforms raw e-commerce customer review CSV datasets into sentiment intelligence, aspect-level diagnostics, complaint clusters, evidence-grounded executive summaries, and interactive review Q&A.

---

## 1. Project Overview

Originally developed as a Multi-Domain Product Feedback Sentiment Classifier (FastAPI + HTML5/CSS3/Vanilla JS + TF-IDF + Logistic Regression trained across 31 Amazon product categories), this project has been upgraded into a modular **AI-Powered Product Review Analytics & Intelligent Insights System**. It preserves the exact **FastAPI + HTML5 + CSS3 + Vanilla JS** technology stack while adding flexible CSV ingestion, traditional VADER/lexicon and neural embedding baselines, Aspect-Based Sentiment Analysis (ABSA), NMF complaint/topic extraction, Generative AI summarization, a hybrid-retrieval RAG chatbot, supervised & GenAI evaluation frameworks, and a Prompt Engineering Experimentation Lab inside an 8-tab responsive analytics dashboard.

---

## 2. Problem Statement

E-commerce teams and product analysts receive thousands of unstructured reviews spanning hardware quality, battery endurance, delivery, packaging, and customer support. Coarse star ratings or single-label sentiment classifiers hide *which specific product features* succeed or fail, fail to surface emerging complaint clusters, and cannot answer natural-language product questions grounded strictly in real customer evidence without hallucinating.

---

## 3. Objectives

- Ingest arbitrary product review CSV files with automatic column detection, manual mapping, deduplication, and preprocessing audit logs.
- Classify sentiment (**Positive**, **Negative**, **Neutral**) using an out-of-domain verification gate, calibrated classical ML (`predict_proba`), lexicon baselines, and local neural embeddings without misrepresenting heuristic scores as probabilities.
- Extract granular and canonical **Aspect-Based Sentiment** across 10 key product dimensions.
- Discover recurring **Customer Complaints** and latent topics using taxonomy extraction, n-grams, and Non-negative Matrix Factorization (NMF).
- Generate strictly grounded **7-Section Executive AI Summaries** and **RAG Chatbot Answers** backed by verbatim `[REV-xxxxx]` citations, with transparent local NLP fallbacks when no external LLM API key is set.
- Benchmark models and prompt strategies rigorously using real labeled datasets, confusion matrices, inference latency, and a 6-dimension GenAI evaluation rubric.

---

## 4. Features

| Area | Capabilities |
|---|---|
| **Data Ingestion & Preprocessing** | CSV upload/sample selector, auto column detection + manual mapper, NaN removal, normalized deduplication, context-preserving text cleaning, date/rating normalization, dataset stats, tracked preprocessing log. |
| **Multi-Model Sentiment Analysis** | Domain validation gate, Multi-Domain TF-IDF (1–3 n-gram) + Logistic Regression (`predict_proba`), VADER/Lexicon baseline (compound polarity score), `all-MiniLM-L6-v2` neural embedding classifier, temporal trends, single-review side-by-side inspector. |
| **Aspect-Based Sentiment (ABSA)** | Clause-level parsing across 10 aspects (`Product quality`, `Price/value`, `Battery`, `Design`, `Performance`, `Delivery`, `Customer service`, `Durability`, `Connectivity`, `Packaging`) + granular sub-aspects (`Camera`, `Heating`, `Display`, etc.) + optional LLM ABSA. |
| **Complaint & Topic Extraction** | Complaint phrase taxonomy, priority/severity scoring, critical n-grams, TF-IDF + NMF topic clustering, complaint timeline, optional LLM structured extraction. |
| **Generative AI Summarization** | 7-section executive report (`Overall Summary`, `Positive Feedback`, `Negative Feedback`, `Frequently Mentioned Issues`, `Product Strengths`, `Suggested Improvements`, `Overall Customer Satisfaction`) via versioned prompt templates with deterministic grounded fallback. |
| **RAG Review Chatbot** | Word-window review chunking, `all-MiniLM-L6-v2` dense embeddings, FAISS / NumPy cosine vector store, hybrid dense + lexical retrieval, relevance threshold guardrail, separated *Retrieved Evidence* and *Generated Interpretation*. |
| **Supervised Model Evaluation** | Live benchmark comparing Lexicon/VADER, TF-IDF + Logistic Regression, Multinomial Naive Bayes (CV), and MiniLM Neural Embeddings (CV) with Accuracy, Precision, Recall, Macro/Weighted F1, Confusion Matrix, and Latency (refuses to fabricate metrics if labels are absent). |
| **GenAI Eval & Prompt Lab** | 6-dimension rubric (`Relevance`, `Factual Consistency`, `Evidence Coverage`, `Hallucination Risk`, `Completeness`, `Answer Quality`), automated consistency/citation checks, optional LLM-as-a-Judge (labeled non-ground-truth), manual review logging, and 5-strategy Prompt Comparison Lab. |
| **Web Interface & API** | Decoupled 8-tab **HTML5/CSS3/Vanilla JS Analytics Dashboard** served over **FastAPI REST API** (`app/main.py`, `app/templates/index.html`, `app/static/`) with preserved `/api/predict/single` and `/api/predict/batch` endpoints. |

---

## 5. Tech Stack

- **Language & Core Data**: Python 3.10+, Pandas, NumPy, Joblib
- **Traditional & Statistical NLP**: NLTK, Scikit-Learn (`TfidfVectorizer`, `LogisticRegression`, `MultinomialNB`, `NMF`), Regex Valence/Negation Lexicon
- **Deep Learning & Embeddings**: PyTorch, HuggingFace Transformers (`sentence-transformers/all-MiniLM-L6-v2` running offline on CPU)
- **Vector Retrieval**: FAISS (`IndexFlatIP`, optional) / NumPy Exact L2-Normalized Cosine Index + TF-IDF Hybrid Scoring
- **Generative AI Providers**: Provider-agnostic REST client (`requests`) supporting **Google Gemini**, **Groq**, **OpenAI-compatible APIs**, **Local Ollama**, and **Local Extractive NLP Fallback**
- **Backend & Frontend UI**: FastAPI, Uvicorn, HTML5, CSS3, Vanilla JavaScript, Zero-Dependency SVG/CSS Charts, Matplotlib, Seaborn
- **Testing & Config**: Pytest, `python-dotenv`, FastAPI `TestClient`

---

## 6. Architecture

```mermaid
flowchart TD
    A["CSV Upload / Built-in Dataset"] --> B["Data Ingestion & Preprocessing<br/>(src/data_ingestion.py)"]
    B --> C["Domain Validation & Multi-Model Sentiment<br/>(src/domain_validation.py, src/prediction.py, src/sentiment_engine.py)"]
    B --> D["Clause-Level ABSA<br/>(src/aspect_analysis.py)"]
    B --> E["Complaint & NMF Topic Extraction<br/>(src/complaint_extraction.py)"]
    B --> F["Chunking + MiniLM Embeddings + Vector Store<br/>(src/embeddings.py, src/vector_store.py)"]

    C & D & E --> G["Modular Prompts & Summarization<br/>(prompts/*.txt, src/summarization.py, src/llm_client.py)"]
    F --> H["Hybrid RAG Chatbot + Grounding Guardrail<br/>(src/rag_pipeline.py)"]

    C --> I["Supervised Model Evaluation<br/>(src/evaluation.py)"]
    G & H --> J["GenAI Rubric Eval & Prompt Lab<br/>(src/genai_evaluation.py, src/prompt_experiments.py)"]

    C & D & E & G & H & I & J --> K["FastAPI REST Backend (app/main.py)<br/>& 8-Tab HTML5/CSS3/JS Dashboard"]
```

### Project Directory Layout

```text
NLP project/
├── .env.example                     # Environment variable template (no hardcoded secrets)
├── requirements.txt
├── README.md
├── NLP_CONCEPTS_TO_KNOW.txt         # Viva & technical interview concept reference
├── PROJECT_EXECUTION_LOG.txt        # Chronological engineering & evaluation log
│
├── app/
│   ├── main.py                      # FastAPI REST API serving all analytics & preserved inference endpoints
│   ├── session_store.py             # Thread-safe workspace state & JSON-safe Pandas serialization
│   ├── templates/index.html         # 8-tab responsive HTML5 analytics dashboard shell
│   └── static/
│       ├── styles.css               # Modern sidebar layout, KPI cards, charts & mobile styles
│       └── app.js                   # Vanilla JS API client, SVG charts & interactive tab logic
│
├── src/
│   ├── data_ingestion.py            # CSV loading, column detection/mapping, deduplication, audit log
│   ├── preprocessing.py             # Negation-preserving tokenization, stopword filter, lemmatization
│   ├── domain_validation.py         # Product-feedback scope gate (filters health/weather/trivia)
│   ├── prediction.py                # SentimentPredictor (aligned raw vs lemmatized feature modes)
│   ├── sentiment_engine.py          # Multi-model sentiment (LogReg, VADER/Lexicon, MiniLM) & trends
│   ├── aspect_analysis.py           # 10-aspect ABSA with clause splitting + optional LLM ABSA
│   ├── complaint_extraction.py      # Complaint taxonomy, priority scoring, critical n-grams, NMF topics
│   ├── embeddings.py                # Local all-MiniLM-L6-v2 embedder + TF-IDF/SVD fallback
│   ├── vector_store.py              # FAISS IndexFlatIP / NumPy cosine store with persistence
│   ├── rag_pipeline.py              # Hybrid retrieval, relevance threshold guardrail, grounded Q&A
│   ├── llm_client.py                # Gemini / Groq / OpenAI / Ollama REST client + fallback
│   ├── summarization.py             # 7-section grounded executive insight generator
│   ├── evaluation.py                # Multi-model supervised benchmarking & confusion matrices
│   ├── genai_evaluation.py          # 6-dimension GenAI rubric, heuristic checks, LLM judge, history
│   ├── prompt_experiments.py        # 5-strategy prompt comparison workbench
│   └── ...                          # Original multi-domain training & audit scripts (preserved)
│
├── prompts/                         # Versioned prompt templates (v1, v2, v3, role, few-shot, RAG, ABSA, judge)
├── utils/
│   ├── config.py
│   └── helpers.py
├── data/                            # Cleaned corpora & unseen/holdout benchmarks
├── models/                          # Serialized multi-domain & legacy sklearn artifacts
├── reports/                         # Pre-computed multi-domain audit & evaluation reports
└── tests/                           # Pytest verification suite
```

---

## 7. Installation Instructions

```bash
# 1. Clone or open the repository
cd "NLP project"

# 2. (Recommended) Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 8. Environment Configuration

All API keys are optional. Without any key, the system runs fully locally using pre-trained Scikit-Learn models, built-in lexicon baselines, local `all-MiniLM-L6-v2` embeddings, and clearly labeled deterministic extractive NLP fallbacks.

```bash
copy .env.example .env   # Windows (or `cp .env.example .env` on Linux/macOS)
```

Supported variables in `.env`:
- `LLM_PROVIDER`: `auto | gemini | groq | openai | ollama | fallback`
- `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-2.0-flash`)
- `GROQ_API_KEY`, `GROQ_MODEL` (default `llama-3.1-8b-instant`)
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`
- `OLLAMA_BASE_URL`, `OLLAMA_MODEL`

Never commit `.env` or hardcode secrets in source files.

---

## 9. How to Run the Project

### Option A: Launch the Full 8-Tab Analytics Dashboard & FastAPI REST Server

```bash
python app/main.py
# Or: uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000** in your browser. Interactive Swagger API docs are also available at **http://127.0.0.1:8000/docs**.

Key REST endpoints:
- Core & Preserved Inference: `GET /`, `GET /api/health`, `POST /api/predict/single`, `POST /api/predict/batch`, `GET /api/download/{filename}`
- Analytics Dashboard APIs: `GET /api/datasets/samples`, `POST /api/dataset/inspect`, `POST /api/dataset/analyze`, `POST /api/absa/single`, `POST /api/complaints/llm`, `POST /api/insights/summarize`, `POST /api/insights/judge`, `POST /api/insights/manual-eval`, `POST /api/rag/ask`, `POST /api/evaluate/models`, `POST /api/experiments/prompts`, `GET /api/experiments/history`

### Option B: Run Automated Tests & Parity Verification

```bash
python -m pytest -v
python -u -m src.api_verification
```

### Option C: Re-run Multi-Domain Training & Audit Pipeline (Optional, uses `train.csv`)

```bash
python src/run_pipeline.py
```

---

## 10. Dataset Format

The ingestion engine automatically detects common column names and provides manual dropdown overrides in the sidebar:

- **Required**: Review text column (`review_body`, `reviewText`, `review_text`, `text`, `review`, `comment`, `feedback`).
- **Optional metadata**:
  - Title/Summary (`review_title`, `summary`, `title`)
  - Star rating (`stars`, `overall`, `rating`, `score`)
  - Product / ID (`product_name`, `product_id`, `asin`)
  - Category / Domain (`product_category`, `category`, `domain`)
  - Date (`reviewTime`, `review_date`, `date`, `unixReviewTime`)
  - Explicit Sentiment Label (`sentiment`, `expected_sentiment`, `label`)

Included sample datasets: `amazon_reviews.csv` (4,915 dated SanDisk reviews), `data/unseen_multidomain_test.csv` (136 labeled multi-domain benchmark reviews), `data/holdout_test.csv` (20 sanity examples), and `data/augmented_reviews.csv`.

---

## 11. Dashboard Pages (Screenshots / UI Guide)

Open **http://127.0.0.1:8000** to explore the 8 sidebar-navigated views:

1. **Overview**: KPI cards (Total Reviews, Average Rating, Positive/Negative/Neutral %), Aspect & Complaint snapshots, Preprocessing Audit Log, and Dataset Preview.
2. **Sentiment Analysis**: Sentiment distribution SVG chart, Sentiment by Star Rating, Monthly Sentiment Trends, Single-Review Multi-Model Inspector, and filterable Review Table.
3. **Aspect Analysis**: 10-aspect stacked sentiment breakdown, Most Appreciated vs Most Criticized features, granular sub-aspects (`Camera`, `Heating`, `Display`), and live ABSA tester.
4. **Customer Complaints**: Priority-ranked complaint bars, critical n-grams, NMF latent topics, and optional LLM structured extraction.
5. **AI Insights**: 7-section structured report with prompt version selector, source evidence context, automated grounding scorecard, optional LLM-as-a-Judge, and manual evaluation logger.
6. **Ask Your Reviews**: Hybrid-retrieval RAG chatbot displaying generated answers separately from verbatim retrieved `[REV-xxxxx]` review cards and similarity scores.
7. **Model Evaluation**: Live multi-model benchmark table, interactive confusion matrices & per-class metrics, and the pre-computed 29,904-review multi-domain test report.
8. **Prompt Experiments**: Side-by-side comparison across 5 prompt strategies with rendered prompts, rubric scores, and persistent experiment history.

*(Add PNG captures of your browser session into `outputs/screenshots/` if presenting on GitHub.)*

---

## 12. AI/ML Methodology (Component Breakdown)

| Component | Paradigm Used | Implementation Details |
|---|---|---|
| Domain Validation & Text Cleaning | **Traditional NLP** | Regex patterns, HTML/URL stripping, contraction expansion, negation-preserving stopwords (`src/domain_validation.py`, `src/preprocessing.py`). |
| Lexicon Baseline | **Traditional NLP** | VADER / built-in valence lexicon with negation window & contrastive conjunction (`but`) weighting (`LexiconSentimentAnalyzer`). |
| Primary Multi-Domain Sentiment | **Supervised Classical ML** | `TfidfVectorizer(ngram_range=(1,3), min_df=2, max_features=50000)` + `LogisticRegression(class_weight='balanced')` trained on 169,455 train+val rows (`src/model_training.py`, `src/prediction.py`). |
| Comparison ML Baseline | **Supervised Classical ML** | K-fold cross-validated `MultinomialNB` on uploaded labeled data (`src/evaluation.py`). |
| Aspect Sentiment (ABSA) | **Traditional NLP + Optional LLM** | Contrastive clause splitting + 10-aspect / sub-aspect lexicons + clause polarity cues, with optional LLM JSON extraction (`src/aspect_analysis.py`). |
| Complaint & Topic Modeling | **Traditional NLP + Unsupervised ML** | Regex complaint taxonomy + TF-IDF n-grams + Non-negative Matrix Factorization (`NMF`) (`src/complaint_extraction.py`). |
| Neural Embeddings & Classifier | **Transformers / Neural** | Local `sentence-transformers/all-MiniLM-L6-v2` (384-d mean-pooled L2-normalized embeddings via PyTorch/Transformers) + K-fold Logistic Regression head (`src/embeddings.py`, `src/sentiment_engine.py`). |
| RAG Chatbot | **RAG + Vector DB + LLM / Fallback** | Overlapping word chunks -> `all-MiniLM-L6-v2` -> FAISS / NumPy cosine store -> Hybrid retrieval (75% dense + 25% TF-IDF) -> threshold check -> Gemini/Groq/OpenAI/Ollama or grounded extractive fallback (`src/rag_pipeline.py`). |
| Executive Summarization & Prompt Lab | **Generative AI + Prompt Engineering** | Versioned prompt templates (`prompts/*.txt`), strict evidence grounding, deterministic fallback (`src/summarization.py`, `src/prompt_experiments.py`). |

---

## 13. Model Evaluation Methodology

### Multi-Domain Sentiment Model (Held-Out Test Split — `reports/MULTI_DOMAIN_MODEL_EVALUATION.txt`)
- Evaluated on **29,904 unseen test reviews** partitioned by `product_id` (verified **0% product overlap** across Train/Val/Test):
  - **Accuracy**: `76.69%`
  - **Macro Precision / Recall / F1**: `0.7350` / `0.7389` / `0.7343` *(vs Legacy Model B Macro F1 `0.5657`)*
  - **Per-Class F1**: Negative `0.8081`, Neutral `0.5338` *(13x gain over `0.0408`)*, Positive `0.8610`
- Evaluated on the **135-example 0%-overlap multi-domain manual benchmark** (`data/unseen_multidomain_test.csv`): `68.15%` Accuracy, `0.6372` Macro F1.

### Live Benchmark & GenAI Evaluation Methodology
- **Supervised Model Evaluation (`src/evaluation.py`)**: Refuses to fabricate metrics if ground-truth labels are absent; distinguishes star-rating-derived proxy labels from explicit human annotations.
- **GenAI Evaluation (`src/genai_evaluation.py`)**: Scores outputs on a 1–5 scale across Relevance, Factual Consistency, Evidence Coverage, Hallucination Risk, Completeness, and Answer Quality using deterministic citation/number verification, optional automated LLM-as-a-Judge (explicitly marked *NOT Ground Truth*), and manual human review logging.

---

## 14. Limitations

1. **Star-Rating Proxy Noise**: Mapping 3-star ratings to Neutral introduces natural ambiguity when reviews express mixed praise and complaints.
2. **Bag-of-N-Grams Boundaries**: Static TF-IDF classifiers struggle with sarcasm, subtle double negatives, or long-range discourse compared to fine-tuned cross-encoders.
3. **Rule-Based ABSA Scope**: Clause-based ABSA relies on curated domain lexicons; implicit product mentions without keywords require an external LLM for open-vocabulary recall.
4. **LLM Availability & Latency**: External LLM features depend on user-supplied API keys or a running Ollama instance; offline environments rely on the transparent extractive NLP fallback.
5. **RAG Index Cap**: Default interactive indexing caps at 1,500 stratified reviews to preserve responsive CPU latency on large CSV uploads.

---

## 15. Future Improvements

- Fine-tune a lightweight DeBERTa/DistilBERT sequence classifier on the 199k multi-domain dataset for higher Neutral-class F1.
- Add persistent ChromaDB / Qdrant vector collections for multi-product cross-session comparison.
- Add human-annotated gold evaluation sets for ABSA spans and RAG faithfulness benchmarks (RAGAS-style ground-truth triplets).
- Containerize the FastAPI + HTML5/CSS3/JS application via Docker for one-command cloud deployment.
