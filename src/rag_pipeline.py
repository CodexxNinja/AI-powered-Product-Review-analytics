"""
Feature 6: RAG-Based Review Chatbot Pipeline

End-to-end Retrieval-Augmented Generation pipeline over uploaded customer reviews:
1. Chunk reviews (splitting long texts while keeping short reviews intact).
2. Generate dense embeddings (`EmbeddingEngine` / `all-MiniLM-L6-v2`).
3. Store in `VectorStore` (FAISS or exact NumPy cosine index) + lexical TF-IDF index.
4. Retrieve top-k relevant review chunks using Hybrid (Dense + Lexical) scoring.
5. Enforce a relevance threshold so out-of-scope / unsupported queries explicitly
   report insufficient evidence rather than hallucinating.
6. Pass retrieved reviews to LLM (`prompts/chatbot_prompt.txt`) or transparent
   extractive grounded fallback, separating Retrieved Evidence from Interpretation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.embeddings import EmbeddingEngine
from src.llm_client import LLMClient
from src.vector_store import VectorStore
from utils.config import PROMPTS_DIR
from utils.helpers import get_logger, truncate_text

logger = get_logger(__name__)


def chunk_review_text(text: str, chunk_words: int = 160, overlap_words: int = 30) -> list[str]:
    """Split long reviews into overlapping word chunks while keeping short reviews intact."""
    words = str(text or "").split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]

    chunks = []
    step = max(20, chunk_words - overlap_words)
    for start in range(0, len(words), step):
        part = words[start : start + chunk_words]
        if part:
            chunks.append(" ".join(part))
        if start + chunk_words >= len(words):
            break
    return chunks


class ReviewRAGPipeline:
    """Modular RAG engine over an ingested/analyzed customer review dataframe."""

    def __init__(
        self,
        embedder: EmbeddingEngine | None = None,
        vector_store: VectorStore | None = None,
        min_relevance_score: float = 0.18,
    ):
        self.embedder = embedder or EmbeddingEngine()
        self.vector_store = vector_store or VectorStore()
        self.min_relevance_score = min_relevance_score
        self.lexical_vectorizer: TfidfVectorizer | None = None
        self.lexical_matrix = None
        self.chunks: list[dict[str, Any]] = []
        self.indexed_review_count = 0

    def index_dataframe(
        self,
        df: pd.DataFrame,
        max_reviews: int = 1500,
        text_col: str = "full_text",
    ) -> dict[str, Any]:
        """Chunk, embed, and index reviews into dense and lexical retrieval stores."""
        if df is None or df.empty:
            raise ValueError("Cannot build RAG index from an empty dataframe.")

        col = text_col if text_col in df.columns else "review_text"
        work = df.copy()
        if len(work) > max_reviews:
            # Stratified/balanced sample across predicted sentiments so index covers both praise & complaints
            sent_col = "predicted_sentiment" if "predicted_sentiment" in work.columns else None
            if sent_col:
                per_cls = max(1, max_reviews // max(1, work[sent_col].nunique()))
                sampled = [
                    grp.head(per_cls)
                    for _, grp in work.groupby(sent_col, sort=False)
                ]
                work = pd.concat(sampled).head(max_reviews).reset_index(drop=True)
            else:
                work = work.head(max_reviews).reset_index(drop=True)

        chunks: list[dict[str, Any]] = []
        chunk_texts: list[str] = []

        for idx, row in work.iterrows():
            rev_id = str(row.get("review_id", f"REV-{idx + 1:05d}"))
            raw_text = str(row.get(col, "") or "").strip()
            if not raw_text:
                continue

            sentiment = str(
                row.get("predicted_sentiment")
                or row.get("ground_truth_sentiment")
                or "Unknown"
            )
            rating = row.get("rating", None)
            rating_val = float(rating) if pd.notna(rating) else None
            product = str(row.get("product_name", "Product"))
            category = str(row.get("category", "General"))

            sub_chunks = chunk_review_text(raw_text)
            for c_idx, chunk_txt in enumerate(sub_chunks):
                chunks.append({
                    "chunk_id": f"{rev_id}#c{c_idx + 1}",
                    "review_id": rev_id,
                    "text": chunk_txt,
                    "sentiment": sentiment,
                    "rating": rating_val,
                    "product_name": product,
                    "category": category,
                })
                chunk_texts.append(chunk_txt)

        if not chunks:
            raise ValueError("No valid text chunks found for RAG indexing.")

        embeddings = self.embedder.encode(chunk_texts)
        self.vector_store.build(embeddings, chunks)
        self.chunks = chunks
        self.indexed_review_count = int(len(work))

        # Build lightweight lexical TF-IDF matrix for hybrid retrieval
        self.lexical_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=12000)
        self.lexical_matrix = self.lexical_vectorizer.fit_transform(chunk_texts)

        return {
            "indexed_reviews": self.indexed_review_count,
            "total_chunks": len(chunks),
            "embedding_backend": self.embedder.backend_label,
            "vector_store_backend": self.vector_store.backend_name,
            "embedding_dim": int(embeddings.shape[1]),
        }

    def retrieve(self, question: str, top_k: int = 6) -> list[dict[str, Any]]:
        """Retrieve top_k relevant review chunks using hybrid dense + lexical similarity."""
        if self.vector_store.size == 0:
            return []

        q_text = str(question or "").strip()
        if not q_text:
            return []

        # Dense retrieval on expanded candidate pool
        q_emb = self.embedder.encode([q_text])[0]
        dense_pool = self.vector_store.search(q_emb, top_k=min(max(top_k * 4, 20), self.vector_store.size))

        # Lexical similarity over all chunks
        lex_scores = np.zeros(len(self.chunks), dtype=np.float32)
        if self.lexical_vectorizer is not None and self.lexical_matrix is not None:
            q_lex = self.lexical_vectorizer.transform([q_text])
            lex_scores = cosine_similarity(q_lex, self.lexical_matrix).ravel()

        chunk_pos_map = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        scored_hits: list[dict[str, Any]] = []
        seen_reviews: set[str] = set()

        for hit in dense_pool:
            pos = chunk_pos_map.get(hit["chunk_id"])
            lex = float(lex_scores[pos]) if pos is not None else 0.0
            dense = float(hit["dense_score"])
            hybrid = round(0.75 * dense + 0.25 * lex, 4)

            item = dict(hit)
            item["lexical_score"] = round(lex, 4)
            item["similarity_score"] = hybrid
            scored_hits.append(item)

        scored_hits.sort(key=lambda x: x["similarity_score"], reverse=True)

        # Deduplicate by review_id while preserving highest-scoring chunk per review
        final_hits: list[dict[str, Any]] = []
        for item in scored_hits:
            if item["review_id"] in seen_reviews:
                continue
            seen_reviews.add(item["review_id"])
            final_hits.append(item)
            if len(final_hits) >= top_k:
                break

        return final_hits

    def answer_question(
        self,
        question: str,
        llm_client: LLMClient | None = None,
        top_k: int = 6,
    ) -> dict[str, Any]:
        """
        Answer a user question grounded strictly in retrieved review evidence.
        Clearly separates Retrieved Evidence from Generated Interpretation.
        """
        q_clean = str(question or "").strip()
        if not q_clean:
            return {
                "question": q_clean,
                "has_sufficient_evidence": False,
                "answer": "Please enter a question about your uploaded product reviews.",
                "retrieved_evidence": [],
                "mode": "Validation",
                "model_used": "None",
                "latency_sec": 0.0,
            }

        hits = self.retrieve(q_clean, top_k=top_k)
        strong_hits = [h for h in hits if h["similarity_score"] >= self.min_relevance_score]

        if not strong_hits:
            return {
                "question": q_clean,
                "has_sufficient_evidence": False,
                "answer": (
                    "Insufficient evidence in the uploaded review dataset to answer this question reliably. "
                    "None of the indexed customer reviews reached the minimum relevance threshold "
                    f"({self.min_relevance_score:.2f}) for your query."
                ),
                "retrieved_evidence": hits[:3],
                "mode": "Evidence Guardrail (Insufficient Support)",
                "model_used": "Retrieval Threshold Guardrail",
                "latency_sec": 0.0,
            }

        evidence_lines = []
        for h in strong_hits:
            rating_tag = f", Rating: {h['rating']}" if h.get("rating") is not None else ""
            evidence_lines.append(
                f"[{h['review_id']}] (Sentiment: {h['sentiment']}{rating_tag}, Similarity: {h['similarity_score']:.3f}) "
                f"{h['text']}"
            )
        evidence_block = "\n".join(evidence_lines)

        client = llm_client or LLMClient()
        if client.is_external_available():
            prompt_path = Path(PROMPTS_DIR) / "chatbot_prompt.txt"
            template = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else (
                "Answer using ONLY these reviews:\n{evidence_block}\n\nQuestion: {question}"
            )
            prompt = (
                template.replace("{question}", q_clean)
                .replace("{evidence_block}", evidence_block)
            )
            resp = client.generate(prompt, temperature=0.15, max_tokens=650)
            if resp.get("ok") and resp.get("text"):
                return {
                    "question": q_clean,
                    "has_sufficient_evidence": True,
                    "answer": resp["text"],
                    "retrieved_evidence": strong_hits,
                    "mode": f"RAG + External LLM ({resp['provider']})",
                    "model_used": resp["model"],
                    "latency_sec": resp["latency_sec"],
                }

        # Deterministic Grounded Extractive Synthesis Fallback
        fallback_answer = self._build_extractive_answer(q_clean, strong_hits)
        return {
            "question": q_clean,
            "has_sufficient_evidence": True,
            "answer": fallback_answer,
            "retrieved_evidence": strong_hits,
            "mode": "RAG + Local Extractive Grounded Fallback (No External LLM Key)",
            "model_used": "local-extractive-rag-fallback",
            "latency_sec": 0.0,
        }

    @staticmethod
    def _build_extractive_answer(question: str, hits: list[dict[str, Any]]) -> str:
        """Synthesize a strictly grounded answer citing retrieved review IDs without an external LLM."""
        sent_counts: dict[str, int] = {}
        for h in hits:
            s = h.get("sentiment", "Unknown")
            sent_counts[s] = sent_counts.get(s, 0) + 1

        dist_str = ", ".join(f"{k}: {v}" for k, v in sent_counts.items())
        bullet_quotes = "\n".join(
            f"- **[{h['review_id']}]** (*{h['sentiment']}*, sim={h['similarity_score']:.2f}): "
            f"\"{truncate_text(h['text'], 210)}\""
            for h in hits[:4]
        )
        return (
            f"**[Local Extractive RAG Fallback — Grounded Synthesis]**\n\n"
            f"Based on the **{len(hits)} most relevant retrieved reviews** for *\"{question}\"*, "
            f"the retrieved evidence breaks down as **{dist_str}**.\n\n"
            f"**Key Grounded Observations from Retrieved Reviews:**\n"
            f"{bullet_quotes}\n\n"
            f"*Note: Configure an LLM key (Gemini, Groq, OpenAI) or local Ollama in `.env` / Sidebar "
            f"for full natural-language synthesis over these exact retrieved chunks.*"
        )

