"""
Vector Database Abstraction Layer

Supports FAISS (`faiss.IndexFlatIP`) when installed, with a mathematically equivalent
exact NumPy float32 cosine-similarity index fallback and disk persistence.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from utils.helpers import ensure_dir, get_logger

logger = get_logger(__name__)


class VectorStore:
    """Persistable dense vector index for cosine-similarity retrieval."""

    def __init__(self, prefer_faiss: bool = True):
        self.prefer_faiss = prefer_faiss
        self._faiss = None
        self._faiss_index = None
        self.embeddings: np.ndarray | None = None
        self.metadata: list[dict[str, Any]] = []
        self.backend_name = "NumPy Exact Cosine Index"

        if prefer_faiss and os.getenv("VECTOR_STORE_BACKEND", "auto").lower() != "numpy":
            try:
                import faiss
                self._faiss = faiss
                self.backend_name = "FAISS IndexFlatIP"
            except Exception:
                self._faiss = None

    @property
    def size(self) -> int:
        return len(self.metadata)

    def build(self, embeddings: np.ndarray, metadata: list[dict[str, Any]]):
        """Index normalized embeddings along with per-chunk metadata."""
        if embeddings is None or len(embeddings) == 0:
            self.embeddings = np.zeros((0, 0), dtype=np.float32)
            self.metadata = []
            self._faiss_index = None
            return

        if len(embeddings) != len(metadata):
            raise ValueError("Embeddings row count must match metadata length.")

        vecs = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        vecs = (vecs / norms).astype(np.float32)

        self.embeddings = vecs
        self.metadata = list(metadata)

        if self._faiss is not None:
            dim = vecs.shape[1]
            idx = self._faiss.IndexFlatIP(dim)
            idx.add(vecs)
            self._faiss_index = idx
        else:
            self._faiss_index = None

        logger.info("Indexed %d vectors using %s", len(self.metadata), self.backend_name)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve top_k nearest chunks with cosine similarity scores."""
        if self.size == 0 or self.embeddings is None:
            return []

        q = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm

        k = min(int(top_k), self.size)
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q, k)
            raw_scores = scores[0]
            raw_indices = indices[0]
        else:
            sims = np.dot(self.embeddings, q.T).ravel()
            raw_indices = np.argsort(sims)[::-1][:k]
            raw_scores = sims[raw_indices]

        hits: list[dict[str, Any]] = []
        for idx, score in zip(raw_indices, raw_scores):
            if int(idx) < 0:
                continue
            item = dict(self.metadata[int(idx)])
            item["dense_score"] = round(float(score), 4)
            hits.append(item)
        return hits

    def save(self, directory: str | Path):
        """Persist embeddings and metadata to disk."""
        target = ensure_dir(directory)
        if self.embeddings is not None:
            np.save(target / "embeddings.npy", self.embeddings)
        with (target / "metadata.json").open("w", encoding="utf-8") as fh:
            json.dump(self.metadata, fh, indent=2, ensure_ascii=False, default=str)

    def load(self, directory: str | Path) -> bool:
        """Load persisted index from disk if present."""
        target = Path(directory)
        emb_path = target / "embeddings.npy"
        meta_path = target / "metadata.json"
        if not emb_path.exists() or not meta_path.exists():
            return False
        embs = np.load(emb_path)
        with meta_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        self.build(embs, meta)
        return True

