"""Pluggable EmbeddingProvider abstraction: OpenAI-compatible remote + zero-dependency local fallback."""

from __future__ import annotations

import hashlib
import logging
import re
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

import numpy as np
from openai import AsyncOpenAI

from rsi.config import RSISettings

logger = logging.getLogger(__name__)


def encode_embedding(vec: np.ndarray) -> bytes:
    """Serialize a 1D float32 numpy vector into raw SQLite BLOB bytes."""
    return np.asarray(vec, dtype=np.float32).tobytes()


def decode_embedding(blob: Optional[bytes]) -> Optional[np.ndarray]:
    """Deserialize raw SQLite BLOB bytes back into a 1D float32 numpy vector."""
    if not blob:
        return None
    arr = np.frombuffer(blob, dtype=np.float32)
    return arr.copy() if arr.size > 0 else None


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim == 1:
        norm = float(np.linalg.norm(mat))
        return mat / norm if norm > 1e-12 else mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def _extract_multilingual_features(text: str) -> List[str]:
    """Discipline-agnostic bilingual features (ASCII words, bigrams, char 3-grams, CJK 1/2-grams)."""
    low = re.sub(r"\s+", " ", text.lower().strip())
    if not low:
        return []
    feats: List[str] = []
    words = re.findall(r"[a-z0-9_]{2,}", low)
    for w in words:
        feats.append(f"w:{w}")
        if len(w) >= 4:
            for i in range(len(w) - 2):
                feats.append(f"c3:{w[i : i + 3]}")
    for i in range(len(words) - 1):
        feats.append(f"wb:{words[i]}_{words[i + 1]}")

    for cjk in re.findall(r"[\u4e00-\u9fff]+", low):
        for i, ch in enumerate(cjk):
            feats.append(f"z1:{ch}")
            if i + 1 < len(cjk):
                feats.append(f"z2:{cjk[i : i + 2]}")
    return feats


class EmbeddingProvider(ABC):
    """Abstract dense embedding backend returning L2-normalized float32 matrices."""

    dim: int

    @abstractmethod
    async def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError


class LocalHashedNGramEmbeddingProvider(EmbeddingProvider):
    """Zero-dependency, deterministic signed feature-hashing embedder (works completely offline)."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = max(32, int(dim))

    def embed_texts_sync(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            feats = _extract_multilingual_features(text)
            for feat in feats:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.dim
                sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
                weight = 2.0 if feat.startswith(("w:", "z2:")) else (1.5 if feat.startswith("wb:") else 0.7)
                mat[row_idx, bucket] += sign * weight
        return _l2_normalize_rows(mat)

    async def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed_texts_sync(texts)


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """OpenAI-compatible /v1/embeddings client with automatic fallback to local embedder on failure."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "text-embedding-3-small",
        dim: int = 256,
        timeout_seconds: float = 30.0,
        batch_size: int = 64,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim = dim
        self.timeout_seconds = timeout_seconds
        self.batch_size = max(1, batch_size)
        self._client = AsyncOpenAI(api_key=api_key, base_url=self.base_url, timeout=timeout_seconds)
        self._fallback = LocalHashedNGramEmbeddingProvider(dim=dim)

    async def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        sanitized = [t.strip()[:8000] if t and t.strip() else " " for t in texts]
        vectors: List[np.ndarray] = []
        try:
            for i in range(0, len(sanitized), self.batch_size):
                batch = sanitized[i : i + self.batch_size]
                resp = await self._client.embeddings.create(model=self.model, input=batch)
                ordered = sorted(resp.data, key=lambda item: item.index)
                for item in ordered:
                    vectors.append(np.asarray(item.embedding, dtype=np.float32))
            mat = np.vstack(vectors)
            self.dim = int(mat.shape[1])
            return _l2_normalize_rows(mat)
        except Exception as exc:
            logger.warning("Remote embedding API failed (%s); falling back to local hashed embedder.", exc)
            return self._fallback.embed_texts_sync(sanitized)


def build_embedding_provider(settings: RSISettings) -> EmbeddingProvider:
    """Create remote embedding provider when configured, else zero-dependency local fallback."""
    api_key = settings.effective_embedding_api_key()
    if settings.embedding_base_url.strip() and api_key.strip():
        return OpenAICompatibleEmbeddingProvider(
            api_key=api_key,
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
            dim=settings.embedding_dim,
            timeout_seconds=settings.embedding_timeout_seconds,
        )
    return LocalHashedNGramEmbeddingProvider(dim=settings.embedding_dim)
