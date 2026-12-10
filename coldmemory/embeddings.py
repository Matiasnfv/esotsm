"""Embeddings para recuperación híbrida (fase 2 del diseño).

Contrato: cualquier objeto con `dim: int` y `embed(texts) -> list[list[float]]`
sirve de embedder. Dos implementaciones:

- `FastEmbedEmbedder`: ONNX vía fastembed (default: MiniLM multilingüe,
  384 dims, funciona con español e inglés).
- `HashingEmbedder`: fallback determinista sin descargas (bolsa de palabras +
  trigramas de caracteres con hashing). No es semántico, pero es testeable
  offline y da similitud léxica razonable.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class FastEmbedEmbedder:
    """Embedder ONNX vía fastembed. La descarga del modelo (~120 MB) ocurre
    al primer uso y queda cacheada por fastembed."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None
        self.dim: int | None = None

    def _ensure_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
            probe = next(iter(self._model.embed(["probe"])))
            self.dim = len(probe)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure_model()
        return [list(map(float, v)) for v in model.embed(texts)]


class HashingEmbedder:
    """Embedding determinista por hashing (fallback offline).

    Combina palabras unigramas y trigramas de caracteres; cada feature se
    acumula en su dimensión hash con signo determinista. L2-normalizado, así
    que el coseno mide solapamiento léxico.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim
        self._word_re = re.compile(r"\w+", re.UNICODE)

    def _features(self, text: str):
        text = text.lower()
        for word in self._word_re.findall(text):
            yield word, 1.0
        padded = f"  {text}  "
        for i in range(len(padded) - 2):
            yield padded[i : i + 3], 0.5

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for feature, weight in self._features(text):
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                slot = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[slot] += sign * weight
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0:
                vec = [v / norm for v in vec]
            out.append(vec)
        return out


def create_embedder(kind: str = "auto") -> Embedder | None:
    """Fabrica un embedder según `kind`:

    - "auto": FastEmbedEmbedder si fastembed importa; si no, HashingEmbedder.
    - "fastembed": FastEmbedEmbedder (error si no está disponible).
    - "hash": HashingEmbedder.
    - "none"/None: sin embeddings (recuperación solo exacta + FTS5).
    """
    if kind in (None, "none"):
        return None
    if kind in ("auto", "fastembed"):
        try:
            import fastembed  # noqa: F401

            return FastEmbedEmbedder()
        except ImportError:
            if kind == "fastembed":
                raise
    return HashingEmbedder()