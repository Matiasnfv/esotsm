"""Estimación de tokens para el presupuesto de contexto caliente.

Usa tiktoken (cl100k_base, el tokenizer de GPT-4/GPT-3.5) cuando está
disponible; si no, cae a una heurística documentada. La primera llamada
tiktoken descarga el vocabulario (~2 MB) y lo cachea.
"""

from __future__ import annotations

import math

try:  # pragma: no cover - depende del entorno
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None  # type: ignore[assignment]

_encoder = None
_encoder_failed = False

# Rango aproximado de CJK (un carácter ~ un token) para el fallback.
def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def _get_encoder():
    global _encoder, _encoder_failed
    if _encoder_failed:
        return None
    if _encoder is None:
        try:
            import tiktoken as _tt

            _encoder = _tt.get_encoding("cl100k_base")
        except Exception:
            # Sin red o sin paquete: modo heurístico permanente.
            _encoder_failed = True
    return _encoder


def estimate_tokens(text: str | None) -> int:
    """Tokens estimados de `text`.

    - Con tiktoken: conteo exacto del codificador cl100k_base.
    - Fallback: caracteres CJK cuentan ~1 token; el resto ~4 chars/token
      (mínimo 1 si hay texto).
    """
    if not text:
        return 0
    enc = _get_encoder()
    if enc is not None:
        try:
            return len(enc.encode(text))
        except Exception:
            pass
    cjk = sum(1 for ch in text if _is_cjk(ch))
    rest = len(text) - cjk
    return max(1, cjk + math.ceil(rest / 4))