"""ColdMemory — memoria jerárquica en tres capas para agentes LLM.

Capas: Contexto (caliente) <-> RAM (tibia) <-> SSD (fría).
Ver memory.md para el diseño completo.
"""

from .schema import SCHEMA_VERSION, init_db
from .pipeline import MemoryPipeline, Metrics, TieredMemoryConfig, WarmNode
from .tokens import estimate_tokens
from .embeddings import (
    Embedder,
    FastEmbedEmbedder,
    HashingEmbedder,
    create_embedder,
)
from .agent import (
    AgentTurn,
    MemoryAgent,
    MockLLM,
    OpenAICompatibleLLM,
    extract_keywords,
)

__all__ = [
    "SCHEMA_VERSION",
    "init_db",
    "MemoryPipeline",
    "Metrics",
    "TieredMemoryConfig",
    "WarmNode",
    "estimate_tokens",
    "Embedder",
    "FastEmbedEmbedder",
    "HashingEmbedder",
    "create_embedder",
    "AgentTurn",
    "MemoryAgent",
    "MockLLM",
    "OpenAICompatibleLLM",
    "extract_keywords",
]