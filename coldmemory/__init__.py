"""ColdMemory — memoria jerárquica en tres capas para agentes LLM.

Capas: Contexto (caliente) <-> RAM (tibia) <-> SSD (fría).
Ver memory.md para el diseño completo.
"""

from .schema import SCHEMA_VERSION, init_db
from .pipeline import MemoryPipeline, Metrics, TieredMemoryConfig, WarmNode

__all__ = [
    "SCHEMA_VERSION",
    "init_db",
    "MemoryPipeline",
    "Metrics",
    "TieredMemoryConfig",
    "WarmNode",
]