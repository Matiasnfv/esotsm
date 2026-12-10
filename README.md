# ColdMemory

Memoria jerárquica en tres capas para agentes LLM: **Contexto (caliente) ↔ RAM
(tibia) ↔ SSD (fría)**. El diseño completo está en [memory.md](memory.md).

## Estructura

```
coldmemory/
  schema.py     Esquema SQLite v3 (WAL, columnas generadas, FTS5, co-acceso, migraciones)
  pipeline.py   WarmNode, TieredMemoryConfig, Metrics, MemoryPipeline
  tokens.py     Estimación de tokens (tiktoken cl100k_base + fallback)
  embeddings.py Embedders (fastembed/ONNX multilingüe, hashing offline)
tests/
  test_pipeline.py    Invariantes: desalojo, presupuesto caliente, grafo, persistencia
  test_embeddings.py  Tokens, embeddings, recuperación híbrida RRF
  test_coaccess.py    Aprendizaje de aristas por co-acceso (fase 3)
  test_compact.py     Compactación: huérfanos, WAL checkpoint, FK (fase 4)
```

## Uso

```python
from coldmemory import MemoryPipeline, TieredMemoryConfig, create_embedder, init_db
import sqlite3

conn = sqlite3.connect("memory.db")
init_db(conn)                      # crea el esquema v3 si la base es nueva
conn.close()

# Sin embedder: recuperación exacta + FTS5.
# Con embedder (fase 2): además búsqueda vectorial y fusión RRF.
pipeline = MemoryPipeline(
    "memory.db",
    TieredMemoryConfig(),
    embedder=create_embedder("fastembed"),   # "auto" | "hash" | "none"
)

# Ingesta
pipeline.upsert_node("proj-x", "anchor", "Proyecto X", "contexto del proyecto")
pipeline.upsert_node("dep-a", "leaf", "Dependencia A",
                     "resumen", "contenido completo...")
pipeline.add_edge("proj-x", "dep-a", "depende_de", 0.8)
pipeline.add_alias("dep-a", "librería A")

# Por turno:
pipeline.promote_from_ssd(["proyecto x"])          # caché miss -> trae vecindario
context_nodes = pipeline.build_hot_context(["dependencia"])  # llena max_hot_tokens
prompt_parts = [n.full_content or n.summary for n in context_nodes]
pipeline.cool_down_turn()                           # decaimiento + flush periódico

pipeline.stats()      # métricas para ajustar los pesos de scoring
pipeline.close()      # vuelca estado pendiente y cierra
```

Mantenimiento (fase 4): `pipeline.compact()` purga huérfanos, consolidada el
WAL y re-normaliza pesos; `pipeline.delete_node(id)` borra nodos (las FK
activas limpian aristas y aliases en cascade).

## Tests

```
python -m pytest tests/
```

## Requisitos

- Python ≥ 3.10
- SQLite ≥ 3.31 (columnas generadas) con FTS5 — el `sqlite3` estándar de
  CPython incluye ambos.
- Opcionales para la fase 2 (embeddings): `sqlite-vec` y `fastembed`. Sin
  ellos, el pipeline funciona con recuperación exacta + FTS5.
- `tiktoken` para conteo exacto de tokens; sin él, heurística de fallback.