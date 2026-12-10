# ColdMemory

Memoria jerárquica en tres capas para agentes LLM: **Contexto (caliente) ↔ RAM
(tibia) ↔ SSD (fría)**. El diseño completo está en [memory.md](memory.md).

## Estructura

```
coldmemory/
  schema.py     Esquema SQLite v2 (WAL, columnas generadas, FTS5, migraciones)
  pipeline.py   WarmNode, TieredMemoryConfig, Metrics, MemoryPipeline
tests/
  test_pipeline.py   Invariantes: desalojo, presupuesto caliente, grafo, persistencia
```

## Uso

```python
from coldmemory import MemoryPipeline, TieredMemoryConfig, init_db
import sqlite3

conn = sqlite3.connect("memory.db")
init_db(conn)                      # crea el esquema v2 si la base es nueva
conn.close()

pipeline = MemoryPipeline("memory.db", TieredMemoryConfig())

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

## Tests

```
python -m pytest tests/
```

## Requisitos

- Python ≥ 3.10
- SQLite ≥ 3.31 (columnas generadas) con FTS5 — el `sqlite3` estándar de
  CPython incluye ambos.