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
  agent.py      MemoryAgent: keywords -> memoria -> LLM (OpenAI-compatible + mock)
  ingest.py     Ingesta markdown/texto -> anchor + chunks, con CLI
tests/
  test_pipeline.py    Invariantes: desalojo, presupuesto caliente, grafo, persistencia
  test_embeddings.py  Tokens, embeddings, recuperación híbrida RRF
  test_coaccess.py    Aprendizaje de aristas por co-acceso (fase 3)
  test_compact.py     Compactación: huérfanos, WAL checkpoint, FK (fase 4)
  test_agent.py       Integración agente + memoria
  test_ingest.py      Ingesta de documentos: chunks, idempotencia, troceo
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

## Agente con memoria

`coldmemory.agent` conecta la memoria con un LLM real. El agente recibe un
callable `llm(messages) -> str`, así que cualquier endpoint sirve:

```python
from coldmemory import MemoryAgent, MemoryPipeline, OpenAICompatibleLLM

llm = OpenAICompatibleLLM(
    model="llama-3.3-70b-versatile",
    api_key="gsk_...",
    base_url="https://api.groq.com/openai/v1",  # OpenAI, Groq, DeepSeek,
)                                              # Ollama /v1, LM Studio...

agent = MemoryAgent(MemoryPipeline("memory.db"), llm)
turn = agent.ask("¿cómo va el despliegue del Proyecto Falcón?")
print(turn.answer)
# turn.keywords, turn.context_nodes muestran qué memoria se usó
```

Cada turno: extracción heurística de keywords → promoción desde SSD →
contexto caliente inyectado en el system prompt → LLM → historial → enfriamiento.
`MockLLM` permite probar todo offline (ver `agent_demo.py`).

Demo en vivo:

```
python agent_demo.py                 # offline con MockLLM
$env:COLDMEMORY_LLM_MODEL = "..."    # + COLDMEMORY_API_KEY / COLDMEMORY_BASE_URL
python agent_demo.py                 # contra el proveedor real
```

## Ingesta de documentos

`coldmemory.ingest` convierte markdown/texto plano en nodos del grafo: un
`anchor` por documento y un `leaf` por sección/chunk, unidos por aristas
`contiene`. La ingestión es idempotente por documento (al re-ingestar se
reemplazan los chunks anteriores, sin duplicados).

```
python -m coldmemory.ingest ruta/a/docs --db memory.db
python -m coldmemory.ingest doc1.md doc2.txt --chunk-tokens 250 --embedder auto
```

Los chunks quedan conectados al grafo por el anchor; las asociaciones entre
chunks las aprende el co-acceso (fase 3) a medida que el agente los usa.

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