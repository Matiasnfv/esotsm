"""Demo del agente con memoria ColdMemory.

Offline (default): usa MockLLM, no necesita claves ni red.
Live: define COLDMEMORY_LLM_MODEL y la clave del proveedor, por ejemplo:

    $env:COLDMEMORY_LLM_MODEL = "llama-3.3-70b-versatile"
    $env:COLDMEMORY_API_KEY   = "gsk_..."          # clave de Groq
    $env:COLDMEMORY_BASE_URL  = "https://api.groq.com/openai/v1"
    python agent_demo.py

También funciona con Ollama local:
    $env:COLDMEMORY_LLM_MODEL = "llama3.2"
    $env:COLDMEMORY_BASE_URL  = "http://localhost:11434/v1"
    python agent_demo.py
"""

import os
import sqlite3
import sys
import tempfile

from coldmemory import (
    MemoryAgent,
    MemoryPipeline,
    MockLLM,
    OpenAICompatibleLLM,
    TieredMemoryConfig,
    init_db,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DB = os.path.join(tempfile.mkdtemp(), "agent_demo.db")


def build_llm():
    model = os.environ.get("COLDMEMORY_LLM_MODEL")
    if not model:
        print("(sin COLDMEMORY_LLM_MODEL: usando MockLLM offline)\n")
        return MockLLM()
    return OpenAICompatibleLLM(
        model=model,
        api_key=os.environ.get("COLDMEMORY_API_KEY"),
        base_url=os.environ.get("COLDMEMORY_BASE_URL", "https://api.openai.com/v1"),
    )


def main():
    conn = sqlite3.connect(DB)
    init_db(conn)
    conn.close()

    pipeline = MemoryPipeline(DB, TieredMemoryConfig(max_hot_tokens=1200))

    # Base de conocimiento de ejemplo (en uso real: ingesta desde tus docs).
    pipeline.upsert_node(
        "falcon", "anchor", "Proyecto Falcón",
        "App de logística interna. Equipo de 4, deadline en marzo.",
    )
    pipeline.upsert_node(
        "falcon-auth", "concept", "Autenticación Falcón",
        "Login con JWT, refresh rotativo, sin SSO todavía.",
    )
    pipeline.upsert_node(
        "falcon-deploy", "leaf", "Despliegue Falcón",
        "ECS blue/green vía GitHub Actions.",
        full_content="El despliegue de Falcón usa GitHub Actions: tests, "
                     "imagen Docker, push a ECR y rollout blue/green sobre "
                     "ECS. El rollback toma ~2 minutos vía recorte de tráfico.",
    )
    pipeline.upsert_node(
        "falcon-db", "leaf", "Base de datos Falcón",
        "Postgres 16 con Alembic.",
        full_content="Postgres 16.4 administrado por RDS. Migraciones con "
                     "Alembic en cada deploy. Backups automáticos con retención "
                     "de 30 días.",
    )
    pipeline.add_edge("falcon", "falcon-auth", "tiene_modulo", 0.8)
    pipeline.add_edge("falcon", "falcon-deploy", "tiene_modulo", 0.8)
    pipeline.add_edge("falcon", "falcon-db", "tiene_modulo", 0.8)
    pipeline.add_alias("falcon-auth", "login falcon")

    agent = MemoryAgent(pipeline, build_llm())

    questions = [
        "¿cómo va el despliegue del Proyecto Falcón?",
        "¿y la base de datos, qué motor usan?",
        "¿quién es el CEO de Anthropic?",  # pregunta sin memoria: debe decirlo
    ]

    for i, question in enumerate(questions, 1):
        print("=" * 70)
        print(f"TURNO {i}: {question}")
        print("=" * 70)
        turn = agent.ask(question)
        print(f"  keywords: {turn.keywords}")
        print(f"  contexto caliente: {[n.label for n in turn.context_nodes]}")
        print(f"  RAM: {sorted(pipeline.warm_nodes)}")
        print(f"\n  RESPUESTA:\n  {turn.answer}\n")

    stats = pipeline.stats()
    print("=" * 70)
    print("MÉTRICAS FINALES")
    print("=" * 70)
    for key in ("promotions", "seeds_exact", "seeds_fts", "seeds_vector",
                "hot_tokens_used", "learned_edges"):
        print(f"  {key}: {stats[key]}")
    pipeline.close()


if __name__ == "__main__":
    main()