"""Demo de ColdMemory: simulación del ciclo de turnos de un agente.

No necesita un LLM real: simula las keywords que un agente extraería de cada
prompt y muestra cómo la memoria jerárquica elige qué inyectar en el contexto.

Uso:
    python demo.py
"""

from coldmemory import MemoryPipeline, TieredMemoryConfig, init_db
import os
import sqlite3
import sys
import tempfile

# Consolas de Windows: forzar UTF-8 para que las tildes se vean bien.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DB = os.path.join(tempfile.mkdtemp(), "demo_memory.db")

# ---------------------------------------------------------------- ingestión
conn = sqlite3.connect(DB)
init_db(conn)
conn.close()

pipeline = MemoryPipeline(DB, TieredMemoryConfig(
    max_hot_tokens=600,
    coaccess_min_count=2,  # umbral bajo para que la demo muestre el aprendizaje
))

pipeline.upsert_node(
    "beta", "anchor", "Proyecto Beta",
    "App interna de gestión de pedidos. Equipo de 5, deadline Q2.",
)
pipeline.upsert_node(
    "auth", "concept", "Autenticación",
    "Login con JWT + refresh token. El middleware valida en cada request.",
)
pipeline.upsert_node(
    "jwt", "leaf", "JWT",
    "Tokens firmados HS256, expiran en 15 min. Refresh en httpOnly cookie.",
    full_content="Implementación: access token en memoria del cliente, "
                 "refresh token en cookie httpOnly SameSite=Strict. "
                 "Rotación en cada refresh. Revocación por denylist en Redis.",
)
pipeline.upsert_node(
    "db", "concept", "Base de datos",
    "Postgres 16, migraciones con Alembic, backups diarios.",
)
pipeline.upsert_node(
    "postgres", "leaf", "Postgres",
    "Instancia única con pool de 20 conexiones.",
    full_content="Postgres 16.4, pool pgbouncer en modo transaction, "
                 "backups WAL-G cada 6 horas, retención 30 días.",
)
pipeline.upsert_node(
    "deploy", "leaf", "Despliegue",
    "CI/CD con GitHub Actions a ECS.",
    full_content="Pipeline: tests -> build imagen -> push ECR -> "
                 "task definition nueva -> rollout blue/green.",
)
pipeline.add_edge("beta", "auth", "tiene_modulo", 0.8)
pipeline.add_edge("beta", "db", "tiene_modulo", 0.8)
pipeline.add_edge("auth", "jwt", "depende_de", 0.9)
pipeline.add_edge("db", "postgres", "depende_de", 0.9)
pipeline.add_alias("auth", "login")
pipeline.add_alias("postgres", "base de datos")

print("=" * 70)
print("BASE CONOCIMIENTO: 6 nodos, 4 aristas, 2 alias")
print("=" * 70)

# ------------------------------------------------------- simulación turnos
turns = [
    ["login"],                          # turno 1: términos nuevos -> promoción
    ["jwt", "token"],                  # turno 2: profundiza en auth
    ["despliegue"],                    # turno 3: cambia de tema
    ["despliegue", "postgres"],        # turno 4: deploy + db juntos
    ["despliegue", "postgres"],        # turno 5: co-acceso se acumula
]

for i, keywords in enumerate(turns, 1):
    print(f"\n--- TURNO {i}: keywords {keywords} ---")
    pipeline.promote_from_ssd(keywords)
    hot = pipeline.build_hot_context(keywords)
    print(f"  RAM (tibia): {sorted(pipeline.warm_nodes)}")
    print(f"  CONTEXTO (caliente, {pipeline.metrics.hot_tokens_used} tokens):")
    for node in hot:
        content = (node.full_content or node.summary)[:60]
        print(f"    [{node.node_type}] {node.label}: {content}...")
    pipeline.cool_down_turn()

# ------------------------------------------------- aprendizaje de aristas
print("\n" + "=" * 70)
print("APRENDIZAJE DE ARISTAS (fase 3)")
print("=" * 70)
rows = pipeline.conn.execute(
    "SELECT left_id, right_id, count FROM coaccess_stats ORDER BY count DESC"
).fetchall()
for r in rows:
    print(f"  co-acceso {r['left_id']} <-> {r['right_id']}: {r['count']}")
learned = pipeline.conn.execute(
    "SELECT source_id, target_id, relation, weight FROM edges "
    "WHERE relation = 'co_usado'"
).fetchall()
if learned:
    for r in learned:
        print(f"  ARISTA APRENDIDA: {r['source_id']} -> {r['target_id']} "
              f"({r['relation']}, peso {r['weight']:.2f})")
else:
    print("  (aún no se superó el umbral de co-acceso)")

# ------------------------------------------------------------- métricas
print("\n" + "=" * 70)
print("MÉTRICAS Y COMPACTACIÓN")
print("=" * 70)
stats = pipeline.stats()
for key in ("promotions", "seeds_exact", "seeds_fts", "hot_tokens_used",
            "evictions", "learned_edges", "compactions"):
    print(f"  {key}: {stats[key]}")

report = pipeline.compact()
print(f"\n  compact(): {report}")
pipeline.close()
print(f"\nDemo completada. BD temporal: {DB}")