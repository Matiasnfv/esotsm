"""Tests de la fase 3: aprendizaje de aristas por co-acceso."""

import sqlite3

import pytest

from coldmemory import MemoryPipeline, TieredMemoryConfig, init_db


@pytest.fixture
def db_path(tmp_path):
    conn = sqlite3.connect(tmp_path / "mem.db")
    init_db(conn)
    conn.close()
    return str(tmp_path / "mem.db")


@pytest.fixture
def pipeline(db_path):
    cfg = TieredMemoryConfig(
        max_hot_tokens=5000,
        coaccess_min_count=2,  # umbral bajo para que los tests sean rápidos
    )
    p = MemoryPipeline(db_path, cfg)
    yield p
    p.close()


def run_turns(pipeline, terms, turns=2):
    """Simula turnos: promover por los términos y usar todo en contexto."""
    pipeline.promote_from_ssd(terms)
    for _ in range(turns):
        pipeline.build_hot_context([])
        pipeline.cool_down_turn()


def edges_between(pipeline, a, b):
    rows = pipeline.conn.execute(
        "SELECT relation, weight FROM edges "
        "WHERE (source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?)",
        (a, b, b, a),
    ).fetchall()
    return [(r["relation"], r["weight"]) for r in rows]


def test_coaccess_creates_edge(pipeline):
    pipeline.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    pipeline.upsert_node("b", "leaf", "Beta", "resumen b", "contenido b")
    run_turns(pipeline, ["alpha", "beta"], turns=2)
    found = edges_between(pipeline, "a", "b")
    assert len(found) == 1
    relation, weight = found[0]
    assert relation == "co_usado"
    assert weight == pytest.approx(pipeline.cfg.coaccess_initial_weight)


def test_no_edge_below_threshold(pipeline):
    # Umbral = 2; con un solo turno no se alcanza.
    pipeline.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    pipeline.upsert_node("b", "leaf", "Beta", "resumen b", "contenido b")
    run_turns(pipeline, ["alpha", "beta"], turns=1)
    assert edges_between(pipeline, "a", "b") == []


def test_existing_edge_not_duplicated(pipeline):
    pipeline.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    pipeline.upsert_node("b", "leaf", "Beta", "resumen b", "contenido b")
    pipeline.add_edge("b", "a", "depende_de", 0.7)  # arista manual en dirección inversa
    run_turns(pipeline, ["alpha", "beta"], turns=3)
    found = edges_between(pipeline, "a", "b")
    assert len(found) == 1
    assert found[0][0] == "depende_de"  # la existente no se pisa


def test_archived_nodes_skipped(pipeline):
    pipeline.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    pipeline.upsert_node("b", "leaf", "Beta", "resumen b", "contenido b")
    pipeline.conn.execute("UPDATE nodes SET is_archived = 1 WHERE id = 'b'")
    pipeline.conn.commit()
    # 'b' archivado no entra al contexto caliente; no hay par que registrar.
    run_turns(pipeline, ["alpha"], turns=3)
    assert edges_between(pipeline, "a", "b") == []


def test_learned_edge_participates_in_promotion(db_path):
    # Tras aprender la arista, sembrar por 'a' debe traer 'b' por expansión.
    conn = sqlite3.connect(db_path)
    init_db(conn)
    conn.close()
    p1 = MemoryPipeline(db_path, TieredMemoryConfig(
        max_hot_tokens=5000, coaccess_min_count=1))
    p1.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    p1.upsert_node("b", "leaf", "Beta", "resumen b", "contenido b")
    # 'c' existe pero es demasiado caro para entrar al contexto caliente:
    # nunca co-accesa, así que no debe aprender arista.
    p1.upsert_node("c", "leaf", "Gamma", "resumen c", "contenido c",
                   token_cost=99999)
    run_turns(p1, ["alpha", "beta"], turns=1)
    p1.close()

    p2 = MemoryPipeline(db_path, TieredMemoryConfig(max_hot_tokens=5000))
    p2.promote_from_ssd(["alpha"])
    assert "b" in p2.warm_nodes  # llegó por la arista co_usado aprendida
    assert "c" not in p2.warm_nodes  # 'c' no co-accesó con 'a'
    p2.close()


def test_coaccess_counts_persist_across_reopen(db_path):
    conn = sqlite3.connect(db_path)
    init_db(conn)
    conn.close()
    p1 = MemoryPipeline(db_path, TieredMemoryConfig(
        max_hot_tokens=5000, coaccess_min_count=5))
    p1.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    p1.upsert_node("b", "leaf", "Beta", "resumen b", "contenido b")
    run_turns(p1, ["alpha", "beta"], turns=2)
    p1.close()

    # Reapertura: los contadores sobreviven; al superar el umbral se aprende.
    p2 = MemoryPipeline(db_path, TieredMemoryConfig(
        max_hot_tokens=5000, coaccess_min_count=2))
    count = p2.conn.execute(
        "SELECT count FROM coaccess_stats WHERE left_id = 'a' AND right_id = 'b'"
    ).fetchone()[0]
    assert count == 2
    assert p2.learn_edges() == 1
    assert len(edges_between(p2, "a", "b")) == 1
    p2.close()


def test_learning_disabled(pipeline):
    pipeline.cfg.coaccess_learning = False
    pipeline.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    pipeline.upsert_node("b", "leaf", "Beta", "resumen b", "contenido b")
    run_turns(pipeline, ["alpha", "beta"], turns=3)
    rows = pipeline.conn.execute("SELECT COUNT(*) FROM coaccess_stats").fetchone()[0]
    assert rows == 0
    assert edges_between(pipeline, "a", "b") == []


def test_metrics_report_learned_edges(pipeline):
    pipeline.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    pipeline.upsert_node("b", "leaf", "Beta", "resumen b", "contenido b")
    run_turns(pipeline, ["alpha", "beta"], turns=2)
    assert pipeline.stats()["learned_edges"] == 1