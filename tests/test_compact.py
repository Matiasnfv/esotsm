"""Tests de la fase 4: compactación de la capa fría."""

import sqlite3

import pytest

from coldmemory import HashingEmbedder, MemoryPipeline, TieredMemoryConfig, init_db


@pytest.fixture
def db_path(tmp_path):
    conn = sqlite3.connect(tmp_path / "mem.db")
    init_db(conn)
    conn.close()
    return str(tmp_path / "mem.db")


@pytest.fixture
def pipeline(db_path):
    p = MemoryPipeline(db_path)
    yield p
    p.close()


def orphanize_node(db_path, node_id):
    """Borra un nodo con FK apagadas desde una conexión cruda, dejando
    huerfanos en las tablas dependientes (simula migraciones/daños)."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
    conn.commit()
    conn.close()


def test_delete_node_cascades_aliases_and_edges(pipeline):
    pipeline.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    pipeline.upsert_node("b", "leaf", "Beta", "resumen b", "contenido b")
    pipeline.add_alias("a", "alfa")
    pipeline.add_edge("a", "b", "depende_de", 0.6)
    pipeline.delete_node("a")
    aliases = pipeline.conn.execute(
        "SELECT COUNT(*) FROM node_aliases WHERE node_id = 'a'").fetchone()[0]
    edges = pipeline.conn.execute(
        "SELECT COUNT(*) FROM edges WHERE source_id = 'a' OR target_id = 'a'"
    ).fetchone()[0]
    assert aliases == 0
    assert edges == 0


def test_foreign_keys_enforced(pipeline):
    # Con FK activas, una arista hacia un nodo inexistente debe fallar.
    with pytest.raises(sqlite3.IntegrityError):
        pipeline.conn.execute(
            "INSERT INTO edges (source_id, target_id, relation, weight, last_used_at) "
            "VALUES ('fantasma', 'otro_fantasma', 'x', 0.5, 0)"
        )


def test_orphan_aliases_purged(pipeline, db_path):
    pipeline.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    pipeline.add_alias("a", "alfa")
    orphanize_node(db_path, "a")  # deja el alias huérfano
    report = pipeline.compact()
    assert report["orphan_aliases"] == 1
    remaining = pipeline.conn.execute(
        "SELECT COUNT(*) FROM node_aliases").fetchone()[0]
    assert remaining == 0


def test_orphan_coaccess_purged(pipeline, db_path):
    pipeline.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    pipeline.upsert_node("b", "leaf", "Beta", "resumen b", "contenido b")
    pipeline.conn.execute(
        "INSERT INTO coaccess_stats (left_id, right_id, count, last_at) "
        "VALUES ('a', 'b', 4, 0)")
    pipeline.conn.commit()
    orphanize_node(db_path, "b")
    report = pipeline.compact()
    assert report["orphan_coaccess"] == 1


def test_orphan_embeddings_purged(db_path):
    # vec0 no soporta FK: borrar un nodo deja su embedding huérfano.
    p = MemoryPipeline(db_path, embedder=HashingEmbedder())
    p.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    p.upsert_node("b", "leaf", "Beta", "resumen b", "contenido b")
    p.delete_node("a")
    report = p.compact()
    assert report["orphan_embeddings"] == 1
    remaining = p.conn.execute(
        "SELECT COUNT(*) FROM node_embeddings").fetchone()[0]
    assert remaining == 1  # solo sobrevive 'b'
    p.close()


def test_weights_clamped(pipeline):
    pipeline.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    pipeline.conn.execute(
        "UPDATE nodes SET base_weight = 1.7 WHERE id = 'a'")
    pipeline.conn.commit()
    report = pipeline.compact()
    assert report["weights_clamped"] == 1
    weight = pipeline.conn.execute(
        "SELECT base_weight FROM nodes WHERE id = 'a'").fetchone()[0]
    assert weight == 1.0


def test_wal_checkpoint_report(pipeline):
    pipeline.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    report = pipeline.compact()
    wal = report["wal_checkpoint"]
    assert wal["busy"] == 0
    assert "log_frames" in wal and "checkpointed_frames" in wal
    assert report["vacuum"] is False  # opt-in, apagado por defecto


def test_vacuum_opt_in(db_path):
    p = MemoryPipeline(db_path)
    p.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    report = p.compact(vacuum=True)
    assert report["vacuum"] is True
    p.close()


def test_compact_metrics_and_idempotence(pipeline):
    pipeline.upsert_node("a", "leaf", "Alpha", "resumen a", "contenido a")
    pipeline.compact()
    pipeline.compact()
    assert pipeline.stats()["compactions"] == 2
    # Segunda pasada sobre una BD ya limpia: cero huerfanos.
    report = pipeline.compact()
    assert report["orphan_aliases"] == 0
    assert report["orphan_coaccess"] == 0
    assert report["weights_clamped"] == 0