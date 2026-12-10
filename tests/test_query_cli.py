"""Tests del CLI de consulta/almacenamiento y de la migración v3 -> v4."""

import sqlite3

import pytest

from coldmemory import MemoryPipeline, TieredMemoryConfig, init_db
from coldmemory.query import _recall, _remember
from coldmemory.schema import SCHEMA_VERSION, create_schema, init_db as _init


@pytest.fixture
def db_path(tmp_path):
    conn = sqlite3.connect(tmp_path / "mem.db")
    init_db(conn)
    conn.close()
    return str(tmp_path / "mem.db")


def test_remember_then_recall(db_path):
    p = MemoryPipeline(db_path)
    assert _remember(p, "El rollback del despliegue tarda dos minutos",
                     "Rollback", "leaf") == 0
    assert _recall(p, "cuanto tarda el rollback", top=3) == 0
    p.close()


def test_remember_dedupes_by_content_hash(db_path):
    p = MemoryPipeline(db_path)
    _remember(p, "dato duplicado", "Dato", "leaf")
    _remember(p, "dato duplicado", "Dato", "leaf")
    count = p.conn.execute(
        "SELECT COUNT(*) FROM nodes WHERE id LIKE 'nota-%'"
    ).fetchone()[0]
    assert count == 1
    p.close()


def test_recall_without_memory_returns_1(db_path):
    p = MemoryPipeline(db_path)
    assert _recall(p, "pregunta sin memoria", top=3) == 1
    p.close()


def test_schema_v4_is_current(db_path):
    conn = sqlite3.connect(db_path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 4
    conn.close()


def test_fts_indexes_full_content(db_path):
    # Un término que solo aparece en full_content debe encontrarse (v4).
    p = MemoryPipeline(db_path)
    p.upsert_node(
        "n1", "leaf", "Titulo generico", "resumen generico",
        full_content="aqui se menciona zafir entre cebras",
    )
    p.promote_from_ssd(["zafir"])
    assert "n1" in p.warm_nodes
    p.close()


def test_migration_v3_to_v4(tmp_path):
    # Crear una BD v3 (FTS sin full_content) y migrarla.
    path = str(tmp_path / "v3.db")
    conn = sqlite3.connect(path)
    create_schema(conn)
    conn.execute("INSERT INTO nodes VALUES ('a','leaf','Alpha','resumen',"
                 "'contenido con termino unico xkqz',10,0.5,0,0,0,0)")
    conn.commit()
    # Rebajar a v3: reconstruir nodes_fts sin full_content y marcar versión.
    conn.executescript("""
        DROP TRIGGER nodes_ai; DROP TRIGGER nodes_ad; DROP TRIGGER nodes_au;
        DROP TABLE nodes_fts;
        CREATE VIRTUAL TABLE nodes_fts USING fts5 (
            label, summary, content = 'nodes', content_rowid = 'rowid',
            tokenize = 'unicode61 remove_diacritics 2');
        INSERT INTO nodes_fts(rowid, label, summary)
            SELECT rowid, label, summary FROM nodes;
        PRAGMA user_version = 3;
    """)
    conn.commit()
    conn.close()

    conn = sqlite3.connect(path)
    _init(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 4
    p = MemoryPipeline(path)
    p.promote_from_ssd(["xkqz"])
    assert "a" in p.warm_nodes  # el término vive solo en full_content
    p.close()