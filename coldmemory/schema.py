"""Esquema SQLite (capa fría) y migraciones de ColdMemory.

Versión de esquema 2:
- Columnas generadas normalizadas (label_lc, alias_lc) para búsquedas que
  usan índices (LOWER() en el WHERE no los usa).
- weight_updated_at para el decaimiento exponencial de base_weight.
- Índice de aristas en ambas direcciones.
- Tablas FTS5 con triggers sincronizados (remove_diacritics).

Versión 3:
- coaccess_stats: contador de co-acceso por par de nodos (fase 3, aprendizaje
  de aristas). Pares normalizados con left_id < right_id.
"""

from __future__ import annotations

import sqlite3

SCHEMA_VERSION = 4

_PRAGMAS = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous  = NORMAL;
PRAGMA busy_timeout = 5000;
"""

_CORE_DDL = """
-- Nodos del grafo (conceptos, anclas de dominio y hojas)
CREATE TABLE nodes (
    id                TEXT PRIMARY KEY,
    node_type         TEXT NOT NULL CHECK (node_type IN ('anchor', 'concept', 'leaf')),
    label             TEXT NOT NULL,
    label_lc          TEXT GENERATED ALWAYS AS (lower(label)) STORED,
    summary           TEXT NOT NULL,
    full_content      TEXT,
    token_cost        INTEGER NOT NULL,
    base_weight       REAL NOT NULL DEFAULT 0.5,
    access_count      INTEGER NOT NULL DEFAULT 0,
    last_accessed_at  INTEGER NOT NULL,
    weight_updated_at INTEGER NOT NULL,
    is_archived       INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX idx_nodes_label_lc ON nodes(label_lc);
CREATE INDEX idx_nodes_weight   ON nodes(base_weight DESC, last_accessed_at DESC);

-- Alias/sinónimos. SQLite no admite columnas generadas en la PK: la PK va
-- sobre (alias, node_id) y un índice único sobre (alias_lc, node_id) cubre
-- la búsqueda exacta normalizada.
CREATE TABLE node_aliases (
    alias             TEXT NOT NULL,
    alias_lc          TEXT GENERATED ALWAYS AS (lower(alias)) STORED,
    node_id           TEXT NOT NULL,
    PRIMARY KEY (alias, node_id),
    FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX idx_aliases_lc ON node_aliases(alias_lc, node_id);

-- Aristas dirigidas y ponderadas
CREATE TABLE edges (
    source_id     TEXT NOT NULL,
    target_id     TEXT NOT NULL,
    relation      TEXT NOT NULL,
    weight        REAL NOT NULL DEFAULT 0.5,
    last_used_at  INTEGER NOT NULL,
    PRIMARY KEY (source_id, target_id, relation),
    FOREIGN KEY (source_id) REFERENCES nodes(id) ON DELETE CASCADE,
    FOREIGN KEY (target_id) REFERENCES nodes(id) ON DELETE CASCADE
);

-- Índices en ambas direcciones: la promoción recorre el grafo en los dos sentidos.
CREATE INDEX idx_edges_source ON edges(source_id, weight DESC, last_used_at DESC);
CREATE INDEX idx_edges_target ON edges(target_id, weight DESC, last_used_at DESC);
"""

_FTS_DDL = """
CREATE VIRTUAL TABLE nodes_fts USING fts5 (
    label, summary, full_content,
    content = 'nodes', content_rowid = 'rowid',
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TRIGGER nodes_ai AFTER INSERT ON nodes BEGIN
    INSERT INTO nodes_fts(rowid, label, summary, full_content)
    VALUES (new.rowid, new.label, new.summary, new.full_content);
END;

CREATE TRIGGER nodes_ad AFTER DELETE ON nodes BEGIN
    INSERT INTO nodes_fts(nodes_fts, rowid, label, summary, full_content)
    VALUES ('delete', old.rowid, old.label, old.summary, old.full_content);
END;

CREATE TRIGGER nodes_au AFTER UPDATE OF label, summary, full_content ON nodes BEGIN
    INSERT INTO nodes_fts(nodes_fts, rowid, label, summary, full_content)
    VALUES ('delete', old.rowid, old.label, old.summary, old.full_content);
    INSERT INTO nodes_fts(rowid, label, summary, full_content)
    VALUES (new.rowid, new.label, new.summary, new.full_content);
END;

CREATE VIRTUAL TABLE aliases_fts USING fts5 (
    alias,
    content = 'node_aliases', content_rowid = 'rowid',
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TRIGGER aliases_ai AFTER INSERT ON node_aliases BEGIN
    INSERT INTO aliases_fts(rowid, alias) VALUES (new.rowid, new.alias);
END;

CREATE TRIGGER aliases_ad AFTER DELETE ON node_aliases BEGIN
    INSERT INTO aliases_fts(aliases_fts, rowid, alias)
    VALUES ('delete', old.rowid, old.alias);
END;
"""

_COACCESS_DDL = """
-- Fase 3: estadísticas de co-acceso para aprender aristas.
-- Pares normalizados (left_id < right_id).
CREATE TABLE coaccess_stats (
    left_id   TEXT NOT NULL,
    right_id  TEXT NOT NULL,
    count     INTEGER NOT NULL DEFAULT 0,
    last_at   INTEGER NOT NULL,
    PRIMARY KEY (left_id, right_id),
    FOREIGN KEY (left_id) REFERENCES nodes(id) ON DELETE CASCADE,
    FOREIGN KEY (right_id) REFERENCES nodes(id) ON DELETE CASCADE
);
"""


def create_schema(conn: sqlite3.Connection) -> None:
    """Crea el esquema v4 completo (base de datos nueva)."""
    conn.executescript(_PRAGMAS + _CORE_DDL + _FTS_DDL + _COACCESS_DDL)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()


# v3 -> v4: nodes_fts pasa a indexar también full_content (recall de términos
# que solo aparecen en el cuerpo de los nodos). Se reconstruye la tabla FTS.
_MIGRATE_V3_TO_V4 = """
DROP TRIGGER IF EXISTS nodes_ai;
DROP TRIGGER IF EXISTS nodes_ad;
DROP TRIGGER IF EXISTS nodes_au;
DROP TABLE IF EXISTS nodes_fts;
CREATE VIRTUAL TABLE nodes_fts USING fts5 (
    label, summary, full_content,
    content = 'nodes', content_rowid = 'rowid',
    tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TRIGGER nodes_ai AFTER INSERT ON nodes BEGIN
    INSERT INTO nodes_fts(rowid, label, summary, full_content)
    VALUES (new.rowid, new.label, new.summary, new.full_content);
END;
CREATE TRIGGER nodes_ad AFTER DELETE ON nodes BEGIN
    INSERT INTO nodes_fts(nodes_fts, rowid, label, summary, full_content)
    VALUES ('delete', old.rowid, old.label, old.summary, old.full_content);
END;
CREATE TRIGGER nodes_au AFTER UPDATE OF label, summary, full_content ON nodes BEGIN
    INSERT INTO nodes_fts(nodes_fts, rowid, label, summary, full_content)
    VALUES ('delete', old.rowid, old.label, old.summary, old.full_content);
    INSERT INTO nodes_fts(rowid, label, summary, full_content)
    VALUES (new.rowid, new.label, new.summary, new.full_content);
END;
INSERT INTO nodes_fts(rowid, label, summary, full_content)
    SELECT rowid, label, summary, full_content FROM nodes;
"""


def init_db(conn: sqlite3.Connection) -> sqlite3.Connection:
    """Inicializa o valida la base de datos según PRAGMA user_version.

    - user_version = 0: crea el esquema v4 desde cero.
    - user_version = 2: migración a v3 (agrega coaccess_stats).
    - user_version = 3: migración a v4 (FTS indexa full_content).
    - user_version = SCHEMA_VERSION: no-op.
    - cualquier otra versión intermedia: error explícito (migración
      forward-only pendiente) para no corruptar datos.
    """
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version == 0:
        create_schema(conn)
    elif version == 2:
        conn.executescript(_COACCESS_DDL)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()
    elif version == 3:
        conn.executescript(_MIGRATE_V3_TO_V4)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()
    elif version > SCHEMA_VERSION:
        raise RuntimeError(
            f"La base de datos (v{version}) es más nueva que este código (v{SCHEMA_VERSION})"
        )
    elif version < SCHEMA_VERSION:
        raise NotImplementedError(
            f"Migración v{version} -> v{SCHEMA_VERSION} pendiente de implementar"
        )
    return conn