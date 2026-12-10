# ColdMemory — Memoria jerárquica en tres capas

Sistema de memoria para agentes LLM con tres capas:

```
Contexto (Caliente)  ←→  RAM (Tibia)  ←→  SSD (Fría)
  prompt del LLM         working set       grafo persistente
  presupuesto: tokens    presupuesto:      SQLite WAL + FTS5
  (max_hot_tokens)       nodos             (+ embeddings, opcional)
```

- **Fría (SSD):** grafo completo en SQLite (nodos, aristas, alias), búsqueda por índice exacto y FTS5.
- **Tibia (RAM):** subgrafo activo (`working set`), con scoring de retención y desalojo (eviction) hacia SSD.
- **Caliente (Contexto):** subconjunto acotado por tokens seleccionado por densidad de utilidad, rearmado cada turno.

---

## 1. Esquema de datos (SSD — memoria fría persistente)

SQLite en modo WAL. Versión de esquema `3` (ver migraciones en §6).

```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous  = NORMAL;
PRAGMA busy_timeout = 5000;
PRAGMA user_version = 2;

-- Nodos del grafo (conceptos, anclas de dominio y hojas)
CREATE TABLE nodes (
    id                TEXT PRIMARY KEY,
    node_type         TEXT NOT NULL CHECK (node_type IN ('anchor', 'concept', 'leaf')),
    label             TEXT NOT NULL,
    -- Columna generada normalizada: las consultas filtran por label_lc
    -- y el índice la usa (LOWER(label) en el WHERE NO usa índices).
    label_lc          TEXT GENERATED ALWAYS AS (lower(label)) STORED,
    summary           TEXT NOT NULL,        -- versión compacta (RAM / vista rápida)
    full_content      TEXT,                 -- contenido completo (solo hojas; NULL en conceptos)
    token_cost        INTEGER NOT NULL,     -- tokens estimados (tiktoken cl100k_base; ver §1.3)
    base_weight       REAL NOT NULL DEFAULT 0.5,  -- importancia acumulada [0.0 - 1.0], decae con el tiempo
    access_count      INTEGER NOT NULL DEFAULT 0,
    last_accessed_at  INTEGER NOT NULL,     -- Unix timestamp
    weight_updated_at INTEGER NOT NULL,     -- Unix timestamp del último update de base_weight (para decay)
    is_archived        INTEGER NOT NULL DEFAULT 0  -- 1 = fría profunda (excluida de carga automática; se rehidrata si se la siembra)
);

CREATE INDEX idx_nodes_label_lc  ON nodes(label_lc);
CREATE INDEX idx_nodes_weight    ON nodes(base_weight DESC, last_accessed_at DESC);

-- Alias/sinónimos para entrada rápida al grafo.
-- SQLite no admite columnas generadas en la PK: la PK va sobre (alias, node_id)
-- y un índice único sobre (alias_lc, node_id) cubre la búsqueda exacta normalizada.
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
    relation      TEXT NOT NULL,       -- ej. 'depende_de', 'resuelve', 'pertenece_a', 'reemplaza_a'
    weight        REAL NOT NULL DEFAULT 0.5,  -- fuerza de asociación [0.0 - 1.0]
    last_used_at  INTEGER NOT NULL,
    PRIMARY KEY (source_id, target_id, relation),
    FOREIGN KEY (source_id) REFERENCES nodes(id) ON DELETE CASCADE,
    FOREIGN KEY (target_id) REFERENCES nodes(id) ON DELETE CASCADE
);

-- Índices en AMBAS direcciones: la promoción recorre el grafo en los dos sentidos.
CREATE INDEX idx_edges_source ON edges(source_id, weight DESC, last_used_at DESC);
CREATE INDEX idx_edges_target ON edges(target_id, weight DESC, last_used_at DESC);

-- Fase 3: estadísticas de co-acceso para aprender aristas.
-- Pares normalizados (left_id < right_id).
CREATE TABLE coaccess_stats (
    left_id   TEXT NOT NULL,
    right_id  TEXT NOT NULL,
    count     INTEGER NOT NULL DEFAULT 0,
    last_at   INTEGER NOT NULL,
    PRIMARY KEY (left_id, right_id),
    FOREIGN KEY (left_id)  REFERENCES nodes(id) ON DELETE CASCADE,
    FOREIGN KEY (right_id) REFERENCES nodes(id) ON DELETE CASCADE
);
```

### 1.1 Búsqueda textual (FTS5)

El match exacto por `label_lc`/`alias_lc` no encuentra paráfrasis ni variaciones
de acentuación. FTS5 con `remove_diacritics` da recall sin dependencias externas.

```sql
CREATE VIRTUAL TABLE nodes_fts USING fts5 (
    label, summary,
    content = 'nodes', content_rowid = 'rowid',
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TRIGGER nodes_ai AFTER INSERT ON nodes BEGIN
    INSERT INTO nodes_fts(rowid, label, summary) VALUES (new.rowid, new.label, new.summary);
END;
CREATE TRIGGER nodes_ad AFTER DELETE ON nodes BEGIN
    INSERT INTO nodes_fts(nodes_fts, rowid, label, summary)
    VALUES ('delete', old.rowid, old.label, old.summary);
END;
CREATE TRIGGER nodes_au AFTER UPDATE OF label, summary ON nodes BEGIN
    INSERT INTO nodes_fts(nodes_fts, rowid, label, summary)
    VALUES ('delete', old.rowid, old.label, old.summary);
    INSERT INTO nodes_fts(rowid, label, summary) VALUES (new.rowid, new.label, new.summary);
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
    INSERT INTO aliases_fts(aliases_fts, rowid, alias) VALUES ('delete', old.rowid, old.alias);
END;
```

Los triggers de `nodes_au` están acotados a `UPDATE OF label, summary`: los
updates de pesos/fechas (frecuentes) no tocan el índice invertido.

### 1.2 Embeddings (fase 2 — implementada)

Con [sqlite-vec](https://github.com/asg017/sqlite-vec) se agrega recall semántico.
La tabla se crea en la conexión cuando hay embedder y la extensión está
disponible (`node_id` es columna auxiliar, no PK: vec0 no admite PK de texto):

```sql
CREATE VIRTUAL TABLE node_embeddings USING vec0 (
    node_id   TEXT,
    embedding float[384]          -- dimensión del embedder (MiniLM multilingüe)
);
```

Embedders (`coldmemory/embeddings.py`):

- `FastEmbedEmbedder` (default): MiniLM multilingüe vía fastembed/ONNX, 384 dims,
  español e inglés. El modelo (~120 MB) se descarga y cachea al primer uso.
- `HashingEmbedder`: fallback determinista offline (palabras + trigramas con
  hashing, L2-normalizado). Similitud léxica, no semántica; sirve para tests.
- Cualquier objeto con `dim` y `embed(texts)` es un embedder válido.

Recuperación híbrida en `promote_from_ssd`:

1. Listas ordenadas: FTS5 por `bm25()` y búsqueda KNN vectorial por término.
2. Fusión **RRF**: `score(d) = Σ 1/(rrf_k + rank(d))` sobre ambas listas.
3. Las fusionadas entran como semillas con relevancia `0.9 · score/max_score`.
4. La expansión por grafo corre igual sobre las semillas resultantes.

Config: `vector_seed_limit` (KNN por término), `rrf_k`, `rrf_seed_limit` y
`vector_max_distance` (umbral L2² opcional; `None` = recall sobre precisión).

### 1.3 Estimación de tokens

`token_cost` se calcula con **tiktoken** (`cl100k_base`) vía
`coldmemory/tokens.py:estimate_tokens()`. Si tiktoken no está disponible,
fallback heurístico: caracteres CJK ≈ 1 token, el resto ≈ 4 chars/token.
`upsert_node` usa el estimador real cuando `token_cost` no se pasa a mano.

### 1.4 Aprendizaje de aristas por co-acceso (fase 3)

El grafo no solo se declara: también se aprende. En cada cierre de turno,
`_record_coaccess()` cuenta los pares de nodos que estuvieron juntos en el
contexto caliente (tabla `coaccess_stats`, pares normalizados left < right).
`learn_edges()` crea aristas `co_usado` con peso inicial bajo (`coaccess_initial_weight`)
para todo par que acumuló `coaccess_min_count` co-accesos y **no** tiene ya una
arista en ninguna dirección; nodos archivados se excluyen.

Config: `coaccess_learning`, `coaccess_min_count`, `coaccess_initial_weight`,
`coaccess_relation`, `coaccess_max_pairs` (techo O(n²) por turno). Las aristas
aprendidas participan de la promoción normal (difusión sin dirección) y de la
refuerzada por uso.

### 1.5 Compactación y mantenimiento (fase 4)

`MemoryPipeline.compact()` es idempotente y barato; se pensó para correr
periódicamente (al cerrar el proceso o por cron):

1. **Purga de huérfanos:** aliases, co-accesos y embeddings que referencian
   nodos inexistentes (`delete_node()` + FK activas limpian en cascade lo que
   se puede; vec0 no soporta FK, por eso los embeddings se purgan acá).
2. **Re-normalización de pesos:** clamp defensivo de `base_weight` a [0, 1].
3. **Checkpoint WAL:** `PRAGMA wal_checkpoint(TRUNCATE)` para consolidar el log.
4. **VACUUM opcional** (`compact_vacuum` o argumento): recupera espacio, pero
   es costoso — opt-in.

Devuelve un reporte con filas purgadas y el estado del checkpoint. El pipeline
abre sus conexiones con `PRAGMA foreign_keys = ON` (SQLite las trae apagadas
por defecto), de modo que `ON DELETE CASCADE` funciona de verdad.

### 1.6 Ingesta de documentos

`coldmemory/ingest.py` convierte markdown o texto plano en nodos del grafo:

- Un nodo `anchor` por documento (id = slug del archivo).
- Un nodo `leaf` por sección/chunk (id = `doc_id#NNN`); las secciones markdown
  son los chunks naturales, y las secciones gigantes se trocean por párrafo u
  oración hasta `chunk_tokens`.
- Aristas `contiene` del anchor a cada chunk.

La ingestión es **idempotente por documento**: al re-ingestar el mismo archivo
se reemplazan sus chunks anteriores (sin duplicados). Las asociaciones entre
chunks las aprende después el co-acceso (fase 3) según el uso real del agente.

CLI: `python -m coldmemory.ingest ruta/a/docs --db memory.db`
(opciones `--chunk-tokens`, `--embedder none|auto|hash|fastembed`).

---

## 2. Estructuras en memoria (RAM tibia y contexto caliente)

En RAM se mantiene únicamente el subgrafo activo (*working set*), y de ahí se
selecciona un subconjunto acotado por tokens para inyectar en el prompt.

```python
from dataclasses import dataclass, field, asdict
import math
import re
import sqlite3
import time


@dataclass
class Metrics:
    """Observabilidad básica: sin estos contadores los pesos de scoring
    no se pueden ajustar empíricamente."""
    promotions: int = 0            # veces que se llamó a promote_from_ssd()
    seeds_exact: int = 0           # semillas halladas por match exacto
    seeds_fts: int = 0             # semillas halladas solo vía FTS5
    rehydrated: int = 0            # nodos archivados que revivieron por siembra
    hot_tokens_used: int = 0       # tokens del último contexto armado
    hot_node_count: int = 0        # nodos del último contexto armado
    evictions: int = 0
    archived_on_evict: int = 0
    flushes: int = 0

    def snapshot(self) -> dict:
        return asdict(self)


@dataclass
class WarmNode:
    id: str
    node_type: str
    label: str
    summary: str
    full_content: str | None
    token_cost: int
    base_weight: float
    access_count: int
    last_accessed_at: float
    weight_updated_at: float
    contextual_relevance: float = 0.0   # relevancia frente al tema/turno actual [0.0 - 1.0]
    pinned: bool = False                # nodos ancla del proyecto/sesión: nunca se desalojan
    dirty: bool = False                 # hay cambios pendientes de volcar a SSD

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "WarmNode":
        """Construcción por nombre de columna: sobrevive a reordenar el SELECT."""
        return cls(
            id=row["id"],
            node_type=row["node_type"],
            label=row["label"],
            summary=row["summary"],
            full_content=row["full_content"],
            token_cost=row["token_cost"],
            base_weight=row["base_weight"],
            access_count=row["access_count"],
            last_accessed_at=float(row["last_accessed_at"]),
            weight_updated_at=float(row["weight_updated_at"]),
        )


@dataclass
class TieredMemoryConfig:
    # Presupuestos explícitos por capa
    max_hot_tokens: int = 2500            # tope en Contexto del LLM
    max_warm_nodes: int = 200            # tope en RAM
    decay_factor: float = 0.92           # enfriamiento de relevancia contextual por turno
    # base_weight decae exponencialmente (τ = 7 días) para no saturarse en 1.0:
    weight_tau_seconds: float = 7 * 24 * 3600
    # Un nodo evicted sin acceso por 30 días pasa a fría profunda (is_archived = 1)
    archive_after_seconds: float = 30 * 24 * 3600
    per_hop_limit: int = 50              # vecinos promovidos POR nodo de frontera (no global)
    flush_every_turns: int = 5           # cada cuántos turnos se persisten pesos y aristas
```

---

## 3. Fórmulas de puntuación y desalojo

Cada capa tiene una regla de retención distinta según su recurso crítico.

### A. Retención en RAM (memoria tibia)

Cuando la RAM supera `max_warm_nodes`, se ordena por score y se desalojan los
más bajos al SSD. Nodos con `pinned = True` no se desalojan durante la sesión.

```
WarmScore(n) = 0.45 · RelevanciaContextual(n)
             + 0.35 · BaseWeight(n)
             + 0.20 · Recencia(n)

Recencia(n) = exp( -Δt / τ )        con τ = 3600 s
```

Al desalojar, si `now - last_accessed_at ≥ archive_after_seconds`, el nodo se
marca `is_archived = 1` (fría profunda). Una siembra que lo mencione lo
rehidrata automáticamente (§5, paso 0 de `promote_from_ssd`).

### B. Selección para contexto (memoria caliente)

Compiten **todos** los nodos tibios: las hojas con `full_content` y los
conceptos/anclas con su `summary` (que también tiene `token_cost` estimado).
Se ordenan por densidad de utilidad (relevancia por token consumido):

```
HotPriority(n) = ( 0.70 · RelevanciaTurno(n) + 0.30 · BaseWeight(n) )
                 / log2( token_cost(n) + 2 )
```

Llenado en dos pasadas: primero los de mayor prioridad; luego una segunda
pasada con los nodos más chicos que todavía entren en el cupo restante
(evita dejar presupuesto sin usar).

`RelevanciaTurno` usa match con **fronteras de palabra** (`\b...\b`) sobre el
label, no substring: evita falsos positivos como "sol" dentro de "resolver".

---

## 4. Implementación del ciclo completo

```python
NODE_COLS = ("id, node_type, label, summary, full_content, token_cost, "
             "base_weight, access_count, last_accessed_at, weight_updated_at")


class MemoryPipeline:
    def __init__(self, db_path: str, config: TieredMemoryConfig | None = None):
        self.cfg = config or TieredMemoryConfig()
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.warm_nodes: dict[str, WarmNode] = {}
        self.warm_edges: dict[tuple[str, str, str], float] = {}
        self.dirty_edges: set[tuple[str, str, str]] = set()
        self.hot_node_ids: list[str] = []
        self.metrics = Metrics()
        self._turn = 0

    def _recency_score(self, last_ts: float, now: float, tau: float = 3600.0) -> float:
        return math.exp(-max(0.0, now - last_ts) / tau)

    # ---------- helpers de persistencia ----------

    def _persist_node(self, node: WarmNode) -> None:
        if not node.dirty:
            return
        self.conn.execute("""
            UPDATE nodes
               SET base_weight = ?, access_count = ?,
                   last_accessed_at = ?, weight_updated_at = ?
             WHERE id = ?
        """, (node.base_weight, node.access_count,
              int(node.last_accessed_at), int(node.weight_updated_at), node.id))
        node.dirty = False

    def flush_to_disk(self) -> None:
        """Persiste pesos, access_count y aristas reforzadas de nodos supervivientes.
        Se llama al cerrar turno cada flush_every_turns y antes de apagado.
        Sin esto, un crash pierde todo el refuerzo acumulado desde el último eviction."""
        for node in self.warm_nodes.values():
            self._persist_node(node)
        now = int(time.time())
        for key in list(self.dirty_edges):
            src, dst, rel = key
            self.conn.execute("""
                UPDATE edges SET weight = ?, last_used_at = ?
                 WHERE source_id = ? AND target_id = ? AND relation = ?
            """, (self.warm_edges[key], now, src, dst, rel))
            self.dirty_edges.discard(key)
        self.conn.commit()
        self.metrics.flushes += 1

    def _warm_up(self, row: sqlite3.Row, relevance: float) -> str:
        existing = self.warm_nodes.get(row["id"])
        now = time.time()
        if existing:
            existing.contextual_relevance = max(existing.contextual_relevance, relevance)
            existing.last_accessed_at = now
            return existing.id
        node = WarmNode.from_row(row)
        node.contextual_relevance = relevance
        self.warm_nodes[node.id] = node
        return node.id

    # ---------- 1. PROMOCIÓN: SSD (fría) -> RAM (tibia) ----------

    def promote_from_ssd(self, seed_terms: list[str], hops: int = 1) -> None:
        cur = self.conn.cursor()
        terms = [t.lower() for t in seed_terms if t.strip()]
        ph = ",".join("?" for _ in terms)

        # Paso 0 — REHIDRATACIÓN: nodos archivados que la siembra menciona
        # vuelven a estar activos (is_archived tiene las dos direcciones).
        self.metrics.rehydrated += cur.execute(f"""
            UPDATE nodes SET is_archived = 0
             WHERE is_archived = 1
               AND ( label_lc IN ({ph})
                     OR id IN (SELECT node_id FROM node_aliases WHERE alias_lc IN ({ph})) )
        """, terms + terms).rowcount

        # Paso 1 — semillas por match exacto normalizado (usa PK e índices,
        # sin funciones sobre columnas en el WHERE).
        found: set[str] = set()
        for r in cur.execute(f"""
            SELECT DISTINCT n.{NODE_COLS.replace(', ', ', n.')}
              FROM nodes n
              LEFT JOIN node_aliases a ON n.id = a.node_id
             WHERE n.is_archived = 0
               AND (n.label_lc IN ({ph}) OR a.alias_lc IN ({ph}))
        """, terms + terms).fetchall():
            found.add(r["id"])
            self._warm_up(r, relevance=1.0)
        self.metrics.seeds_exact += len(found)

        # Paso 2 — fallback FTS5 para términos sin match exacto.
        # Los términos se envían entre comillas dobles para que el usuario
        # no pueda romper la sintaxis MATCH.
        for term in terms:
            match = '"' + term.replace('"', '""') + '"'
            fts_rows = cur.execute("""
                SELECT n.* FROM nodes n
                  JOIN nodes_fts f ON f.rowid = n.rowid
                 WHERE nodes_fts MATCH ? AND n.is_archived = 0
                 LIMIT 20
            """, (match,)).fetchall()
            alias_rows = cur.execute("""
                SELECT DISTINCT n.* FROM nodes n
                  JOIN node_aliases a ON a.node_id = n.id
                  JOIN aliases_fts  f ON f.rowid = a.rowid
                 WHERE aliases_fts MATCH ? AND n.is_archived = 0
                 LIMIT 20
            """, (match,)).fetchall()
            for r in fts_rows + alias_rows:
                if r["id"] not in found:
                    found.add(r["id"])
                    self.metrics.seeds_fts += 1
                self._warm_up(r, relevance=0.8)

        # Paso 3 — expansión del vecindario, EN LOS DOS SENTIDOS de la arista,
        # con límite POR nodo de frontera (ROW_NUMBER particionado), no global:
        # un LIMIT global dejaba sin vecinos a todos menos al primer nodo.
        frontier = list(found)
        for _ in range(hops):
            if not frontier:
                break
            ph_f = ",".join("?" for _ in frontier)
            rows = cur.execute(f"""
                SELECT w.orig_src, w.orig_dst, w.relation, w.weight, n.*
                  FROM (
                    SELECT e.source_id AS orig_src, e.target_id AS orig_dst,
                           e.target_id AS neighbor_id, e.source_id AS known_id,
                           e.relation, e.weight,
                           ROW_NUMBER() OVER (PARTITION BY e.source_id
                             ORDER BY e.weight DESC, e.last_used_at DESC) AS rn
                      FROM edges e WHERE e.source_id IN ({ph_f})
                    UNION ALL
                    SELECT e.source_id, e.target_id,
                           e.source_id, e.target_id,
                           e.relation, e.weight,
                           ROW_NUMBER() OVER (PARTITION BY e.target_id
                             ORDER BY e.weight DESC, e.last_used_at DESC)
                      FROM edges e WHERE e.target_id IN ({ph_f})
                  ) w
                  JOIN nodes n ON n.id = w.neighbor_id
                 WHERE w.rn <= ? AND n.is_archived = 0
            """, frontier + frontier + [self.cfg.per_hop_limit]).fetchall()

            next_frontier: list[str] = []
            for row in rows:
                known, neighbor = row["known_id"], row["neighbor_id"]
                key = (row["orig_src"], row["orig_dst"], row["relation"])
                self.warm_edges.setdefault(key, row["weight"])

                # La relevancia se propaga desde el nodo conocido hacia el
                # vecino por el peso de la arista (difusión sin dirección para
                # fines de ranking; la arista sigue guardada en su dirección).
                base_rel = self.warm_nodes[known].contextual_relevance
                propagated = base_rel * row["weight"]
                if neighbor not in self.warm_nodes:
                    nid = self._warm_up(row, relevance=propagated)
                    next_frontier.append(nid)
                else:
                    self.warm_nodes[neighbor].contextual_relevance = max(
                        self.warm_nodes[neighbor].contextual_relevance, propagated)
            frontier = next_frontier

        self.metrics.promotions += 1
        self.evict_warm_to_ssd()

    # ---------- 2. DESALOJO: RAM (tibia) -> SSD (fría) ----------

    def evict_warm_to_ssd(self) -> None:
        if len(self.warm_nodes) <= self.cfg.max_warm_nodes:
            return
        now = time.time()
        candidates = [n for n in self.warm_nodes.values()
                      if not n.pinned and n.id not in self.hot_node_ids]
        candidates.sort(key=lambda n: (
            0.45 * n.contextual_relevance
            + 0.35 * n.base_weight
            + 0.20 * self._recency_score(n.last_accessed_at, now)
        ))
        to_remove = len(self.warm_nodes) - self.cfg.max_warm_nodes
        for node in candidates[:to_remove]:
            self._persist_node(node)                       # nunca perder estado sucio
            if now - node.last_accessed_at >= self.cfg.archive_after_seconds:
                self.conn.execute(
                    "UPDATE nodes SET is_archived = 1 WHERE id = ?", (node.id,))
                self.metrics.archived_on_evict += 1
            del self.warm_nodes[node.id]
        self.conn.commit()
        self.metrics.evictions += to_remove

    # ---------- 3. SELECCIÓN: RAM (tibia) -> Contexto LLM (caliente) ----------

    def _reinforce_edges(self, node_id: str) -> None:
        """Refuerza levemente las aristas conocidas incidentes al nodo usado.
        Solo sobre warm_edges (las vistas en esta promoción): aproximación
        barata; el refuerzo se persiste en flush_to_disk()."""
        for (src, dst, rel), w in self.warm_edges.items():
            if src == node_id or dst == node_id:
                new_w = min(1.0, w + 0.02)
                if new_w != w:
                    self.warm_edges[(src, dst, rel)] = new_w
                    self.dirty_edges.add((src, dst, rel))

    def build_hot_context(self, turn_keywords: list[str]) -> list[WarmNode]:
        now = time.time()
        # Match por fronteras de palabra sobre el label (sin falsos positivos
        # de substring tipo "sol" en "resolver").
        patterns = [re.compile(rf"\b{re.escape(k.lower())}\b")
                    for k in turn_keywords if k.strip()]

        scored: list[tuple[float, WarmNode]] = []
        for node in self.warm_nodes.values():
            # Todos los nodos participan: hojas con full_content y conceptos/
            # anclas con su summary (token_cost ya estimado sobre lo que sea).
            direct_hit = 1.0 if any(p.search(node.label.lower()) for p in patterns) else 0.0
            turn_rel = min(1.0, 0.6 * node.contextual_relevance + 0.4 * direct_hit)
            priority = (0.70 * turn_rel + 0.30 * node.base_weight) / math.log2(node.token_cost + 2)
            scored.append((priority, node))
        scored.sort(key=lambda x: x[0], reverse=True)

        selected: list[WarmNode] = []
        remaining: list[tuple[float, WarmNode]] = []
        used = 0
        for entry in scored:
            if used + entry[1].token_cost <= self.cfg.max_hot_tokens:
                selected.append(entry[1])
                used += entry[1].token_cost
            else:
                remaining.append(entry)
        # Segunda pasada: nodos chicos que aún entren en el cupo restante.
        for _, node in sorted(remaining, key=lambda e: e[1].token_cost):
            if used + node.token_cost <= self.cfg.max_hot_tokens:
                selected.append(node)
                used += node.token_cost

        for node in selected:
            node.last_accessed_at = now
            node.access_count += 1                          # antes no se incrementaba nunca
            node.base_weight = min(1.0, node.base_weight + 0.03)
            node.dirty = True
            self._reinforce_edges(node.id)

        self.hot_node_ids = [n.id for n in selected]
        self.metrics.hot_tokens_used = used
        self.metrics.hot_node_count = len(selected)
        return selected

    # ---------- 4. CIERRE DE TURNO ----------

    def _decay_weight(self, node: WarmNode, now: float) -> None:
        """base_weight decae exponencialmente (τ = weight_tau_seconds) para que
        el término 0.30·base_weight siga discriminando a largo plazo."""
        elapsed = now - node.weight_updated_at
        if elapsed <= 0:
            return
        factor = math.exp(-elapsed / self.cfg.weight_tau_seconds)
        if factor < 0.999:
            node.base_weight *= factor
            node.weight_updated_at = now
            node.dirty = True

    def cool_down_turn(self) -> None:
        now = time.time()
        for node in self.warm_nodes.values():
            if node.id not in self.hot_node_ids:
                node.contextual_relevance *= self.cfg.decay_factor
            self._decay_weight(node, now)
        self._turn += 1
        if self._turn % self.cfg.flush_every_turns == 0:
            self.flush_to_disk()

    # ---------- 5. OBSERVABILIDAD ----------

    def stats(self) -> dict:
        s = self.metrics.snapshot()
        s["warm_nodes"] = len(self.warm_nodes)
        s["hot_node_ids"] = len(self.hot_node_ids)
        return s
```

---

## 5. Cómo fluye en cada turno

1. **Extracción:** se extraen entidades/palabras clave del prompt del usuario (`turn_keywords`).
2. **Cache hit / miss:** si los términos ya están en `warm_nodes` con buena relevancia, se arma el contexto directo desde RAM; si hay términos nuevos (*cache miss*), se llama a `promote_from_ssd()` (match exacto → FTS5 → expansión bidireccional del vecindario, rehidratando archivados).
3. **Armado de contexto caliente:** `build_hot_context()` llena hasta `max_hot_tokens` por densidad de utilidad (con segunda pasada para nodos chicos), incrementa `access_count`, refuerza peso y aristas.
4. **Cierre de turno:** `cool_down_turn()` atenúa la relevancia contextual de lo no usado, decae `base_weight`, registra el co-acceso de los nodos del contexto caliente (fase 3) y, cada `flush_every_turns` turnos, persiste pesos y aristas (`flush_to_disk()`).
5. **Apagado:** siempre llamar a `flush_to_disk()` antes de cerrar el proceso.

---

## 6. Migraciones de esquema

```python
SCHEMA_VERSION = 3

def init_db(conn: sqlite3.Connection) -> sqlite3.Connection:
    """Aplica migraciones forward-only y fija PRAGMA user_version."""
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version == 0:
        create_schema(conn)          # DDL completo de §1 (v3)
    elif version == 2:
        # v2 -> v3: solo se agrega coaccess_stats (fase 3).
        conn.executescript(_COACCESS_DDL)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()
    elif version > SCHEMA_VERSION:
        raise RuntimeError("la BD es más nueva que este código")
    elif version < SCHEMA_VERSION:
        raise NotImplementedError("migración pendiente")
    return conn
```

Regla: migraciones forward-only, siempre dentro de transacción, y `user_version`
como única fuente de verdad. Historial de versiones:

- **v1 → v2:** columnas generadas `label_lc`/`alias_lc`, `weight_updated_at`,
  `idx_edges_target`, tablas FTS5 y triggers. SQLite no permite `ADD COLUMN` de
  columnas generadas de forma portable: el camino seguro es tabla nueva +
  copiado + rename.
- **v2 → v3:** tabla `coaccess_stats` (aprendizaje de aristas, §1.4).

---

## 7. Invariantes testeables

Las invariantes del sistema son mecánicamente verificables; conviene fijarlas
con tests sobre `":memory:"` con el esquema v2:

```python
import pytest

def make_node(nid, weight=0.5, content="x" * 100):
    return WarmNode(id=nid, node_type="leaf", label=nid, summary="s",
                    full_content=content, token_cost=50, base_weight=weight,
                    access_count=0, last_accessed_at=time.time(),
                    weight_updated_at=time.time())

def test_pinned_never_evicted(pipeline):
    pipeline.cfg.max_warm_nodes = 10
    for i in range(60):
        pipeline.warm_nodes[f"n{i}"] = make_node(f"n{i}")
        if i % 5 == 0:
            pipeline.warm_nodes[f"n{i}"].pinned = True
    pipeline.evict_warm_to_ssd()
    pinned = {k for k, v in pipeline.warm_nodes.items() if v.pinned}
    assert len(pinned) == 12                      # ninguno se fue
    assert len(pipeline.warm_nodes) >= 12

def test_hot_budget_respected(pipeline):
    for i in range(500):
        pipeline.warm_nodes[f"n{i}"] = make_node(f"n{i}")
    selected = pipeline.build_hot_context(["n1"])
    assert sum(n.token_cost for n in selected) <= pipeline.cfg.max_hot_tokens

def test_bidirectional_promotion(pipeline):
    # arista concept -> leaf; sembrando por la leaf debe aparecer el concept
    pipeline.conn.execute("INSERT INTO nodes VALUES "
        "('c','concept','Concepto','s',NULL,10,0.5,0,0,0,0)")
    pipeline.conn.execute("INSERT INTO nodes VALUES "
        "('l','leaf','Leaf','s','contenido',10,0.5,0,0,0,0)")
    pipeline.conn.execute("INSERT INTO edges VALUES ('c','l','pertenece_a',0.9,0)")
    pipeline.conn.commit()
    pipeline.promote_from_ssd(["leaf"])
    assert "c" in pipeline.warm_nodes

def test_access_count_persisted(pipeline, tmp_path):
    pipeline.warm_nodes["n1"] = make_node("n1")
    pipeline.conn.execute("INSERT INTO nodes VALUES "
        "('n1','leaf','n1','s','x',10,0.5,0,0,0,0,0)")
    pipeline.conn.commit()
    pipeline.build_hot_context(["n1"])
    pipeline.cool_down_turn()                     # fuerza flush eventual
    pipeline.flush_to_disk()
    row = pipeline.conn.execute(
        "SELECT access_count FROM nodes WHERE id='n1'").fetchone()
    assert row["access_count"] == 1
```

Métricas recomendadas a loguear por sesión (vía `stats()`): `seeds_fts /
promotions` (calidad del match exacto), `hot_tokens_used / max_hot_tokens`
(eficiencia del presupuesto), `evictions` y `flushes` (presión de RAM).

---

## 8. Decisiones explícitas

- **Los conceptos/anclas sí entran al contexto caliente** con su `summary`. Si en algún momento se quisiera excluirlos, es una línea en `build_hot_context`, pero hoy el `token_cost` ya los presupuesta.
- **La difusión de relevancia es sin dirección** (el peso de arista modula igual en ambos sentidos); las aristas permanecen dirigidas en disco y los índices cubren ambas direcciones.
- **El refuerzo de aristas solo cubre `warm_edges`** (aristas vistas en esta promoción). Persistirlas en `flush_to_disk()`; no se pretende aprender la topología completa del grafo.
- **`is_archived` tiene dos direcciones:** el eviction archiva nodos muy viejos; la siembra los rehidrata. No hay borrado lógico permanente: el archivado es recuperable.

## 9. Roadmap

1. ~~**Fase 2 — embeddings:**~~ **implementada** (tabla `node_embeddings` con
   sqlite-vec, fusión RRF de FTS5 + vector para semillas; ver §1.2).
2. ~~**Fase 3 — aristas aprendidas:**~~ **implementada** (tabla `coaccess_stats`,
   aristas `co_usado` creadas automáticamente al superar `coaccess_min_count`
   co-accesos sin arista previa en ninguna dirección; peso inicial bajo).
3. ~~**Fase 4 — compactación:**~~ **implementada** (`compact()`: purga de
   huérfanos en aliases/co-acceso/embeddings, clamp de pesos, checkpoint WAL
   TRUNCATE y VACUUM opt-in; ver §1.5).