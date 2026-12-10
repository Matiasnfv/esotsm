"""Pipeline de memoria jerárquica: promoción, scoring y desalojo.

Capas:
- Fría (SSD): SQLite (ver schema.py).
- Tibia (RAM): working set de nodos (warm_nodes) y aristas (warm_edges).
- Caliente (Contexto): subconjunto por tokens seleccionado cada turno.
"""

from __future__ import annotations

import math
import re
import sqlite3
import struct
import time
from dataclasses import asdict, dataclass

from .tokens import estimate_tokens

# Columnas de nodes que viajan a RAM, siempre con prefijo de alias para
# evitar ambigüedad en los JOIN.
_NODE_COLS = (
    "n.id, n.node_type, n.label, n.summary, n.full_content, n.token_cost, "
    "n.base_weight, n.access_count, n.last_accessed_at, n.weight_updated_at"
)


@dataclass
class Metrics:
    """Contadores de observabilidad para ajustar los pesos de scoring."""

    promotions: int = 0
    seeds_exact: int = 0
    seeds_fts: int = 0
    seeds_vector: int = 0         # semillas halladas por la fusión vectorial
    rehydrated: int = 0
    hot_tokens_used: int = 0
    hot_node_count: int = 0
    evictions: int = 0
    archived_on_evict: int = 0
    learned_edges: int = 0           # aristas 'co_usado' creadas (fase 3)
    compactions: int = 0             # veces que corrió compact() (fase 4)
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
    contextual_relevance: float = 0.0
    pinned: bool = False
    dirty: bool = False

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
    max_hot_tokens: int = 2500
    max_warm_nodes: int = 200
    decay_factor: float = 0.92          # enfriamiento de relevancia contextual por turno
    weight_tau_seconds: float = 7 * 24 * 3600   # decaimiento de base_weight (τ = 7 días)
    archive_after_seconds: float = 30 * 24 * 3600  # eviction sin acceso -> fría profunda
    per_hop_limit: int = 50            # vecinos promovidos POR nodo de frontera
    flush_every_turns: int = 5
    # Fase 2 — recuperación híbrida (embeddings + RRF)
    vector_seed_limit: int = 10        # candidatos KNN por término sembrado
    # Distancia L2² máxima aceptada en la búsqueda vectorial (sobre vectores
    # L2-normalizados: 1.0 ≈ coseno 0.5). None = sin umbral: se prioriza
    # recall sobre precisión. Ajustar por embedder.
    vector_max_distance: float | None = None
    rrf_k: int = 60                    # constante de fusión RRF
    rrf_seed_limit: int = 20           # máx. semillas que aporta la fusión
    # Fase 3 — aprendizaje de aristas por co-acceso
    coaccess_learning: bool = True     # registrar pares usados juntos en el contexto caliente
    coaccess_min_count: int = 3        # co-accesos necesarios para crear la arista
    coaccess_initial_weight: float = 0.1
    coaccess_relation: str = "co_usado"
    coaccess_max_pairs: int = 500      # techo de pares por turno (el costo es O(n^2))
    # Fase 4 — compactación
    compact_vacuum: bool = False       # VACUUM recupera espacio pero es costoso


class MemoryPipeline:
    def __init__(
        self,
        db_path: str,
        config: TieredMemoryConfig | None = None,
        embedder=None,
    ):
        self.cfg = config or TieredMemoryConfig()
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        # FK activas: ON DELETE CASCADE limpia aristas/aliases al borrar nodos
        # (SQLite las trae apagadas por defecto). El pragma es no-op dentro de
        # una transacción, por eso se fija apenas abierta la conexión.
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.embedder = embedder
        self._vec_enabled = False
        if embedder is not None:
            self._vec_enabled = self._setup_vec(embedder)
        self.warm_nodes: dict[str, WarmNode] = {}
        self.warm_edges: dict[tuple[str, str, str], float] = {}
        self.dirty_edges: set[tuple[str, str, str]] = set()
        self.hot_node_ids: list[str] = []
        self.metrics = Metrics()
        self._turn = 0

    # ------------------------------------------------------------------ #
    # Fase 2 — embeddings (sqlite-vec)
    # ------------------------------------------------------------------ #

    def _setup_vec(self, embedder) -> bool:
        """Crea la tabla vectorial si sqlite-vec está disponible. Si no, la
        fase 2 queda desactivada sin romper el pipeline (recuperación solo
        exacta + FTS5)."""
        try:
            import sqlite_vec
        except ImportError:
            return False
        dim = getattr(embedder, "dim", None)
        if dim is None:
            # Embedders perezosos (fastembed) revelan la dimensión al primer
            # uso: forzarlo antes de crear la tabla vec0.
            dim = len(embedder.embed(["probe"])[0])
            embedder.dim = dim
        self.conn.enable_load_extension(True)
        try:
            sqlite_vec.load(self.conn)
        finally:
            self.conn.enable_load_extension(False)
        self.conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS node_embeddings "
            f"USING vec0(node_id TEXT, embedding float[{dim}])"
        )
        self.conn.commit()
        return True

    def _pack(self, vec: list[float]) -> bytes:
        return struct.pack(f"{self.embedder.dim}f", *vec)

    def _store_embedding(self, node_id: str, label: str, summary: str) -> None:
        if not self._vec_enabled:
            return
        text = f"{label}\n{summary}"[:2000]
        vec = self.embedder.embed([text])[0]
        self.conn.execute(
            "DELETE FROM node_embeddings WHERE node_id = ?", (node_id,)
        )
        self.conn.execute(
            "INSERT INTO node_embeddings(node_id, embedding) VALUES (?, ?)",
            (node_id, self._pack(vec)),
        )

    def search_similar(self, node_id: str, k: int = 10) -> list[tuple[str, float]]:
        """Nodos más cercanos a node_id por distancia vectorial (fase 2).
        Devuelve [(node_id, distance)] o [] si los embeddings están desactivados."""
        if not self._vec_enabled:
            return []
        row = self.conn.execute(
            "SELECT label, summary FROM nodes WHERE id = ?", (node_id,)
        ).fetchone()
        if row is None:
            return []
        vec = self.embedder.embed([f"{row['label']}\n{row['summary']}"[:2000]])[0]
        rows = self.conn.execute(
            """SELECT node_id, distance FROM node_embeddings
                WHERE embedding MATCH ? AND k = ? ORDER BY distance""",
            (self._pack(vec), k),
        ).fetchall()
        return [(r["node_id"], r["distance"]) for r in rows]

    def _vector_search(self, term: str, k: int) -> list[str]:
        """IDs de los k nodos más cercanos al término, en orden de cercanía.
        Si vector_max_distance está fijado, descarta los más lejanos."""
        if not self._vec_enabled:
            return []
        vec = self.embedder.embed([term[:2000]])[0]
        rows = self.conn.execute(
            """SELECT node_id, distance FROM node_embeddings
                WHERE embedding MATCH ? AND k = ? ORDER BY distance""",
            (self._pack(vec), k),
        ).fetchall()
        if self.cfg.vector_max_distance is not None:
            rows = [r for r in rows if r["distance"] <= self.cfg.vector_max_distance]
        return [r["node_id"] for r in rows]

    # ------------------------------------------------------------------ #
    # Ingesta (helpers mínimos para poblar la capa fría)
    # ------------------------------------------------------------------ #

    def upsert_node(
        self,
        node_id: str,
        node_type: str,
        label: str,
        summary: str,
        full_content: str | None = None,
        token_cost: int | None = None,
    ) -> None:
        now = int(time.time())
        if token_cost is None:
            token_cost = estimate_tokens(full_content or summary)
        self.conn.execute(
            """
            INSERT INTO nodes (id, node_type, label, summary, full_content, token_cost,
                               base_weight, access_count, last_accessed_at, weight_updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 0.5, 0, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                node_type = excluded.node_type,
                label     = excluded.label,
                summary   = excluded.summary,
                full_content = excluded.full_content,
                token_cost   = excluded.token_cost
            """,
            (node_id, node_type, label, summary, full_content, token_cost, now, now),
        )
        self.conn.commit()
        self._store_embedding(node_id, label, summary)

    def add_edge(self, source_id: str, target_id: str, relation: str, weight: float = 0.5) -> None:
        self.conn.execute(
            """
            INSERT INTO edges (source_id, target_id, relation, weight, last_used_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(source_id, target_id, relation) DO UPDATE SET
                weight = MAX(weight, excluded.weight)
            """,
            (source_id, target_id, relation, weight, int(time.time())),
        )
        self.conn.commit()

    def add_alias(self, node_id: str, alias: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO node_aliases (alias, node_id) VALUES (?, ?)",
            (alias, node_id),
        )
        self.conn.commit()

    # ------------------------------------------------------------------ #
    # Helpers de persistencia
    # ------------------------------------------------------------------ #

    def _recency_score(self, last_ts: float, now: float, tau: float = 3600.0) -> float:
        return math.exp(-max(0.0, now - last_ts) / tau)

    def _persist_node(self, node: WarmNode) -> None:
        if not node.dirty:
            return
        self.conn.execute(
            """
            UPDATE nodes
               SET base_weight = ?, access_count = ?,
                   last_accessed_at = ?, weight_updated_at = ?
             WHERE id = ?
            """,
            (
                node.base_weight,
                node.access_count,
                int(node.last_accessed_at),
                int(node.weight_updated_at),
                node.id,
            ),
        )
        node.dirty = False

    def flush_to_disk(self) -> None:
        """Persiste pesos, access_count y aristas reforzadas de los nodos
        supervivientes. Se llama al cerrar turno cada flush_every_turns y
        antes de apagado; sin esto un crash pierde el refuerzo acumulado."""
        for node in self.warm_nodes.values():
            self._persist_node(node)
        now = int(time.time())
        for key in list(self.dirty_edges):
            src, dst, rel = key
            self.conn.execute(
                """
                UPDATE edges SET weight = ?, last_used_at = ?
                 WHERE source_id = ? AND target_id = ? AND relation = ?
                """,
                (self.warm_edges[key], now, src, dst, rel),
            )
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

    # ------------------------------------------------------------------ #
    # 1. PROMOCIÓN: SSD (fría) -> RAM (tibia)
    # ------------------------------------------------------------------ #

    def promote_from_ssd(self, seed_terms: list[str], hops: int = 1) -> None:
        terms = [t.lower() for t in seed_terms if t.strip()]
        if not terms:
            return
        cur = self.conn.cursor()
        ph = ",".join("?" for _ in terms)

        # Paso 0 — REHIDRATACIÓN: nodos archivados que la siembra menciona
        # vuelven a estar activos (is_archived tiene las dos direcciones).
        self.metrics.rehydrated += cur.execute(
            f"""
            UPDATE nodes SET is_archived = 0
             WHERE is_archived = 1
               AND ( label_lc IN ({ph})
                     OR id IN (SELECT node_id FROM node_aliases WHERE alias_lc IN ({ph})) )
            """,
            terms + terms,
        ).rowcount

        # Paso 1 — semillas por match exacto normalizado (usa PK e índices;
        # sin funciones sobre columnas en el WHERE).
        found: set[str] = set()
        for r in cur.execute(
            f"""
            SELECT DISTINCT {_NODE_COLS}
              FROM nodes n
              LEFT JOIN node_aliases a ON n.id = a.node_id
             WHERE n.is_archived = 0
               AND (n.label_lc IN ({ph}) OR a.alias_lc IN ({ph}))
            """,
            terms + terms,
        ).fetchall():
            found.add(r["id"])
            self._warm_up(r, relevance=1.0)
        self.metrics.seeds_exact += len(found)

        # Paso 2 — fallback FTS5 para términos sin match exacto (recall de
        # paráfrasis/variaciones de acentuación). Los términos se envían entre
        # comillas dobles escapadas para que no rompan la sintaxis MATCH.
        # Las listas quedan ordenadas por bm25 para la fusión RRF del paso 2b.
        fts_ranked: list[str] = []
        for term in terms:
            match = '"' + term.replace('"', '""') + '"'
            fts_rows = cur.execute(
                """
                SELECT n.* FROM nodes n
                  JOIN nodes_fts f ON f.rowid = n.rowid
                 WHERE nodes_fts MATCH ? AND n.is_archived = 0
                 ORDER BY bm25(nodes_fts)
                 LIMIT 20
                """,
                (match,),
            ).fetchall()
            alias_rows = cur.execute(
                """
                SELECT DISTINCT n.* FROM nodes n
                  JOIN node_aliases a ON a.node_id = n.id
                  JOIN aliases_fts  f ON f.rowid = a.rowid
                 WHERE aliases_fts MATCH ? AND n.is_archived = 0
                 ORDER BY bm25(aliases_fts)
                 LIMIT 20
                """,
                (match,),
            ).fetchall()
            for r in fts_rows + alias_rows:
                if r["id"] not in found:
                    found.add(r["id"])
                    self.metrics.seeds_fts += 1
                if r["id"] not in fts_ranked:
                    fts_ranked.append(r["id"])
                self._warm_up(r, relevance=0.8)

        # Paso 2b — búsqueda vectorial por término (fase 2).
        vec_ranked: list[str] = []
        if self._vec_enabled:
            for term in terms:
                for nid in self._vector_search(term, self.cfg.vector_seed_limit):
                    if nid not in vec_ranked:
                        vec_ranked.append(nid)

        # Paso 2c — fusión RRF de las listas ordenadas (FTS5 + vector).
        # score(d) = Σ 1/(rrf_k + rank(d)); las fusionadas entran como
        # semillas con relevancia proporcional a su score.
        if self._vec_enabled and (fts_ranked or vec_ranked):
            fused: dict[str, float] = {}
            for ranked in (fts_ranked, vec_ranked):
                for rank, nid in enumerate(ranked):
                    fused[nid] = fused.get(nid, 0.0) + 1.0 / (self.cfg.rrf_k + rank + 1)
            top = sorted(fused.items(), key=lambda x: x[1], reverse=True)[
                : self.cfg.rrf_seed_limit
            ]
            max_score = top[0][1] if top else 0.0
            for nid, score in top:
                relevance = 0.9 * score / max_score
                if nid in found:
                    node = self.warm_nodes.get(nid)
                    if node is not None:
                        node.contextual_relevance = max(
                            node.contextual_relevance, relevance
                        )
                else:
                    row = cur.execute(
                        f"SELECT {_NODE_COLS} FROM nodes n "
                        "WHERE n.id = ? AND n.is_archived = 0",
                        (nid,),
                    ).fetchone()
                    if row is not None:
                        found.add(nid)
                        self.metrics.seeds_vector += 1
                        self._warm_up(row, relevance=relevance)

        # Paso 3 — expansión del vecindario EN LOS DOS SENTIDOS de la arista,
        # con límite POR nodo de frontera (ROW_NUMBER particionado), no global:
        # un LIMIT global dejaba sin vecinos a todos menos al primer nodo.
        frontier = list(found)
        for _ in range(hops):
            if not frontier:
                break
            ph_f = ",".join("?" for _ in frontier)
            rows = cur.execute(
                f"""
                SELECT w.orig_src, w.orig_dst, w.relation, w.weight,
                       w.known_id, w.neighbor_id, {_NODE_COLS}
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
                """,
                frontier + frontier + [self.cfg.per_hop_limit],
            ).fetchall()

            next_frontier: list[str] = []
            for row in rows:
                known, neighbor = row["known_id"], row["neighbor_id"]
                key = (row["orig_src"], row["orig_dst"], row["relation"])
                self.warm_edges.setdefault(key, row["weight"])

                # La relevancia se propaga desde el nodo conocido hacia el vecino
                # por el peso de la arista (difusión sin dirección para fines de
                # ranking; la arista queda guardada en su dirección original).
                base_rel = self.warm_nodes[known].contextual_relevance
                propagated = base_rel * row["weight"]
                if neighbor not in self.warm_nodes:
                    nid = self._warm_up(row, relevance=propagated)
                    next_frontier.append(nid)
                else:
                    self.warm_nodes[neighbor].contextual_relevance = max(
                        self.warm_nodes[neighbor].contextual_relevance, propagated
                    )
            frontier = next_frontier

        self.metrics.promotions += 1
        self.evict_warm_to_ssd()

    # ------------------------------------------------------------------ #
    # 2. DESALOJO: RAM (tibia) -> SSD (fría)
    # ------------------------------------------------------------------ #

    def evict_warm_to_ssd(self) -> None:
        if len(self.warm_nodes) <= self.cfg.max_warm_nodes:
            return
        now = time.time()
        candidates = [
            n
            for n in self.warm_nodes.values()
            if not n.pinned and n.id not in self.hot_node_ids
        ]
        candidates.sort(
            key=lambda n: (
                0.45 * n.contextual_relevance
                + 0.35 * n.base_weight
                + 0.20 * self._recency_score(n.last_accessed_at, now)
            )
        )
        to_remove = len(self.warm_nodes) - self.cfg.max_warm_nodes
        evicted = candidates[:to_remove]
        for node in evicted:
            self._persist_node(node)  # nunca perder estado sucio
            if now - node.last_accessed_at >= self.cfg.archive_after_seconds:
                self.conn.execute(
                    "UPDATE nodes SET is_archived = 1 WHERE id = ?", (node.id,)
                )
                self.metrics.archived_on_evict += 1
            del self.warm_nodes[node.id]
        self.conn.commit()
        self.metrics.evictions += len(evicted)

    # ------------------------------------------------------------------ #
    # 3. SELECCIÓN: RAM (tibia) -> Contexto LLM (caliente)
    # ------------------------------------------------------------------ #

    def _reinforce_edges(self, node_id: str) -> None:
        """Refuerza levemente las aristas conocidas incidentes al nodo usado.
        Solo cubre warm_edges (las vistas en esta promoción); el refuerzo se
        persiste en flush_to_disk()."""
        for (src, dst, rel), w in self.warm_edges.items():
            if src == node_id or dst == node_id:
                new_w = min(1.0, w + 0.02)
                if new_w != w:
                    self.warm_edges[(src, dst, rel)] = new_w
                    self.dirty_edges.add((src, dst, rel))

    def build_hot_context(self, turn_keywords: list[str]) -> list[WarmNode]:
        now = time.time()
        # Match por fronteras de palabra sobre el label (sin falsos positivos
        # de substring tipo "sol" dentro de "resolver").
        patterns = [
            re.compile(rf"\b{re.escape(k.lower())}\b")
            for k in turn_keywords
            if k.strip()
        ]

        scored: list[tuple[float, WarmNode]] = []
        for node in self.warm_nodes.values():
            # Todos los nodos participan: hojas con full_content y conceptos/
            # anclas con su summary (token_cost ya estimado sobre lo que sea).
            direct_hit = (
                1.0 if any(p.search(node.label.lower()) for p in patterns) else 0.0
            )
            turn_rel = min(1.0, 0.6 * node.contextual_relevance + 0.4 * direct_hit)
            priority = (
                0.70 * turn_rel + 0.30 * node.base_weight
            ) / math.log2(node.token_cost + 2)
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
            node.access_count += 1
            node.base_weight = min(1.0, node.base_weight + 0.03)
            node.dirty = True
            self._reinforce_edges(node.id)

        self.hot_node_ids = [n.id for n in selected]
        self.metrics.hot_tokens_used = used
        self.metrics.hot_node_count = len(selected)
        return selected

    # ------------------------------------------------------------------ #
    # 4. CIERRE DE TURNO
    # ------------------------------------------------------------------ #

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
        if self.cfg.coaccess_learning:
            self._record_coaccess()
            self.learn_edges()
        if self._turn % self.cfg.flush_every_turns == 0:
            self.flush_to_disk()

    # ------------------------------------------------------------------ #
    # Fase 3 — aprendizaje de aristas por co-acceso
    # ------------------------------------------------------------------ #

    def _record_coaccess(self) -> None:
        """Cuenta los pares de nodos que estuvieron juntos en el contexto
        caliente del turno. Pares normalizados (left < right)."""
        ids = [i for i in self.hot_node_ids if i in self.warm_nodes]
        n = len(ids)
        if n < 2:
            return
        if n * (n - 1) // 2 > self.cfg.coaccess_max_pairs:
            return  # contexto demasiado grande: omitir el registro de este turno
        now = int(time.time())
        for i in range(n):
            for j in range(i + 1, n):
                a, b = sorted((ids[i], ids[j]))
                self.conn.execute(
                    """
                    INSERT INTO coaccess_stats (left_id, right_id, count, last_at)
                    VALUES (?, ?, 1, ?)
                    ON CONFLICT(left_id, right_id) DO UPDATE SET
                        count = count + 1, last_at = excluded.last_at
                    """,
                    (a, b, now),
                )
        self.conn.commit()

    def learn_edges(self) -> int:
        """Crea aristas 'co_usado' para pares con co-acceso >= umbral que
        todavía no tienen arista en ninguna dirección. Devuelve cuántas creó.

        Las aristas aprendidas entran con peso inicial bajo: la difusión de
        relevancia ya las trata sin dirección, así que basta una.
        """
        rows = self.conn.execute(
            """
            SELECT c.left_id, c.right_id
              FROM coaccess_stats c
             WHERE c.count >= ?
               AND NOT EXISTS (
                   SELECT 1 FROM edges e
                    WHERE (e.source_id = c.left_id AND e.target_id = c.right_id)
                       OR (e.source_id = c.right_id AND e.target_id = c.left_id)
               )
               AND EXISTS (SELECT 1 FROM nodes n
                            WHERE n.id = c.left_id AND n.is_archived = 0)
               AND EXISTS (SELECT 1 FROM nodes n
                            WHERE n.id = c.right_id AND n.is_archived = 0)
            """,
            (self.cfg.coaccess_min_count,),
        ).fetchall()
        now = int(time.time())
        for r in rows:
            self.conn.execute(
                """
                INSERT INTO edges (source_id, target_id, relation, weight, last_used_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    r["left_id"],
                    r["right_id"],
                    self.cfg.coaccess_relation,
                    self.cfg.coaccess_initial_weight,
                    now,
                ),
            )
        if rows:
            self.conn.commit()
        self.metrics.learned_edges += len(rows)
        return len(rows)

    # ------------------------------------------------------------------ #
    # 5. MANTENIMIENTO: compactación (fase 4)
    # ------------------------------------------------------------------ #

    def delete_node(self, node_id: str) -> None:
        """Borra un nodo de la capa fría. Con foreign_keys activas, sus aristas
        y aliases caen en cascade; los embeddings y co-accesos huérfanos se
        purgan en compact() (vec0 no soporta FK)."""
        self.conn.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
        self.conn.commit()

    def compact(self, vacuum: bool | None = None) -> dict:
        """Compacta la capa fría. Operación idempotente y barata; pensada
        para correr periódicamente (p. ej. al cerrar el proceso o por cron).

        1. Purga huérfanos: aliases, co-accesos y embeddings que referencian
           nodos inexistentes (borrados con FK apagadas o por vec0 sin cascade).
        2. Re-normaliza pesos: clamp defensivo de base_weight a [0, 1].
        3. Consolidada el log WAL (PRAGMA wal_checkpoint(TRUNCATE)).
        4. Opcional: VACUUM para recuperar espacio (costoso; opt-in vía
           parámetro o cfg.compact_vacuum).

        Devuelve un reporte con filas purgadas y el estado del checkpoint WAL.
        """
        report: dict = {}
        report["orphan_aliases"] = self.conn.execute(
            "DELETE FROM node_aliases "
            "WHERE node_id NOT IN (SELECT id FROM nodes)"
        ).rowcount
        report["orphan_coaccess"] = self.conn.execute(
            "DELETE FROM coaccess_stats "
            "WHERE left_id NOT IN (SELECT id FROM nodes) "
            "OR right_id NOT IN (SELECT id FROM nodes)"
        ).rowcount
        if self._vec_enabled:
            report["orphan_embeddings"] = self.conn.execute(
                "DELETE FROM node_embeddings "
                "WHERE node_id NOT IN (SELECT id FROM nodes)"
            ).rowcount
        else:
            report["orphan_embeddings"] = 0
        report["weights_clamped"] = self.conn.execute(
            "UPDATE nodes SET base_weight = MIN(1.0, MAX(0.0, base_weight)) "
            "WHERE base_weight > 1.0 OR base_weight < 0.0"
        ).rowcount
        self.conn.commit()

        do_vacuum = self.cfg.compact_vacuum if vacuum is None else vacuum
        if do_vacuum:
            self.conn.execute("VACUUM")

        wal = self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        report["wal_checkpoint"] = {
            "busy": wal[0],
            "log_frames": wal[1],
            "checkpointed_frames": wal[2],
        }
        report["vacuum"] = do_vacuum
        self.metrics.compactions += 1
        return report

    # ------------------------------------------------------------------ #
    # 6. OBSERVABILIDAD Y CIERRE
    # ------------------------------------------------------------------ #

    def stats(self) -> dict:
        s = self.metrics.snapshot()
        s["warm_nodes"] = len(self.warm_nodes)
        s["hot_node_ids"] = len(self.hot_node_ids)
        return s

    def close(self) -> None:
        """Volcar estado pendiente y cerrar la conexión."""
        self.flush_to_disk()
        self.conn.close()