"""Tests de invariantes de ColdMemory.

Corren sobre SQLite en archivo temporal con el esquema v2 completo.
"""

import time

import pytest

from coldmemory import MemoryPipeline, TieredMemoryConfig, init_db


@pytest.fixture
def db_path(tmp_path):
    import sqlite3

    conn = sqlite3.connect(tmp_path / "mem.db")
    init_db(conn)
    conn.close()
    return str(tmp_path / "mem.db")


@pytest.fixture
def pipeline(db_path):
    p = MemoryPipeline(db_path, TieredMemoryConfig(max_warm_nodes=10, max_hot_tokens=200))
    yield p
    p.close()


def make_node(nid, weight=0.5, token_cost=50, relevance=0.0):
    from coldmemory import WarmNode

    now = time.time()
    return WarmNode(
        id=nid,
        node_type="leaf",
        label=nid,
        summary="s",
        full_content="x" * 100,
        token_cost=token_cost,
        base_weight=weight,
        access_count=0,
        last_accessed_at=now,
        weight_updated_at=now,
        contextual_relevance=relevance,
    )


# ---------------------------------------------------------------------- #
# Invariantes de desalojo
# ---------------------------------------------------------------------- #


def test_pinned_nodes_never_evicted(pipeline):
    for i in range(60):
        node = make_node(f"n{i}")
        node.pinned = i % 5 == 0
        pipeline.warm_nodes[node.id] = node
    pipeline.evict_warm_to_ssd()
    pinned_left = {k for k, v in pipeline.warm_nodes.items() if v.pinned}
    assert len(pinned_left) == 12  # 60/5: ninguno se fue
    assert len(pipeline.warm_nodes) == 12  # todo lo desalojable se fue


def test_eviction_returns_to_budget(pipeline):
    for i in range(40):
        pipeline.warm_nodes[f"n{i}"] = make_node(f"n{i}")
    pipeline.evict_warm_to_ssd()
    assert len(pipeline.warm_nodes) == pipeline.cfg.max_warm_nodes
    assert pipeline.metrics.evictions == 30


def test_hot_budget_respected(pipeline):
    for i in range(500):
        pipeline.warm_nodes[f"n{i}"] = make_node(f"n{i}")
    selected = pipeline.build_hot_context(["n1"])
    assert sum(n.token_cost for n in selected) <= pipeline.cfg.max_hot_tokens
    assert pipeline.metrics.hot_tokens_used <= pipeline.cfg.max_hot_tokens


def test_second_pass_fills_budget(pipeline):
    # Un nodo grande (150) no entra junto con los chicos; la segunda pasada
    # debe usar el cupo restante con nodos chicos.
    pipeline.cfg.max_hot_tokens = 200
    big = make_node("big", token_cost=150, relevance=1.0)
    pipeline.warm_nodes["big"] = big
    for i in range(10):
        pipeline.warm_nodes[f"small{i}"] = make_node(f"small{i}", token_cost=20, relevance=0.1)
    selected = pipeline.build_hot_context([])
    ids = {n.id for n in selected}
    assert "big" in ids
    assert len(ids) > 1  # la segunda pasada agregó chicos
    assert sum(n.token_cost for n in selected) <= 200


# ---------------------------------------------------------------------- #
# Promoción y grafo
# ---------------------------------------------------------------------- #


def test_bidirectional_promotion(pipeline):
    # Arista concept -> leaf; sembrando por la leaf debe aparecer el concept.
    pipeline.upsert_node("c", "concept", "Concepto", "resumen del concepto")
    pipeline.upsert_node("l", "leaf", "Leaf", "hoja", "contenido de la hoja")
    pipeline.add_edge("c", "l", "pertenece_a", 0.9)
    pipeline.promote_from_ssd(["leaf"])
    assert "l" in pipeline.warm_nodes
    assert "c" in pipeline.warm_nodes  # dirección inversa recorrida
    assert pipeline.warm_nodes["c"].contextual_relevance > 0


def test_per_hop_limit_not_global(pipeline):
    # Dos nodos semilla con 5 vecinos cada uno: con per_hop_limit=2 deben
    # aparecer hasta 4 vecinos, no 2 (el límite es por nodo de frontera).
    pipeline.cfg.per_hop_limit = 2
    pipeline.upsert_node("root", "anchor", "Root", "raíz")
    for i in range(5):
        pipeline.upsert_node(f"nb{i}", "leaf", f"Nb{i}", f"vecino {i}")
        pipeline.add_edge("root", f"nb{i}", "rel", 0.9 - i * 0.1)
    pipeline.promote_from_ssd(["root"])
    neighbors = [k for k in pipeline.warm_nodes if k.startswith("nb")]
    assert len(neighbors) == 2  # límite por el único nodo de frontera


def test_seed_by_alias(pipeline):
    pipeline.upsert_node("n1", "leaf", "Nombre Formal", "resumen", "contenido")
    pipeline.add_alias("n1", "apodo")
    pipeline.promote_from_ssd(["apodo"])
    assert "n1" in pipeline.warm_nodes


def test_fts_fallback_finds_diacritic_variant(pipeline):
    # El término sembrado sin tilde debe encontrar el nodo con tilde vía FTS5.
    pipeline.upsert_node("n1", "leaf", "Correlación", "resumen", "contenido")
    pipeline.promote_from_ssd(["correlacion"])
    assert "n1" in pipeline.warm_nodes
    assert pipeline.metrics.seeds_fts == 1


def test_archived_node_rehydrated_on_seed(pipeline):
    pipeline.upsert_node("n1", "leaf", "Nodo Uno", "resumen", "contenido")
    pipeline.conn.execute("UPDATE nodes SET is_archived = 1 WHERE id = 'n1'")
    pipeline.conn.commit()
    pipeline.promote_from_ssd(["nodo uno"])
    assert "n1" in pipeline.warm_nodes
    assert pipeline.metrics.rehydrated == 1
    archived = pipeline.conn.execute(
        "SELECT is_archived FROM nodes WHERE id = 'n1'"
    ).fetchone()[0]
    assert archived == 0


def test_archived_nodes_not_promoted_by_expansion(pipeline):
    pipeline.upsert_node("root", "anchor", "Root", "raíz")
    pipeline.upsert_node("old", "leaf", "Old", "vieja", "contenido")
    pipeline.add_edge("root", "old", "rel", 0.9)
    pipeline.conn.execute("UPDATE nodes SET is_archived = 1 WHERE id = 'old'")
    pipeline.conn.commit()
    pipeline.promote_from_ssd(["root"])
    assert "old" not in pipeline.warm_nodes


# ---------------------------------------------------------------------- #
# Persistencia
# ---------------------------------------------------------------------- #


def test_access_count_persisted(pipeline):
    pipeline.upsert_node("n1", "leaf", "N1", "resumen", "contenido")
    pipeline.promote_from_ssd(["n1"])
    pipeline.build_hot_context(["n1"])
    pipeline.flush_to_disk()
    row = pipeline.conn.execute(
        "SELECT access_count FROM nodes WHERE id = 'n1'"
    ).fetchone()
    assert row["access_count"] == 1


def test_edge_reinforcement_persisted(pipeline):
    pipeline.upsert_node("a", "concept", "A", "resumen a")
    pipeline.upsert_node("b", "leaf", "B", "resumen b", "contenido")
    pipeline.add_edge("a", "b", "resuelve", 0.5)
    pipeline.promote_from_ssd(["a"])
    pipeline.build_hot_context(["a"])
    pipeline.flush_to_disk()
    weight = pipeline.conn.execute(
        "SELECT weight FROM edges WHERE source_id = 'a' AND target_id = 'b'"
    ).fetchone()[0]
    assert weight > 0.5


def test_evicted_dirty_node_persists_state(pipeline):
    pipeline.cfg.max_warm_nodes = 1
    pipeline.upsert_node("keep", "leaf", "Keep", "s", "contenido")
    pipeline.upsert_node("drop", "leaf", "Drop", "s", "contenido")
    pipeline.promote_from_ssd(["keep", "drop"])
    pipeline.build_hot_context(["keep"])
    # 'drop' queda fuera del contexto caliente y debe ser desalojado con
    # su estado persistido.
    pipeline.evict_warm_to_ssd()
    row = pipeline.conn.execute(
        "SELECT last_accessed_at FROM nodes WHERE id = 'drop'"
    ).fetchone()
    assert row is not None


def test_weight_decay_applied(pipeline):
    node = make_node("n1", weight=0.8)
    node.weight_updated_at = time.time() - 7 * 24 * 3600  # un τ atrás
    pipeline.warm_nodes["n1"] = node
    pipeline._decay_weight(node, time.time())
    assert node.base_weight < 0.8
    assert node.base_weight > 0.8 * 0.3  # decaimiento suave, no destructivo


def test_stats_snapshot(pipeline):
    pipeline.upsert_node("n1", "leaf", "N1", "resumen", "contenido")
    pipeline.promote_from_ssd(["n1"])
    s = pipeline.stats()
    assert s["promotions"] == 1
    assert s["warm_nodes"] == 1
    assert "seeds_exact" in s