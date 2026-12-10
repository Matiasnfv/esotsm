"""Tests de estimación de tokens y de recuperación híbrida (fase 2).

Los tests de embeddings usan HashingEmbedder: determinista, offline y
rápido. El embedder real (fastembed) se prueba aparte y se salta si no
está disponible.
"""

import sqlite3

import pytest

from coldmemory import HashingEmbedder, MemoryPipeline, TieredMemoryConfig, init_db
from coldmemory.tokens import estimate_tokens


@pytest.fixture
def db_path(tmp_path):
    conn = sqlite3.connect(tmp_path / "mem.db")
    init_db(conn)
    conn.close()
    return str(tmp_path / "mem.db")


@pytest.fixture
def pipeline(db_path):
    p = MemoryPipeline(db_path, TieredMemoryConfig(), embedder=HashingEmbedder())
    yield p
    p.close()


@pytest.fixture
def plain_pipeline(db_path):
    p = MemoryPipeline(db_path)  # sin embedder: fase 2 desactivada
    yield p
    p.close()


# ---------------------------------------------------------------------- #
# Estimación de tokens
# ---------------------------------------------------------------------- #


def test_estimate_tokens_basic():
    assert estimate_tokens("") == 0
    assert estimate_tokens(None) == 0
    n = estimate_tokens("hello world, this is a test sentence")
    assert 5 <= n <= 12  # cl100k_base da ~6-7 para esta frase


def test_estimate_tokens_monotonic():
    short = estimate_tokens("perro")
    long = estimate_tokens("perro " * 50)
    assert long > short * 10


def test_upsert_node_uses_real_tokenizer(pipeline):
    content = "texto de prueba para estimar tokens con el tokenizer real"
    pipeline.upsert_node("n1", "leaf", "N1", "resumen", content)
    row = pipeline.conn.execute(
        "SELECT token_cost FROM nodes WHERE id = 'n1'"
    ).fetchone()
    # El costo guardado debe coincidir con estimate_tokens, no con len//4.
    assert row["token_cost"] == estimate_tokens(content)


# ---------------------------------------------------------------------- #
# Embeddings: almacenamiento y búsqueda
# ---------------------------------------------------------------------- #


def test_vec_table_created(pipeline):
    assert pipeline._vec_enabled
    tables = [
        r["name"]
        for r in pipeline.conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    ]
    assert "node_embeddings" in tables


def test_embeddings_disabled_without_embedder(plain_pipeline):
    assert not plain_pipeline._vec_enabled
    plain_pipeline.upsert_node("n1", "leaf", "N1", "resumen", "contenido")
    assert plain_pipeline.search_similar("n1") == []


def test_store_and_retrieve_embeddings(pipeline):
    pipeline.upsert_node("dog", "leaf", "Perro corre", "animal doméstico que corre")
    pipeline.upsert_node("cat", "leaf", "Gato corre", "animal doméstico que maúlla")
    pipeline.upsert_node("physics", "leaf", "Física cuántica", "doce vector espacial")
    similar = pipeline.search_similar("dog", k=3)
    ids = [nid for nid, _ in similar]
    assert "dog" in ids
    # El nodo léxicamente más cercano (comparte "corre", "animal", "doméstico")
    # debe quedar por delante del nodo temáticamente ajeno.
    assert ids.index("cat") < ids.index("physics")


def test_upsert_replaces_embedding(pipeline):
    pipeline.upsert_node("n1", "leaf", "Alpha", "resumen uno")
    first = pipeline.conn.execute(
        "SELECT embedding FROM node_embeddings WHERE node_id = 'n1'"
    ).fetchone()
    pipeline.upsert_node("n1", "leaf", "Beta", "resumen dos")
    second = pipeline.conn.execute(
        "SELECT embedding FROM node_embeddings WHERE node_id = 'n1'"
    ).fetchone()
    assert first["embedding"] != second["embedding"]
    count = pipeline.conn.execute(
        "SELECT COUNT(*) FROM node_embeddings WHERE node_id = 'n1'"
    ).fetchone()[0]
    assert count == 1


# ---------------------------------------------------------------------- #
# Recuperación híbrida (RRF)
# ---------------------------------------------------------------------- #


def test_vector_seed_promotes_lexical_neighbor(pipeline):
    # El término tiene un error tipográfico: el MATCH de frase de FTS5 no
    # matchea, pero el embedding (trigramas) sí lo encuentra.
    pipeline.upsert_node("n1", "leaf", "Vapor engine", "historia de la industria")
    pipeline.promote_from_ssd(["vapwr engine"])
    assert "n1" in pipeline.warm_nodes
    assert pipeline.metrics.seeds_vector >= 1


def test_rrf_fusion_combines_fts_and_vector(pipeline):
    # Una consulta de frase que FTS5 no matchea; ambos nodos entran por la
    # lista vectorial a través de la fusión RRF.
    pipeline.upsert_node("n1", "leaf", "Correlación", "estadística")
    pipeline.upsert_node("n2", "leaf", "Covariance", "measure of joint variability")
    pipeline.promote_from_ssd(["correlacion covariance"])
    assert "n1" in pipeline.warm_nodes
    assert "n2" in pipeline.warm_nodes
    assert pipeline.metrics.seeds_vector == 2
    assert pipeline.metrics.promotions == 1


def test_vector_max_distance_filters(pipeline):
    # Umbral 0: solo sobreviven coincidencias exactas; un término ajeno no
    # debe promover nada por la vía vectorial.
    pipeline.cfg.vector_max_distance = 0.0
    pipeline.upsert_node("n1", "leaf", "Alpha", "resumen uno")
    pipeline.promote_from_ssd(["zzz unrelated query term"])
    assert "n1" not in pipeline.warm_nodes


def test_graph_expansion_still_works_with_embeddings(pipeline):
    pipeline.upsert_node("root", "anchor", "Root", "raíz")
    pipeline.upsert_node("child", "leaf", "Child", "hijo", "contenido")
    pipeline.add_edge("root", "child", "pertenece_a", 0.9)
    pipeline.promote_from_ssd(["root"])
    assert "child" in pipeline.warm_nodes


def test_archived_nodes_excluded_from_vector_search(pipeline):
    pipeline.upsert_node("n1", "leaf", "Alpha", "resumen uno")
    pipeline.upsert_node("n2", "leaf", "Alpha Two", "resumen dos")
    pipeline.conn.execute("UPDATE nodes SET is_archived = 1 WHERE id = 'n2'")
    pipeline.conn.commit()
    pipeline.promote_from_ssd(["alpha"])
    assert "n2" not in pipeline.warm_nodes