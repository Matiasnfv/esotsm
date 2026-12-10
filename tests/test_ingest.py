"""Tests de la ingesta de documentos (coldmemory.ingest)."""

import sqlite3

import pytest

from coldmemory import MemoryPipeline, TieredMemoryConfig, init_db
from coldmemory.ingest import ingest_document, ingest_paths, slugify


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


@pytest.fixture
def doc_md(tmp_path):
    path = tmp_path / "guia-deploy.md"
    path.write_text(
        "# Guía de despliegue\n\n"
        "Documento interno del equipo de plataforma. Última revisión: 2026.\n\n"
        "## Pipeline\n\n"
        "El pipeline corre tests, construye la imagen y la publica.\n\n"
        "## Rollout\n\n"
        "El rollout es blue/green con rollback en dos minutos.\n\n"
        "## Monitoreo\n\n"
        "Dashboards en Grafana, alertas por Slack.\n",
        encoding="utf-8",
    )
    return str(path)


# ---------------------------------------------------------------------- #


def test_slugify():
    assert slugify("Guía de Despliegue!") == "gu-a-de-despliegue"
    assert slugify("???") == "doc"


def test_ingest_creates_anchor_and_chunks(pipeline, doc_md):
    report = ingest_document(pipeline, doc_md)
    # 4 chunks: la sección del H1 (intro) + Pipeline + Rollout + Monitoreo
    assert report.chunks == 4
    assert report.doc_id == "guia-deploy"
    nodes = pipeline.conn.execute(
        "SELECT id, node_type, label FROM nodes ORDER BY id"
    ).fetchall()
    ids = [r["id"] for r in nodes]
    anchor = "guia-deploy"
    assert anchor in ids
    assert f"{anchor}#000" in ids
    edges = pipeline.conn.execute(
        "SELECT COUNT(*) FROM edges WHERE relation = 'contiene'"
    ).fetchone()[0]
    assert edges == 4
    assert report.edges == 4


def test_ingest_preamble_becomes_intro_chunk(pipeline, tmp_path):
    path = tmp_path / "sin_heading.md"
    path.write_text("Texto suelto antes de cualquier encabezado.\n", encoding="utf-8")
    report = ingest_document(pipeline, str(path))
    assert report.chunks == 1
    # El slug convierte el guion bajo en guion medio.
    label = pipeline.conn.execute(
        "SELECT label FROM nodes WHERE id = 'sin-heading#000'"
    ).fetchone()["label"]
    assert "intro" in label


def test_reingest_is_idempotent(pipeline, doc_md):
    first = ingest_document(pipeline, doc_md)
    count_after_first = pipeline.conn.execute(
        "SELECT COUNT(*) FROM nodes"
    ).fetchone()[0]
    second = ingest_document(pipeline, doc_md)
    count_after_second = pipeline.conn.execute(
        "SELECT COUNT(*) FROM nodes"
    ).fetchone()[0]
    assert second.replaced == first.chunks + 1  # chunks viejos + anchor viejo
    assert count_after_second == count_after_first


def test_ingest_changed_content_replaces_chunks(pipeline, tmp_path):
    path = tmp_path / "cambios.md"
    path.write_text("## Sección uno\n\ncontenido uno\n", encoding="utf-8")
    ingest_document(pipeline, str(path))
    path.write_text(
        "## Sección uno\n\ncontenido uno\n\n## Sección dos\n\ncontenido dos\n",
        encoding="utf-8",
    )
    report = ingest_document(pipeline, str(path))
    assert report.chunks == 2
    labels = [
        r["label"]
        for r in pipeline.conn.execute(
            "SELECT label FROM nodes WHERE id LIKE 'cambios#%' ORDER BY id"
        ).fetchall()
    ]
    assert labels == ["Sección uno", "Sección dos"]


def test_large_section_is_split(pipeline, tmp_path):
    path = tmp_path / "largo.md"
    paragraph = "Oración larga de relleno para forzar el troceo. " * 5
    path.write_text(
        "## Único\n\n" + "\n\n".join([paragraph] * 10) + "\n", encoding="utf-8"
    )
    report = ingest_document(pipeline, str(path), chunk_tokens=100)
    assert report.chunks > 1
    for row in pipeline.conn.execute(
        "SELECT token_cost FROM nodes WHERE id LIKE 'largo#%'"
    ).fetchall():
        assert row["token_cost"] > 0


def test_empty_file_warns(pipeline, tmp_path):
    path = tmp_path / "vacio.md"
    path.write_text("   \n", encoding="utf-8")
    report = ingest_document(pipeline, str(path))
    assert report.chunks == 0
    assert report.warnings


def test_ingest_paths_directory(pipeline, tmp_path):
    (tmp_path / "a.md").write_text("## A\n\ncontenido a\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("texto plano simple\n", encoding="utf-8")
    (tmp_path / "ignorado.png").write_bytes(b"\x00")
    reports = ingest_paths(pipeline, [str(tmp_path)])
    doc_ids = {r.doc_id for r in reports}
    assert doc_ids == {"a", "b"}


def test_ingested_nodes_are_retrievable(pipeline, doc_md):
    ingest_document(pipeline, doc_md)
    pipeline.promote_from_ssd(["rollout"])
    hot_ids = {n.id for n in pipeline.build_hot_context(["rollout"])}
    assert any(nid.startswith("guia-deploy#") for nid in hot_ids)