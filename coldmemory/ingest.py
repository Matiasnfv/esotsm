"""Ingesta de documentos reales al grafo de ColdMemory.

Convierte archivos markdown o texto plano en nodos del grafo:

- Un nodo `anchor` por documento (id = doc_id), con el título y el primer
  párrafo como resumen.
- Nodos `leaf` por sección/chunk (id = doc_id#NNN), con el encabezado como
  label, un resumen corto y el contenido completo.
- Aristas `contiene` del anchor hacia cada chunk.

La ingestión es idempotente por documento: al re-ingestar el mismo archivo,
los chunks anteriores de ese doc se reemplazan (sin duplicados). Los chunks
nuevos quedan sin aristas semánticas hasta que el co-acceso (fase 3) las
aprenda, o hasta que el agente las refuerce por uso.

CLI:
    python -m coldmemory.ingest ruta/a/docs --db memory.db
    python -m coldmemory.ingest doc1.md doc2.txt --chunk-tokens 250 --embedder none
"""

from __future__ import annotations

import argparse
import os
import re
import time
from dataclasses import dataclass, field

from .pipeline import MemoryPipeline
from .tokens import estimate_tokens

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str) -> str:
    slug = _NON_ALNUM_RE.sub("-", text.lower()).strip("-")
    return slug or "doc"


@dataclass
class IngestReport:
    doc_id: str
    path: str
    chunks: int = 0
    edges: int = 0
    tokens: int = 0
    replaced: int = 0
    elapsed_s: float = 0.0
    warnings: list[str] = field(default_factory=list)


def _slug_doc_id(path: str) -> str:
    return slugify(os.path.splitext(os.path.basename(path))[0])


def _first_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:160]
    return ""


def _split_markdown_sections(text: str) -> list[tuple[str | None, str]]:
    """Divide markdown en secciones (encabezado + cuerpo). El preámbulo antes
    del primer encabezado queda como sección con encabezado None."""
    sections: list[tuple[str | None, str]] = []
    current_heading: str | None = None
    current_lines: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            if current_lines or current_heading is not None or sections:
                sections.append((current_heading, "\n".join(current_lines).strip()))
            current_heading = match.group(2)
            current_lines = []
        else:
            current_lines.append(line)
    tail = "\n".join(current_lines).strip()
    if tail or current_heading is not None:
        sections.append((current_heading, tail))
    return [(h, body) for h, body in sections if h is not None or body]


def _split_text_chunks(text: str, chunk_tokens: int) -> list[str]:
    """Agrupa párrafos en chunks de <= chunk_tokens (con un margen del 50%
    para no trocear párrafos indivisibles)."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    limit = int(chunk_tokens * 1.5)
    for para in paragraphs:
        para_tokens = estimate_tokens(para)
        if para_tokens > limit:
            # Párrafo gigante: cortarlo por oraciones.
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buffer = ""
            for sentence in sentences:
                if estimate_tokens(buffer + " " + sentence) > chunk_tokens and buffer:
                    chunks.append(buffer.strip())
                    buffer = sentence
                else:
                    buffer = f"{buffer} {sentence}".strip()
            if buffer.strip():
                chunks.append(buffer.strip())
            continue
        if current and current_tokens + para_tokens > chunk_tokens:
            chunks.append("\n\n".join(current))
            current, current_tokens = [], 0
        current.append(para)
        current_tokens += para_tokens
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def ingest_document(
    pipeline: MemoryPipeline,
    path: str,
    doc_id: str | None = None,
    chunk_tokens: int = 300,
    relation: str = "contiene",
) -> IngestReport:
    """Ingesta un archivo markdown o texto plano al grafo de `pipeline`.

    Reemplaza los chunks anteriores del mismo documento (idempotente).
    """
    started = time.time()
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    if not text.strip():
        return IngestReport(doc_id=doc_id or slugify(path), path=path,
                            warnings=["archivo vacío"])

    doc_id = doc_id or _slug_doc_id(path)
    report = IngestReport(doc_id=doc_id, path=path)

    # Reemplazo idempotente: borrar chunks previos de este documento.
    old = pipeline.conn.execute(
        "SELECT id FROM nodes WHERE id = ? OR id LIKE ?", (doc_id, f"{doc_id}#%")
    ).fetchall()
    for row in old:
        pipeline.delete_node(row["id"])
    report.replaced = len(old)
    if pipeline._vec_enabled:
        pipeline.conn.execute(
            "DELETE FROM node_embeddings WHERE node_id = ? OR node_id LIKE ?",
            (doc_id, f"{doc_id}#%"),
        )
        pipeline.conn.commit()

    # Anchor del documento.
    title = os.path.splitext(os.path.basename(path))[0]
    sections = _split_markdown_sections(text)
    first_body = next((body for _, body in sections if body), "")
    pipeline.upsert_node(
        doc_id,
        "anchor",
        title,
        _first_line(first_body) or f"Documento {title}",
        full_content=None,
    )

    # Chunks: una sección markdown = un chunk; si es gigante, trocear.
    chunk_index = 0
    for heading, body in sections:
        pieces = (
            [body]
            if estimate_tokens(body) <= chunk_tokens * 1.5
            else _split_text_chunks(body, chunk_tokens)
        )
        for piece in pieces:
            if not piece.strip():
                continue
            chunk_id = f"{doc_id}#{chunk_index:03d}"
            label = heading if heading else f"{title} (intro)"
            if len(pieces) > 1:
                label = f"{label} — parte {chunk_index + 1}"
            pipeline.upsert_node(
                chunk_id,
                "leaf",
                label,
                _first_line(piece),
                full_content=piece,
            )
            pipeline.add_edge(doc_id, chunk_id, relation, 0.7)
            report.chunks += 1
            report.edges += 1
            report.tokens += estimate_tokens(piece)
            chunk_index += 1

    if report.chunks == 0:
        report.warnings.append("el documento no produjo chunks")
    report.elapsed_s = time.time() - started
    return report


def ingest_paths(
    pipeline: MemoryPipeline,
    paths: list[str],
    chunk_tokens: int = 300,
) -> list[IngestReport]:
    """Ingesta una lista de archivos (o directorios: toma *.md y *.txt)."""
    reports: list[IngestReport] = []
    for path in paths:
        if os.path.isdir(path):
            for name in sorted(os.listdir(path)):
                if name.lower().endswith((".md", ".txt", ".markdown")):
                    reports.append(
                        ingest_document(pipeline, os.path.join(path, name),
                                        chunk_tokens=chunk_tokens)
                    )
        else:
            reports.append(
                ingest_document(pipeline, path, chunk_tokens=chunk_tokens)
            )
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingesta documentos markdown/texto al grafo ColdMemory."
    )
    parser.add_argument("paths", nargs="+", help="archivos o directorios")
    parser.add_argument("--db", default="memory.db", help="ruta de la base SQLite")
    parser.add_argument("--chunk-tokens", type=int, default=300)
    parser.add_argument(
        "--embedder", default="none",
        choices=["none", "auto", "hash", "fastembed"],
        help="embeddings para búsqueda vectorial (fase 2)",
    )
    args = parser.parse_args(argv)

    from .schema import init_db
    import sqlite3

    db_dir = os.path.dirname(os.path.abspath(args.db))
    os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(args.db)
    init_db(conn)
    conn.close()

    from .embeddings import create_embedder

    pipeline = MemoryPipeline(args.db, embedder=create_embedder(args.embedder))
    reports = ingest_paths(pipeline, args.paths, chunk_tokens=args.chunk_tokens)
    for report in reports:
        status = "OK" if not report.warnings else "AVISO: " + "; ".join(report.warnings)
        print(f"[{status}] {report.path} -> doc '{report.doc_id}': "
              f"{report.chunks} chunks, {report.tokens} tokens, "
              f"{report.replaced} reemplazados ({report.elapsed_s:.2f}s)")
    pipeline.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())