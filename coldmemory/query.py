"""CLI de consulta y almacenamiento de memoria ColdMemory.

Pensado para uso desde cualquier cwd (proyecto o no):

Recall (qué memoria aplica a una pregunta):
    python -m coldmemory.query "¿cómo se despliega?" --db .coldmemory/memory.db

Almacenar un hecho nuevo:
    python -m coldmemory.query --remember "El deploy usa blue/green" \
        --label "Deploy" --db .coldmemory/memory.db

Inspección:
    python -m coldmemory.query --stats --db .coldmemory/memory.db
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from urllib.parse import urlparse

from .agent import extract_keywords
from .pipeline import MemoryPipeline
from .tokens import estimate_tokens


def _open(db_path: str, embedder_kind: str) -> MemoryPipeline:
    from .embeddings import create_embedder
    from .schema import init_db
    import sqlite3

    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    conn = sqlite3.connect(db_path)
    init_db(conn)
    conn.close()
    return MemoryPipeline(db_path, embedder=create_embedder(embedder_kind))


def _recall(pipeline: MemoryPipeline, question: str, top: int) -> int:
    keywords = extract_keywords(question)
    pipeline.promote_from_ssd(keywords)
    context = pipeline.build_hot_context(keywords)
    print(f"keywords: {keywords}")
    if not context:
        print("(sin memoria relevante)")
        return 1
    for node in context[:top]:
        content = node.full_content or node.summary
        print(f"\n[{node.node_type}: {node.label}]")
        print(content)
    return 0


def _remember(
    pipeline: MemoryPipeline, text: str, label: str | None, node_type: str
) -> int:
    text = text.strip()
    if not text:
        print("nada que guardar")
        return 1
    if not label:
        first_line = next((l.strip() for l in text.splitlines() if l.strip()), "nota")
        label = first_line[:60]
    slug = "".join(c if c.isalnum() else "-" for c in label.lower()).strip("-")
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=4).hexdigest()
    node_id = f"nota-{slug[:40]}-{digest}"
    pipeline.upsert_node(
        node_id,
        node_type,
        label,
        text.splitlines()[0][:160],
        full_content=text,
    )
    print(f"guardado: {node_id} ({estimate_tokens(text)} tokens)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Consulta y almacenamiento de memoria ColdMemory."
    )
    parser.add_argument("question", nargs="?", help="pregunta a consultar")
    parser.add_argument("--db", default=".coldmemory/memory.db")
    parser.add_argument("--top", type=int, default=5, help="nodos a imprimir")
    parser.add_argument(
        "--embedder", default="none",
        choices=["none", "auto", "hash", "fastembed"],
    )
    parser.add_argument("--remember", metavar="TEXTO", help="guardar este texto")
    parser.add_argument("--label", help="etiqueta para --remember")
    parser.add_argument(
        "--type", default="leaf", choices=["anchor", "concept", "leaf"],
        dest="node_type",
    )
    parser.add_argument("--stats", action="store_true", help="mostrar métricas")
    args = parser.parse_args(argv)

    if not args.question and not args.remember and not args.stats:
        parser.print_help()
        return 1

    pipeline = _open(args.db, args.embedder)
    try:
        if args.remember:
            return _remember(pipeline, args.remember, args.label, args.node_type)
        if args.stats:
            stats = pipeline.stats()
            for key, value in stats.items():
                print(f"{key}: {value}")
            return 0
        return _recall(pipeline, args.question, args.top)
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())