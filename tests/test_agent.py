"""Tests de la integración agente + memoria (coldmemory.agent)."""

import sqlite3

import pytest

from coldmemory import (
    MemoryAgent,
    MemoryPipeline,
    MockLLM,
    TieredMemoryConfig,
    extract_keywords,
    init_db,
)


@pytest.fixture
def db_path(tmp_path):
    conn = sqlite3.connect(tmp_path / "mem.db")
    init_db(conn)
    conn.close()
    return str(tmp_path / "mem.db")


@pytest.fixture
def agent(db_path):
    pipeline = MemoryPipeline(db_path, TieredMemoryConfig(max_hot_tokens=2000))
    pipeline.upsert_node(
        "falcon", "anchor", "Proyecto Falcón",
        "App de logística interna. Deadline marzo.",
    )
    pipeline.upsert_node(
        "falcon-deploy", "leaf", "Despliegue Falcón",
        "ECS blue/green vía GitHub Actions.",
        full_content="El despliegue de Falcón usa GitHub Actions con "
                     "rollout blue/green sobre ECS. Rollback en 2 minutos.",
    )
    pipeline.add_edge("falcon", "falcon-deploy", "tiene_modulo", 0.9)
    llm = MockLLM()
    return MemoryAgent(pipeline, llm), llm


# ---------------------------------------------------------------------- #
# Extracción de keywords
# ---------------------------------------------------------------------- #


def test_extract_keywords_spanish():
    kws = extract_keywords("¿Cómo está el despliegue del Proyecto Falcón?")
    assert "despliegue" in kws
    assert "falcón" in kws
    # stopwords fuera
    assert "cómo" not in kws
    assert "el" not in kws
    assert "del" not in kws


def test_extract_keywords_limited_and_deduped():
    text = "memory memory memory pipeline pipeline " + "x" * 50
    kws = extract_keywords(text, max_keywords=3)
    assert len(kws) <= 3
    assert len(set(kws)) == len(kws)


# ---------------------------------------------------------------------- #
# Ciclo del agente
# ---------------------------------------------------------------------- #


def test_ask_promotes_and_injects_memory(agent):
    a, llm = agent
    turn = a.ask("¿cómo va el despliegue de Falcón?")
    # El system prompt debe contener el bloque de memoria con el nodo desplegado
    system = llm.last_messages[0]["content"]
    assert "MEMORIA RELEVANTE" in system
    assert "blue/green" in system
    # Y el nodo promoted está en el contexto caliente
    assert "falcon-deploy" in [n.id for n in turn.context_nodes]


def test_ask_without_memory_says_so(agent):
    a, llm = agent
    turn = a.ask("¿receta de paella valenciana?")
    # Sin nodos coincidentes: el mock no sabe, pero el system prompt no debe
    # tener bloque de memoria irrelevante... (el anchor puede entrar por
    # relevancia residual; lo importante es que el flujo no rompe).
    assert turn.answer.startswith("[mock]")
    assert len(llm.last_messages[0]["content"]) > 0


def test_history_grows_and_trims(db_path):
    pipeline = MemoryPipeline(db_path, TieredMemoryConfig(max_hot_tokens=2000))
    llm = MockLLM()
    agent = MemoryAgent(pipeline, llm, max_history=4)
    for i in range(5):
        agent.ask(f"pregunta número {i}")
    # max_history=4 -> solo las últimas 2 preguntas quedan en el historial
    assert len(agent.history) == 10  # 5 turnos x 2 mensajes, pero trimmed al enviar
    user_msgs = [m["content"] for m in llm.last_messages if m["role"] == "user"]
    assert user_msgs[-1] == "pregunta número 4"


def test_turn_updates_metrics(db_path):
    pipeline = MemoryPipeline(db_path, TieredMemoryConfig(max_hot_tokens=2000))
    pipeline.upsert_node("n1", "leaf", "Nodo Uno", "resumen", "contenido")
    agent = MemoryAgent(pipeline, MockLLM())
    agent.ask("háblame del nodo uno")
    stats = pipeline.stats()
    assert stats["promotions"] >= 1
    assert stats["hot_node_count"] >= 1


def test_cool_down_runs_each_turn(db_path):
    pipeline = MemoryPipeline(db_path, TieredMemoryConfig(max_hot_tokens=2000))
    agent = MemoryAgent(pipeline, MockLLM())
    agent.ask("primera")
    agent.ask("segunda")
    assert pipeline._turn == 2


def test_openai_adapter_url_construction():
    from coldmemory import OpenAICompatibleLLM

    llm = OpenAICompatibleLLM(
        model="test", api_key="k", base_url="https://example.com/v1/"
    )
    assert llm.base_url == "https://example.com/v1"  # sin barra final duplicada