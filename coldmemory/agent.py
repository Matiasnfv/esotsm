"""Integración de ColdMemory con un LLM real.

Diseño provider-agnóstico: el agente recibe un callable `llm(messages) -> str`.
`OpenAICompatibleLLM` cubre OpenAI, Groq, DeepSeek, Ollama (/v1), LM Studio y
cualquier endpoint compatible, sin SDKs (solo `requests`). `MockLLM` permite
probar el ciclo completo offline.

Flujo por turno (`MemoryAgent.ask`):

1. Extracción heurística de keywords del prompt del usuario (sin coste LLM).
2. `promote_from_ssd(keywords)` — caché miss → trae el vecindario.
3. `build_hot_context(keywords)` — selecciona qué se inyecta al prompt.
4. El bloque de memoria va en el system prompt; el historial reciente se
   adjunta como mensajes user/assistant.
5. Llamada al LLM; la respuesta entra al historial.
6. `cool_down_turn()` — decaimiento, co-acceso y flush periódico.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .pipeline import MemoryPipeline, WarmNode

# Stopwords español + inglés para la extracción heurística de keywords.
_STOPWORDS = frozenset("""
el la los las un una unos unas de del al a en con por para sin sobre entre
es son ser está están estado que qué no sí pero como cómo cuando donde
quién quiénes más menos ya también muy te le nos os me se
the a an and or but if then else of to in on at for with without from by
about as is are was were be been being this that these those what which
who whom how when where why do does did not no yes i you he she it we they
my your our their his her its
""".split())

_TOKEN_RE = re.compile(r"[\wáéíóúüñÁÉÍÓÚÜÑ]+", re.UNICODE)


def extract_keywords(text: str, max_keywords: int = 8) -> list[str]:
    """Keywords heurísticas: tokens con acentos conservados, sin stopwords,
    en orden de aparición y sin duplicados. Un agente real podría sustituirla
    por extracción con LLM; la heurística es gratis y suficiente para
    sembrar la memoria."""
    keywords: list[str] = []
    for token in _TOKEN_RE.findall(text.lower()):
        if len(token) <= 2 or token in _STOPWORDS or token in keywords:
            continue
        keywords.append(token)
        if len(keywords) >= max_keywords:
            break
    return keywords


class OpenAICompatibleLLM:
    """Adapter mínimo de chat completions para endpoints OpenAI-compatible.

    Ejemplos de base_url:
    - OpenAI:      https://api.openai.com/v1
    - Groq:        https://api.groq.com/openai/v1
    - DeepSeek:    https://api.deepseek.com/v1
    - Ollama:      http://localhost:11434/v1  (api_key se ignora)
    - LM Studio:   http://localhost:1234/v1   (api_key se ignora)
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature

    def __call__(self, messages: list[dict[str, str]]) -> str:
        import requests

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.model,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


class MockLLM:
    """LLM determinista para tests y demos offline. Devuelve un eco de la
    última pregunta e expone los mensajes recibidos en `last_messages`."""

    def __init__(self, prefix: str = "[mock] "):
        self.prefix = prefix
        self.last_messages: list[dict[str, str]] = []

    def __call__(self, messages: list[dict[str, str]]) -> str:
        self.last_messages = messages
        question = messages[-1]["content"]
        return f"{self.prefix}{question}"


@dataclass
class AgentTurn:
    question: str
    keywords: list[str]
    context_nodes: list[WarmNode]
    answer: str


class MemoryAgent:
    """Agente LLM con memoria ColdMemory de tres capas."""

    BASE_INSTRUCTIONS = (
        "Eres un asistente con memoria persistente. Responde usando la "
        "memoria relevante provista y el historial reciente. Si la memoria "
        "no contiene la información necesaria, dilo explícitamente."
    )

    def __init__(
        self,
        pipeline: MemoryPipeline,
        llm,
        max_history: int = 6,
    ):
        self.pipeline = pipeline
        self.llm = llm
        self.max_history = max_history
        self.history: list[dict[str, str]] = []
        self.last_turn: AgentTurn | None = None

    def build_system_prompt(self, context_nodes: list[WarmNode]) -> str:
        parts = [self.BASE_INSTRUCTIONS]
        if context_nodes:
            blocks = []
            for node in context_nodes:
                content = node.full_content or node.summary
                blocks.append(f"[{node.node_type}: {node.label}]\n{content}")
            parts.append("MEMORIA RELEVANTE:\n" + "\n\n".join(blocks))
        return "\n\n".join(parts)

    def ask(self, question: str) -> AgentTurn:
        """Un turno completo: keywords -> promoción -> contexto caliente ->
        LLM -> historial -> enfriamiento."""
        keywords = extract_keywords(question)
        self.pipeline.promote_from_ssd(keywords)
        context = self.pipeline.build_hot_context(keywords)

        messages = [{"role": "system", "content": self.build_system_prompt(context)}]
        messages.extend(self.history[-self.max_history :])
        messages.append({"role": "user", "content": question})

        answer = self.llm(messages)

        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})
        self.pipeline.cool_down_turn()

        self.last_turn = AgentTurn(
            question=question, keywords=keywords, context_nodes=context, answer=answer
        )
        return self.last_turn