"""Definición del grafo ReAct: agente (LLM) <-> herramientas."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agente_cv.config import Configuracion
from agente_cv.evaluator import Evaluador, EvaluadorLLM
from agente_cv.memory import recortar_historial
from agente_cv.prompts import instrucciones
from agente_cv.state import EstadoAgente
from agente_cv.tools import crear_herramientas

Grafo = CompiledStateGraph[Any, Any, Any, Any]


def crear_modelo(config: Configuracion) -> BaseChatModel:
    return ChatOpenAI(
        model=config.modelo,
        reasoning_effort="low",
        max_tokens=4_000,
        timeout=90,
        max_retries=2,
    )


def describir_error(error: Exception) -> str:
    """Convierte cualquier fallo de una herramienta en una observación para el modelo."""
    return (
        f"La herramienta falló ({type(error).__name__}). "
        "Corrige los argumentos y reintenta una vez; si persiste, avisa al usuario."
    )


def construir_grafo(
    config: Configuracion,
    checkpointer: BaseCheckpointSaver[Any],
    modelo: BaseChatModel | None = None,
    evaluador: Evaluador | None = None,
) -> Grafo:
    """Compila el grafo. `modelo` y `evaluador` se pueden reemplazar en las pruebas."""
    herramientas = crear_herramientas(
        evaluador or EvaluadorLLM(config.modelo_evaluador),
        max_intentos=config.max_intentos,
        nota_minima=config.nota_minima,
    )
    # Sin llamadas en paralelo: dos evaluaciones en un paso pisarían el contador.
    llm = (modelo or crear_modelo(config)).bind_tools(herramientas, parallel_tool_calls=False)

    async def agente(estado: EstadoAgente) -> dict[str, Any]:
        sistema = instrucciones(estado, config.nota_minima, config.max_intentos)
        historial = recortar_historial(estado["messages"], config.max_caracteres_historial)
        respuesta = await llm.ainvoke([SystemMessage(sistema), *historial])
        return {"messages": [respuesta]}

    grafo = StateGraph(EstadoAgente)
    grafo.add_node("agente", agente)
    grafo.add_node("tools", ToolNode(herramientas, handle_tool_errors=describir_error))
    grafo.add_edge(START, "agente")
    grafo.add_conditional_edges("agente", tools_condition)
    grafo.add_edge("tools", "agente")
    return grafo.compile(checkpointer=checkpointer)
