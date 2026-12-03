"""Ejecución de un turno de conversación sobre un hilo persistente."""

import os
from collections.abc import Callable
from datetime import datetime

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError

from agente_cv.graph import Grafo


def configuracion_hilo(thread_id: str, recursion_limit: int) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}


async def ejecutar_turno(
    grafo: Grafo,
    thread_id: str,
    texto: str,
    recursion_limit: int,
    avisar: Callable[[AnyMessage], None] | None = None,
) -> str:
    """Envía un mensaje del usuario y devuelve la respuesta final del agente.

    `avisar` recibe cada mensaje nuevo (llamadas y resultados) a medida que ocurre.
    """
    config = configuracion_hilo(thread_id, recursion_limit)
    # Un error o un Ctrl+C anterior pueden haber dejado una llamada sin responder.
    await _cerrar_pendientes(grafo, config, "El turno anterior se interrumpió.")
    entrada = {"messages": [_mensaje_usuario(texto)]}
    mensajes: list[AnyMessage] = []
    vistos: int | None = None
    try:
        async for estado in grafo.astream(entrada, config, stream_mode="values"):
            mensajes = estado["messages"]
            if vistos is not None and avisar:
                for mensaje in mensajes[vistos:]:
                    avisar(mensaje)
            vistos = len(mensajes)
    except GraphRecursionError:
        return await _cerrar_por_limite(grafo, config)
    return str(mensajes[-1].text)


def _mensaje_usuario(texto: str) -> HumanMessage:
    """Anota cuándo y en qué proceso llegó el mensaje (no se envía al modelo)."""
    origen = {"fecha": datetime.now().astimezone().isoformat(timespec="seconds"), "pid": os.getpid()}
    return HumanMessage(texto, response_metadata=origen)


async def _cerrar_pendientes(grafo: Grafo, config: RunnableConfig, texto: str) -> bool:
    """Si el hilo terminó en llamadas sin resultado, las cancela y cierra el turno.

    La API del modelo rechaza un historial con llamadas a herramientas sin respuesta.
    """
    mensajes = (await grafo.aget_state(config)).values.get("messages", [])
    llamadas = getattr(mensajes[-1], "tool_calls", []) if mensajes else []
    if not llamadas:
        return False
    cancelaciones = [
        ToolMessage(content=f"Cancelada. {texto}", tool_call_id=c["id"]) for c in llamadas
    ]
    await grafo.aupdate_state(
        config, {"messages": [*cancelaciones, AIMessage(content=texto)]}, as_node="agente"
    )
    return True


async def _cerrar_por_limite(grafo: Grafo, config: RunnableConfig) -> str:
    """Responde con la mejor versión y deja el hilo en un estado válido."""
    estado = (await grafo.aget_state(config)).values
    texto = "Detuve el proceso al llegar al límite de pasos del grafo."
    if mejor_cv := estado.get("mejor_cv"):
        texto += f"\n\nMejor versión hasta ahora (nota {estado.get('mejor_nota')}):\n\n{mejor_cv}"
    if not await _cerrar_pendientes(grafo, config, texto):
        await grafo.aupdate_state(config, {"messages": [AIMessage(content=texto)]}, as_node="agente")
    return texto
