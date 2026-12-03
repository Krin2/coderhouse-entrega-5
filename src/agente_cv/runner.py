"""Ejecución de un turno de conversación sobre un hilo persistente."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError

from agente_cv.graph import Grafo


def configuracion_hilo(thread_id: str, recursion_limit: int) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}


async def ejecutar_turno(grafo: Grafo, thread_id: str, texto: str, recursion_limit: int) -> str:
    """Envía un mensaje del usuario y devuelve la respuesta final del agente."""
    config = configuracion_hilo(thread_id, recursion_limit)
    try:
        estado = await grafo.ainvoke({"messages": [HumanMessage(texto)]}, config)
    except GraphRecursionError:
        return await _cerrar_por_limite(grafo, config)
    return str(estado["messages"][-1].text)


async def _cerrar_por_limite(grafo: Grafo, config: RunnableConfig) -> str:
    """Deja el hilo en un estado válido tras llegar al límite de pasos.

    Una llamada a herramienta sin respuesta haría fallar el siguiente turno, así que
    se responde como cancelada antes de agregar el mensaje final.
    """
    estado = (await grafo.aget_state(config)).values
    ultimo = estado["messages"][-1]
    cancelaciones = [
        ToolMessage(content="Cancelada: se alcanzó el límite de pasos.", tool_call_id=c["id"])
        for c in getattr(ultimo, "tool_calls", [])
    ]
    texto = "Detuve el proceso al llegar al límite de pasos del grafo."
    if mejor_cv := estado.get("mejor_cv"):
        texto += f"\n\nMejor versión hasta ahora (nota {estado.get('mejor_nota')}):\n\n{mejor_cv}"
    await grafo.aupdate_state(
        config, {"messages": [*cancelaciones, AIMessage(content=texto)]}, as_node="agente"
    )
    return texto
