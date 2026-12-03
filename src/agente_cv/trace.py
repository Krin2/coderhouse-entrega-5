"""Exportación de la traza ReAct de un hilo a JSON."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from agente_cv.config import Configuracion
from agente_cv.graph import Grafo
from agente_cv.runner import configuracion_hilo


def _observacion(contenido: str) -> Any:
    try:
        return json.loads(contenido)
    except json.JSONDecodeError:
        return contenido


def construir_traza(mensajes: Sequence[AnyMessage]) -> list[dict[str, Any]]:
    """Agrupa los mensajes en turnos con sus pasos de acción y observación.

    `paso` numera los pasos del grafo dentro del turno, los que cuenta recursion_limit.
    """
    turnos: list[dict[str, Any]] = []
    paso = 0
    nombres = {
        c["id"]: c["name"] for m in mensajes if isinstance(m, AIMessage) for c in m.tool_calls
    }
    for mensaje in mensajes:
        if isinstance(mensaje, HumanMessage):
            turnos.append({**mensaje.response_metadata, "usuario": mensaje.text, "pasos": []})
            paso = 0
            continue
        paso += 1
        registro: dict[str, Any] = {"paso": paso}
        if isinstance(mensaje, ToolMessage):
            registro.update(
                nodo="tools",
                tipo="observacion",
                herramienta=nombres.get(mensaje.tool_call_id),
                resultado=_observacion(str(mensaje.content)),
            )
        elif isinstance(mensaje, AIMessage) and mensaje.tool_calls:
            registro.update(
                nodo="agente",
                tipo="accion",
                razonamiento=str(mensaje.text),
                llamadas=[
                    {"herramienta": c["name"], "argumentos": c["args"]} for c in mensaje.tool_calls
                ],
            )
        else:
            registro.update(nodo="agente", tipo="respuesta", contenido=str(mensaje.text))
        turnos[-1]["pasos"].append(registro)
    return turnos


async def exportar_traza(grafo: Grafo, thread_id: str, config: Configuracion, ruta: Path) -> None:
    """Escribe en `ruta` la conversación completa guardada para el hilo."""
    estado = await grafo.aget_state(configuracion_hilo(thread_id, config.recursion_limit))
    traza = {
        "thread_id": thread_id,
        "modelo": config.modelo,
        "modelo_evaluador": config.modelo_evaluador,
        "recursion_limit": config.recursion_limit,
        "max_intentos": config.max_intentos,
        "nota_minima": config.nota_minima,
        "turnos": construir_traza(estado.values.get("messages", [])),
    }
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(traza, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
