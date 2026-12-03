"""Recorte del historial que se envía al modelo ("estado sucio").

El estado persistido conserva todos los mensajes; solo se acota lo que ve el LLM.
"""

from collections.abc import Sequence

from langchain_core.messages import AnyMessage, HumanMessage


def _tamano(mensajes: Sequence[AnyMessage]) -> int:
    total = 0
    for mensaje in mensajes:
        total += len(str(mensaje.content))
        total += len(str(getattr(mensaje, "tool_calls", "") or ""))
    return total


def _dividir_en_turnos(mensajes: Sequence[AnyMessage]) -> list[list[AnyMessage]]:
    """Un turno empieza con un mensaje del usuario e incluye todo lo que le sigue."""
    turnos: list[list[AnyMessage]] = []
    for mensaje in mensajes:
        if isinstance(mensaje, HumanMessage) or not turnos:
            turnos.append([])
        turnos[-1].append(mensaje)
    return turnos


def recortar_historial(mensajes: Sequence[AnyMessage], max_caracteres: int) -> list[AnyMessage]:
    """Descarta turnos antiguos completos hasta aproximarse al máximo indicado.

    Siempre conserva el primer mensaje del usuario (el CV original) y el turno actual.
    Al cortar por turnos nunca separa una llamada a herramienta de su resultado.
    """
    if _tamano(mensajes) <= max_caracteres:
        return list(mensajes)
    turnos = _dividir_en_turnos(mensajes)
    if len(turnos) < 2:
        return list(mensajes)

    primero = turnos[0][:1]
    recientes = [turnos[-1]]
    usado = _tamano(primero) + _tamano(turnos[-1])
    for turno in reversed(turnos[1:-1]):
        usado += _tamano(turno)
        if usado > max_caracteres:
            break
        recientes.insert(0, turno)
    return primero + [mensaje for turno in recientes for mensaje in turno]
