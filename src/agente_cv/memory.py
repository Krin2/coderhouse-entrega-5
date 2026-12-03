"""Recorte del historial que se envía al modelo ("estado sucio").

El estado persistido conserva todos los mensajes; solo se acota lo que ve el LLM.
"""

import json
from collections.abc import Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage


def _tamano(mensajes: Sequence[AnyMessage]) -> int:
    """Caracteres útiles: el texto y los argumentos de las llamadas, sin metadatos."""
    total = 0
    for mensaje in mensajes:
        total += len(mensaje.text)
        if isinstance(mensaje, AIMessage) and mensaje.tool_calls:
            total += len(json.dumps([c["args"] for c in mensaje.tool_calls], ensure_ascii=False))
    return total


def _dividir_en_turnos(mensajes: Sequence[AnyMessage]) -> list[list[AnyMessage]]:
    """Un turno empieza con un mensaje del usuario e incluye todo lo que le sigue."""
    turnos: list[list[AnyMessage]] = []
    for mensaje in mensajes:
        if isinstance(mensaje, HumanMessage) or not turnos:
            turnos.append([])
        turnos[-1].append(mensaje)
    return turnos


def _aporta_datos(turno: Sequence[AnyMessage]) -> bool:
    return any(
        c["name"] == "preparar_analisis"
        for m in turno
        if isinstance(m, AIMessage)
        for c in m.tool_calls
    )


def recortar_historial(mensajes: Sequence[AnyMessage], max_caracteres: int) -> list[AnyMessage]:
    """Descarta turnos antiguos completos hasta aproximarse al máximo indicado.

    Siempre conserva el turno actual y, de los turnos descartados, los mensajes del
    usuario con datos del CV: los que se analizaron y el más largo, esté donde esté.
    Al cortar por turnos nunca separa una llamada a herramienta de su resultado.
    """
    if _tamano(mensajes) <= max_caracteres:
        return list(mensajes)
    *anteriores, actual = _dividir_en_turnos(mensajes)
    if not anteriores:
        return list(mensajes)

    mas_largo = max((turno[0] for turno in anteriores), key=lambda m: len(m.text))
    fijos = [
        turno[:1] if turno[0] is mas_largo or _aporta_datos(turno) else []
        for turno in anteriores
    ]
    usado = _tamano(actual) + sum(_tamano(f) for f in fijos)

    primer_completo = len(anteriores)
    for indice in reversed(range(len(anteriores))):
        usado += _tamano(anteriores[indice]) - _tamano(fijos[indice])
        if usado > max_caracteres:
            break
        primer_completo = indice

    conservados = fijos[:primer_completo] + anteriores[primer_completo:] + [actual]
    return [mensaje for grupo in conservados for mensaje in grupo]
