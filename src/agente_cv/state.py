"""Estado del grafo y funciones para consultarlo."""

from collections.abc import Sequence
from typing import Any, NotRequired

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import MessagesState

MAX_CARACTERES_PREGUNTA = 1_000


class EstadoAgente(MessagesState):
    """Historial de mensajes (heredado) más los datos de trabajo de la sesión.

    Se guardan diccionarios y tipos simples para que el checkpointer los serialice
    sin depender de clases propias.
    """

    datos_cv: NotRequired[dict[str, Any] | None]
    puesto: NotRequired[dict[str, Any] | None]
    ultimo_puesto: NotRequired[str]
    """Último puesto listo para evaluar; no se borra si una preparación falla."""
    intentos: NotRequired[int]
    mejor_nota: NotRequired[int | None]
    mejor_cv: NotRequired[str]
    marca_preparacion: NotRequired[int]
    """Mensajes del usuario que había al preparar el análisis."""
    marca_limite: NotRequired[int | None]
    """Mensajes del usuario que había al agotar los intentos."""


def mensajes_usuario(mensajes: Sequence[AnyMessage]) -> list[HumanMessage]:
    return [m for m in mensajes if isinstance(m, HumanMessage)]


def _preguntas(texto: str) -> str:
    """Los párrafos con preguntas; deja fuera los CV redactados por el asistente."""
    parrafos = [p.strip() for p in texto.split("\n\n") if "?" in p]
    return "\n".join(parrafos)[-MAX_CARACTERES_PREGUNTA:]


def texto_original(mensajes: Sequence[AnyMessage]) -> str:
    """Lo que escribió el usuario, con las preguntas que estaba respondiendo.

    Solo sus mensajes aportan datos del CV; las preguntas del asistente se incluyen
    para que respuestas como "sí, con las dos" se entiendan.
    """
    partes: list[str] = []
    preguntas = ""
    for mensaje in mensajes:
        if isinstance(mensaje, AIMessage) and not mensaje.tool_calls:
            preguntas = _preguntas(mensaje.text)
        elif isinstance(mensaje, HumanMessage):
            if preguntas:
                partes.append(
                    f"[PREGUNTA DEL ASISTENTE, no aporta datos]\n{preguntas}\n"
                    f"[RESPUESTA DE LA PERSONA]\n{mensaje.text}"
                )
                preguntas = ""
            else:
                partes.append(mensaje.text)
    return "\n\n".join(partes)
