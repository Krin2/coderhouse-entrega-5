"""Estado del grafo y funciones para consultarlo."""

from collections.abc import Sequence
from typing import Any, NotRequired

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import MessagesState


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


def texto_original(mensajes: Sequence[AnyMessage]) -> str:
    """Todo lo que escribió el usuario: es la única fuente válida de datos del CV."""
    return "\n\n".join(m.text for m in mensajes_usuario(mensajes))
