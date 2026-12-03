"""Dobles de prueba: ninguna prueba consume la API."""

from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult

from agente_cv.schemas import DatosCV, Evaluacion, RequisitosPuesto

DATOS_COMPLETOS: dict[str, Any] = DatosCV(
    nombre="Alex Ejemplo",
    email="alex@example.com",
    educacion=["Tecnicatura"],
    habilidades=["Python"],
).model_dump()


class EvaluadorFalso:
    """Devuelve las notas indicadas, en orden."""

    def __init__(self, *notas: int) -> None:
        self.notas = list(notas)
        self.llamadas = 0

    async def evaluar(
        self, texto_original: str, cv_ats: str, puesto: RequisitosPuesto
    ) -> Evaluacion:
        self.llamadas += 1
        return Evaluacion(nota=self.notas.pop(0), mejoras=["Ordenar las secciones"])


class ModeloFalso(GenericFakeChatModel):
    """Modelo guionado que además registra lo que recibe en cada llamada."""

    recibidos: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ModeloFalso":
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.recibidos.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def modelo_con_guion(*respuestas: AIMessage) -> ModeloFalso:
    return ModeloFalso(messages=iter(respuestas), recibidos=[])


def llamada(nombre: str, indice: int, **args: Any) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": nombre, "args": args, "id": f"call_{indice}"}]
    )


def preparar(indice: int, puesto: str = "backend python") -> AIMessage:
    return llamada("preparar_analisis", indice, datos_cv=DATOS_COMPLETOS, puesto=puesto)


def evaluar(indice: int, cv: str = "CV ATS") -> AIMessage:
    return llamada("evaluar_ats", indice, cv_ats=cv)


@pytest.fixture
def texto_cv() -> str:
    return "Alex Ejemplo, alex@example.com. Tecnicatura. Python. Busco backend python."
