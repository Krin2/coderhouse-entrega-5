"""Evaluador de CV ATS basado en un LLM liviano con salida estructurada."""

from typing import Any, Protocol

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from agente_cv.schemas import Evaluacion, RequisitosPuesto

INSTRUCCIONES = """Eres un evaluador estricto de currículums para sistemas ATS.
Puntúa el CV ATS de 0 a 10 para el puesto indicado según:
- Palabras clave del puesto respaldadas por el texto original (3 puntos).
- Estructura ATS: secciones claras, texto plano, sin tablas ni columnas (3 puntos).
- Logros concretos y cuantificados cuando el original aporta cifras (2 puntos).
- Redacción clara, breve y sin errores (2 puntos).
Reglas:
- Si el CV ATS incluye experiencia, cifras, estudios o habilidades que no están en el
  texto original, la nota máxima es 4 y la primera mejora debe pedir eliminarlos.
- No restes puntos por palabras clave que la persona no tiene.
- No propongas inventar información.
- Responde con la nota y como máximo 3 mejoras de una sola frase corta."""


PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(INSTRUCCIONES),
        (
            "human",
            "PUESTO: {puesto}\n"
            "PALABRAS CLAVE: {palabras_clave}\n"
            "REQUISITOS: {requisitos}\n\n"
            "TEXTO ORIGINAL DEL USUARIO:\n{texto_original}\n\n"
            "CV ATS A EVALUAR:\n{cv_ats}",
        ),
    ]
)


def crear_modelo_evaluador(modelo: str) -> Runnable[Any, Any]:
    llm = ChatOpenAI(
        model=modelo,
        reasoning_effort="none",
        max_tokens=500,
        timeout=60,
        max_retries=2,
    )
    return llm.with_structured_output(Evaluacion)


class Evaluador(Protocol):
    async def evaluar(
        self, texto_original: str, cv_ats: str, puesto: RequisitosPuesto
    ) -> Evaluacion: ...


class EvaluadorLLM:
    """Implementación que consulta un modelo de OpenAI."""

    def __init__(self, modelo: str, salida: Runnable[Any, Any] | None = None) -> None:
        """`salida` permite reemplazar el modelo en las pruebas."""
        self._cadena = PROMPT | (salida or crear_modelo_evaluador(modelo))

    async def evaluar(
        self, texto_original: str, cv_ats: str, puesto: RequisitosPuesto
    ) -> Evaluacion:
        resultado = await self._cadena.ainvoke(
            {
                "puesto": puesto.nombre,
                "palabras_clave": ", ".join(puesto.palabras_clave),
                "requisitos": "; ".join(puesto.requisitos),
                "texto_original": texto_original,
                "cv_ats": cv_ats,
            }
        )
        return Evaluacion.model_validate(resultado, from_attributes=True)
