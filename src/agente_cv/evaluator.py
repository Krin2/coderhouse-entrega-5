"""Evaluador de CV ATS basado en un LLM liviano con salida estructurada."""

from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage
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


class Evaluador(Protocol):
    async def evaluar(
        self, texto_original: str, cv_ats: str, puesto: RequisitosPuesto
    ) -> Evaluacion: ...


class EvaluadorLLM:
    """Implementación que consulta un modelo de OpenAI."""

    def __init__(self, modelo: str) -> None:
        llm = ChatOpenAI(
            model=modelo,
            reasoning_effort="none",
            max_tokens=500,
            timeout=60,
            max_retries=2,
        )
        self._llm = llm.with_structured_output(Evaluacion)

    async def evaluar(
        self, texto_original: str, cv_ats: str, puesto: RequisitosPuesto
    ) -> Evaluacion:
        consulta = (
            f"PUESTO: {puesto.nombre}\n"
            f"PALABRAS CLAVE: {', '.join(puesto.palabras_clave)}\n"
            f"REQUISITOS: {'; '.join(puesto.requisitos)}\n\n"
            f"TEXTO ORIGINAL DEL USUARIO:\n{texto_original}\n\n"
            f"CV ATS A EVALUAR:\n{cv_ats}"
        )
        resultado = await self._llm.ainvoke(
            [SystemMessage(INSTRUCCIONES), HumanMessage(consulta)]
        )
        return Evaluacion.model_validate(resultado, from_attributes=True)
