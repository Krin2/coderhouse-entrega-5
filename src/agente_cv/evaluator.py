"""Evaluador de CV ATS: un LLM liviano juzga la calidad y el código calcula la nota.

El encaje con el puesto se mide contando palabras clave, para que no dependa de la
benevolencia del modelo.
"""

import re
from typing import Any, Protocol

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from agente_cv.database import normalizar
from agente_cv.schemas import Evaluacion, RequisitosPuesto, Rubrica

PUNTOS_ENCAJE = 4
NOTA_MAXIMA_CON_INVENTOS = 4

INSTRUCCIONES = """Eres un reclutador exigente que revisa currículums para sistemas ATS.
Ante la duda, asigna el puntaje menor. No evalúes las palabras clave: se cuentan aparte.

estructura (0 a 2):
  2 = encabezado con contacto, perfil, experiencia, educación y habilidades, cada
      sección con título propio, en texto plano y con viñetas.
  1 = se entiende, pero faltan secciones, títulos o viñetas, o sobra texto ajeno al CV.
  0 = texto corrido o desordenado.
logros (0 a 2):
  2 = la mayoría de las experiencias muestran resultados con cifras.
  1 = hay alguna cifra o resultado concreto, pero predominan las tareas genéricas.
  0 = ninguna cifra ni resultado concreto, aunque el texto original tampoco los tenga.
redaccion (0 a 2):
  2 = profesional, concisa, con verbos de acción y sin errores.
  1 = correcta pero informal, vaga o repetitiva (por ejemplo "hice", "me gusta", "ayudaba").
  0 = con errores o poco profesional.
datos_inventados: experiencia, cifras, cargos, estudios o habilidades del CV ATS que no
  se desprenden del texto original. Reformular o resumir no es inventar.
  El texto original puede incluir preguntas del asistente como contexto: solo cuenta lo
  que responde la persona. Si responde que sí, confirma lo preguntado; lo que niega, no
  responde o solo aparece en la pregunta cuenta como inventado.
mejoras: como máximo 3, de una frase, sin proponer inventar información."""

PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(INSTRUCCIONES),
        (
            "human",
            "PUESTO: {puesto}\n"
            "REQUISITOS: {requisitos}\n\n"
            "TEXTO ORIGINAL DEL USUARIO:\n{texto_original}\n\n"
            "CV ATS A EVALUAR:\n{cv_ats}",
        ),
    ]
)


def palabras_ausentes(cv_ats: str, palabras_clave: list[str]) -> list[str]:
    """Palabras clave que no aparecen como término completo (admite singular y plural)."""
    texto = normalizar(cv_ats)

    def aparece(palabra: str) -> bool:
        termino = normalizar(palabra)
        if len(termino) > 4:  # no recortar siglas como AWS o CSS
            termino = termino.removesuffix("s")
        return re.search(rf"(?<![a-z0-9]){re.escape(termino)}s?(?![a-z0-9])", texto) is not None

    return [palabra for palabra in palabras_clave if not aparece(palabra)]


def calificar(rubrica: Rubrica, puesto: RequisitosPuesto, cv_ats: str) -> Evaluacion:
    """Suma el encaje con el puesto (0 a 4) a los puntajes del LLM (0 a 6)."""
    ausentes = palabras_ausentes(cv_ats, puesto.palabras_clave)
    total = len(puesto.palabras_clave)
    encaje = int(PUNTOS_ENCAJE * (total - len(ausentes)) / total + 0.5) if total else 0
    desglose = {
        "encaje": encaje,
        "estructura": rubrica.estructura,
        "logros": rubrica.logros,
        "redaccion": rubrica.redaccion,
    }
    nota = sum(desglose.values())
    mejoras = list(rubrica.mejoras)
    if rubrica.datos_inventados:
        nota = min(nota, NOTA_MAXIMA_CON_INVENTOS)
        mejoras.insert(0, f"Elimina datos no respaldados: {'; '.join(rubrica.datos_inventados)}")
    return Evaluacion(
        nota=nota, mejoras=mejoras, desglose=desglose, palabras_clave_ausentes=ausentes
    )


def crear_modelo_evaluador(modelo: str) -> Runnable[Any, Any]:
    llm = ChatOpenAI(
        model=modelo,
        reasoning_effort="none",
        max_tokens=600,
        timeout=60,
        max_retries=2,
    )
    return llm.with_structured_output(Rubrica)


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
                "requisitos": "; ".join(puesto.requisitos),
                "texto_original": texto_original,
                "cv_ats": cv_ats,
            }
        )
        rubrica = Rubrica.model_validate(resultado, from_attributes=True)
        return calificar(rubrica, puesto, cv_ats)
