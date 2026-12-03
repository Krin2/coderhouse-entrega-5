from typing import Any

import pytest
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda

from agente_cv.database import buscar_puesto
from agente_cv.evaluator import INSTRUCCIONES, EvaluadorLLM, calificar, palabras_ausentes
from agente_cv.schemas import RequisitosPuesto, Rubrica


def rubrica(**cambios: Any) -> Rubrica:
    base: dict[str, Any] = {
        "estructura": 2,
        "logros": 2,
        "redaccion": 2,
        "datos_inventados": [],
        "mejoras": [],
    }
    return Rubrica(**{**base, **cambios})


def puesto_de_prueba() -> RequisitosPuesto:
    return RequisitosPuesto(
        nombre="X", palabras_clave=["SQL", "Estadística", "CI/CD", "Dashboards"], requisitos=[]
    )


def test_palabras_clave_por_termino_completo_sin_acentos_y_con_plural() -> None:
    texto = "MySQL, estadisticas y ci/cd. Un dashboard."
    assert palabras_ausentes(texto, puesto_de_prueba().palabras_clave) == ["SQL"]


@pytest.mark.parametrize(
    ("cv", "nota"),
    [("SQL estadística CI/CD dashboards", 10), ("SQL dashboards", 8), ("nada", 6)],
)
def test_la_nota_depende_del_encaje_con_el_puesto(cv: str, nota: int) -> None:
    assert calificar(rubrica(), puesto_de_prueba(), cv).nota == nota


def test_datos_inventados_limitan_la_nota_y_encabezan_las_mejoras() -> None:
    evaluacion = calificar(
        rubrica(datos_inventados=["Certificación AWS"], mejoras=["a", "b", "c"]),
        puesto_de_prueba(),
        "SQL estadística CI/CD dashboards",
    )
    assert evaluacion.nota == 4
    assert "Certificación AWS" in evaluacion.mejoras[0]
    assert len(evaluacion.mejoras) == 3


async def test_cadena_lcel_arma_el_prompt_y_calcula_la_nota() -> None:
    recibidos: list[ChatPromptValue] = []

    def modelo(prompt: ChatPromptValue) -> Rubrica:
        recibidos.append(prompt)
        return rubrica(redaccion=1)

    puesto = await buscar_puesto("devops")
    assert puesto is not None
    evaluador = EvaluadorLLM("sin-uso", salida=RunnableLambda(modelo))

    resultado = await evaluador.evaluar("original con {llaves}", "Linux y Git {x}", puesto)

    assert resultado.desglose == {"encaje": 1, "estructura": 2, "logros": 2, "redaccion": 1}
    assert resultado.nota == 6
    assert "Docker" in resultado.palabras_clave_ausentes
    sistema, consulta = recibidos[0].to_messages()
    assert sistema.content == INSTRUCCIONES
    assert "Ingeniero DevOps" in consulta.content
    assert "original con {llaves}" in consulta.content
