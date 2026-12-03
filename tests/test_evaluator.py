from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda

from agente_cv.database import buscar_puesto
from agente_cv.evaluator import INSTRUCCIONES, EvaluadorLLM
from agente_cv.schemas import Evaluacion


async def test_cadena_lcel_arma_el_prompt_y_devuelve_la_evaluacion() -> None:
    recibidos: list[ChatPromptValue] = []

    def modelo(prompt: ChatPromptValue) -> Evaluacion:
        recibidos.append(prompt)
        return Evaluacion(nota=7, mejoras=["m"])

    puesto = await buscar_puesto("devops")
    assert puesto is not None
    evaluador = EvaluadorLLM("sin-uso", salida=RunnableLambda(modelo))

    resultado = await evaluador.evaluar("original con {llaves}", "ats {x}", puesto)

    assert resultado.nota == 7
    sistema, consulta = recibidos[0].to_messages()
    assert sistema.content == INSTRUCCIONES
    assert "Ingeniero DevOps" in consulta.content
    assert "original con {llaves}" in consulta.content
    assert "ats {x}" in consulta.content
