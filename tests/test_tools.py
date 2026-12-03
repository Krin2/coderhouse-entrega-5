import json
from typing import Any

import pytest
from conftest import DATOS_COMPLETOS, EvaluadorFalso
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agente_cv.database import buscar_puesto
from agente_cv.schemas import Evaluacion, RequisitosPuesto
from agente_cv.tools import crear_herramientas


async def ejecutar(
    evaluador: Any, nombre: str, estado: dict[str, Any], **args: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Invoca una herramienta y devuelve (respuesta al modelo, cambios de estado)."""
    herramienta = {h.name: h for h in crear_herramientas(evaluador)}[nombre]
    comando = await herramienta.ainvoke(
        {
            "name": nombre,
            "type": "tool_call",
            "id": "call_1",
            "args": {**args, "estado": estado},
        }
    )
    assert isinstance(comando, Command)
    cambios: dict[str, Any] = dict(comando.update)  # type: ignore[arg-type]
    return json.loads(cambios.pop("messages")[0].content), cambios


async def estado_listo(**extra: Any) -> dict[str, Any]:
    ficha = await buscar_puesto("backend python")
    assert ficha is not None
    return {
        "messages": [HumanMessage("mi cv")],
        "puesto": ficha.model_dump(),
        "ultimo_puesto": ficha.nombre,
        **extra,
    }


async def test_cv_incompleto_pide_datos() -> None:
    respuesta, cambios = await ejecutar(
        EvaluadorFalso(),
        "preparar_analisis",
        {"messages": [HumanMessage("hola")]},
        datos_cv={"nombre": "Sam"},
        puesto="Analista de Datos",
    )
    assert respuesta["estado"] == "incompleto"
    assert "habilidades" in respuesta["campos_faltantes"]
    assert cambios["puesto"] is None


async def test_puesto_inexistente_sugiere_otros() -> None:
    respuesta, _ = await ejecutar(
        EvaluadorFalso(),
        "preparar_analisis",
        {"messages": [HumanMessage("hola")]},
        datos_cv=DATOS_COMPLETOS,
        puesto="astronauta",
    )
    assert respuesta["puestos_sugeridos"]


async def test_cambiar_de_puesto_sin_mensaje_nuevo_no_reinicia_intentos() -> None:
    estado = await estado_listo(intentos=3, marca_preparacion=1)
    _, cambios = await ejecutar(
        EvaluadorFalso(), "preparar_analisis", estado, datos_cv=DATOS_COMPLETOS, puesto="devops"
    )
    assert "intentos" not in cambios

    estado["messages"].append(HumanMessage("ahora quiero devops"))
    _, cambios = await ejecutar(
        EvaluadorFalso(), "preparar_analisis", estado, datos_cv=DATOS_COMPLETOS, puesto="devops"
    )
    assert cambios["intentos"] == 0


async def test_puesto_fallido_en_medio_no_oculta_el_cambio() -> None:
    estado = await estado_listo(intentos=1, mejor_nota=7, mejor_cv="CV BACKEND", marca_preparacion=1)
    estado["messages"].append(HumanMessage("astronauta"))
    _, cambios = await ejecutar(
        EvaluadorFalso(),
        "preparar_analisis",
        estado,
        datos_cv=DATOS_COMPLETOS,
        puesto="astronauta",
    )
    estado.update(cambios)

    estado["messages"].append(HumanMessage("mejor devops"))
    _, cambios = await ejecutar(
        EvaluadorFalso(), "preparar_analisis", estado, datos_cv=DATOS_COMPLETOS, puesto="devops"
    )
    assert (cambios["intentos"], cambios["mejor_cv"]) == (0, "")


async def test_evaluar_sin_preparar_devuelve_error() -> None:
    respuesta, _ = await ejecutar(
        EvaluadorFalso(), "evaluar_ats", {"messages": []}, cv_ats="cv"
    )
    assert "preparar_analisis" in respuesta["error"]


async def test_evaluar_conserva_la_mejor_version() -> None:
    estado = await estado_listo(intentos=1, mejor_nota=7, mejor_cv="bueno")
    respuesta, cambios = await ejecutar(EvaluadorFalso(5), "evaluar_ats", estado, cv_ats="peor")
    assert respuesta["nota"] == 5
    assert (cambios["mejor_nota"], cambios["mejor_cv"]) == (7, "bueno")


async def test_tercer_intento_marca_el_limite_y_el_cuarto_se_bloquea() -> None:
    evaluador = EvaluadorFalso(6)
    respuesta, cambios = await ejecutar(
        evaluador, "evaluar_ats", await estado_listo(intentos=2), cv_ats="cv"
    )
    assert cambios["marca_limite"] == 1
    assert "iteraciones más" in respuesta["siguiente_paso"]

    respuesta, _ = await ejecutar(
        evaluador, "evaluar_ats", await estado_listo(intentos=3), cv_ats="cv"
    )
    assert "agotaron" in respuesta["error"]
    assert evaluador.llamadas == 1


async def test_fallo_del_evaluador_no_consume_intento() -> None:
    class EvaluadorRoto:
        async def evaluar(
            self, texto_original: str, cv_ats: str, puesto: RequisitosPuesto
        ) -> Evaluacion:
            raise TimeoutError

    respuesta, cambios = await ejecutar(
        EvaluadorRoto(), "evaluar_ats", await estado_listo(), cv_ats="cv"
    )
    assert "TimeoutError" in respuesta["error"]
    assert cambios == {}


@pytest.mark.parametrize("primera", ["evaluar_ats", "autorizar_mas_iteraciones"])
async def test_limite_agotado_con_nota_aprobada_no_bloquea_el_hilo(primera: str) -> None:
    """El tercer intento aprobó (no hay marca) y el usuario pide otro cambio."""
    estado = await estado_listo(intentos=3, mejor_nota=10)
    args = {"cv_ats": "cv"} if primera == "evaluar_ats" else {}
    respuesta, cambios = await ejecutar(EvaluadorFalso(), primera, estado, **args)
    assert "error" in respuesta
    assert cambios == {"marca_limite": 1}

    estado.update(cambios)
    estado["messages"].append(HumanMessage("sí, más iteraciones"))
    _, cambios = await ejecutar(EvaluadorFalso(), "autorizar_mas_iteraciones", estado)
    assert cambios == {"intentos": 0, "marca_limite": None}


async def test_autorizacion_exige_respuesta_del_usuario() -> None:
    estado = await estado_listo(intentos=3, marca_limite=1)
    respuesta, cambios = await ejecutar(EvaluadorFalso(), "autorizar_mas_iteraciones", estado)
    assert "error" in respuesta and cambios == {}

    estado["messages"].append(HumanMessage("sí, seguí"))
    respuesta, cambios = await ejecutar(EvaluadorFalso(), "autorizar_mas_iteraciones", estado)
    assert cambios == {"intentos": 0, "marca_limite": None}
