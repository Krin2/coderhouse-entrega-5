import asyncio
from pathlib import Path

import pytest
from conftest import EvaluadorFalso, evaluar, llamada, modelo_con_guion, preparar
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agente_cv.config import Configuracion
from agente_cv.graph import construir_grafo
from agente_cv.memory import recortar_historial
from agente_cv.runner import configuracion_hilo, ejecutar_turno
from agente_cv.schemas import Evaluacion, RequisitosPuesto

CONFIG = Configuracion()


def llamadas_respondidas(mensajes: list[BaseMessage]) -> bool:
    pedidas = {c["id"] for m in mensajes if isinstance(m, AIMessage) for c in m.tool_calls}
    respondidas = {m.tool_call_id for m in mensajes if isinstance(m, ToolMessage)}
    return bool(pedidas) and pedidas == respondidas


async def test_peor_ciclo_entra_en_recursion_limit_10(texto_cv: str) -> None:
    """Preparar + 3 evaluaciones + pregunta final; luego 3 intentos más autorizados."""
    modelo = modelo_con_guion(
        preparar(1),
        evaluar(2),
        evaluar(3),
        evaluar(4),
        AIMessage("¿Querés 3 iteraciones más?"),
        llamada("autorizar_mas_iteraciones", 5),
        evaluar(6),
        evaluar(7),
        evaluar(8),
        AIMessage("¿Seguimos?"),
    )
    evaluador = EvaluadorFalso(5, 6, 7, 7, 8, 8)
    grafo = construir_grafo(CONFIG, InMemorySaver(), modelo, evaluador)

    assert await ejecutar_turno(grafo, "a", texto_cv, 10) == "¿Querés 3 iteraciones más?"
    assert await ejecutar_turno(grafo, "a", "Sí", 10) == "¿Seguimos?"
    assert evaluador.llamadas == 6


async def test_el_modelo_no_puede_autoautorizarse(texto_cv: str) -> None:
    modelo = modelo_con_guion(
        preparar(1),
        evaluar(2),
        llamada("autorizar_mas_iteraciones", 3),
        AIMessage("fin"),
    )
    config = Configuracion(max_intentos=1)
    grafo = construir_grafo(config, InMemorySaver(), modelo, EvaluadorFalso(5))
    await ejecutar_turno(grafo, "a", texto_cv, 10)
    estado = (await grafo.aget_state(configuracion_hilo("a", 10))).values
    assert estado["intentos"] == 1
    assert "aún no respondió" in estado["messages"][-2].content


async def test_limite_de_pasos_deja_el_hilo_utilizable(texto_cv: str) -> None:
    modelo = modelo_con_guion(preparar(1), evaluar(2), evaluar(3), AIMessage("sigo vivo"))
    grafo = construir_grafo(CONFIG, InMemorySaver(), modelo, EvaluadorFalso(5, 6))

    respuesta = await ejecutar_turno(grafo, "a", texto_cv, 5)
    assert "límite de pasos" in respuesta
    assert await ejecutar_turno(grafo, "a", "¿seguís ahí?", 10) == "sigo vivo"

    assert llamadas_respondidas(modelo.recibidos[-1])


async def test_memoria_persiste_al_reabrir_y_se_aisla_por_hilo(
    tmp_path: Path, texto_cv: str
) -> None:
    ruta = str(tmp_path / "checkpoints.sqlite")
    async with AsyncSqliteSaver.from_conn_string(ruta) as saver:
        modelo = modelo_con_guion(preparar(1), evaluar(2), AIMessage("CV listo"))
        grafo = construir_grafo(CONFIG, saver, modelo, EvaluadorFalso(9))
        await ejecutar_turno(grafo, "hilo-1", texto_cv, 10)

    async with AsyncSqliteSaver.from_conn_string(ruta) as saver:
        modelo = modelo_con_guion(AIMessage("recuerdo"), AIMessage("nuevo"))
        grafo = construir_grafo(CONFIG, saver, modelo, EvaluadorFalso())

        await ejecutar_turno(grafo, "hilo-1", "¿y la nota?", 10)
        assert any(texto_cv == m.content for m in modelo.recibidos[-1])
        assert "Mejor nota: 9" in modelo.recibidos[-1][0].content

        await ejecutar_turno(grafo, "hilo-2", "hola", 10)
        assert len(modelo.recibidos[-1]) == 2


async def test_hilo_interrumpido_a_mitad_de_herramienta_se_recupera(texto_cv: str) -> None:
    evaluando = asyncio.Event()

    class EvaluadorColgado(EvaluadorFalso):
        async def evaluar(
            self, texto_original: str, cv_ats: str, puesto: RequisitosPuesto
        ) -> Evaluacion:
            evaluando.set()
            return await asyncio.Future()

    modelo = modelo_con_guion(preparar(1), evaluar(2), AIMessage("sigo vivo"))
    grafo = construir_grafo(CONFIG, InMemorySaver(), modelo, EvaluadorColgado())

    turno = asyncio.create_task(ejecutar_turno(grafo, "a", texto_cv, 10))
    await asyncio.wait_for(evaluando.wait(), 5)
    turno.cancel()  # es lo que hace asyncio ante Ctrl+C
    with pytest.raises(asyncio.CancelledError):
        await turno
    assert await ejecutar_turno(grafo, "a", "¿seguís ahí?", 10) == "sigo vivo"
    assert llamadas_respondidas(modelo.recibidos[-1])


async def test_excepcion_en_herramienta_vuelve_al_modelo(
    monkeypatch: pytest.MonkeyPatch, texto_cv: str
) -> None:
    async def base_caida(nombre: str) -> None:
        raise OSError("sin disco")

    monkeypatch.setattr("agente_cv.tools.buscar_puesto", base_caida)
    modelo = modelo_con_guion(preparar(1), AIMessage("No pude consultar la base"))
    grafo = construir_grafo(CONFIG, InMemorySaver(), modelo, EvaluadorFalso())

    assert await ejecutar_turno(grafo, "a", texto_cv, 10) == "No pude consultar la base"
    assert "OSError" in modelo.recibidos[-1][-1].content


async def test_corte_con_intentos_agotados_pregunta_y_permite_autorizar(texto_cv: str) -> None:
    modelo = modelo_con_guion(
        preparar(1, "astronauta"),  # puesto inexistente: el reintento consume dos pasos
        preparar(2),
        evaluar(3),
        evaluar(4),
        evaluar(5),
        llamada("autorizar_mas_iteraciones", 6),
        AIMessage("sigo"),
    )
    grafo = construir_grafo(CONFIG, InMemorySaver(), modelo, EvaluadorFalso(5, 6, 7))

    respuesta = await ejecutar_turno(grafo, "a", texto_cv, 10)
    assert "límite de pasos" in respuesta and "3 iteraciones más" in respuesta

    assert await ejecutar_turno(grafo, "a", "sí", 10) == "sigo"
    estado = (await grafo.aget_state(configuracion_hilo("a", 10))).values
    assert (estado["intentos"], estado["marca_limite"]) == (0, None)


def test_recorte_conserva_el_cv_aunque_no_sea_el_primer_mensaje() -> None:
    cv = HumanMessage("CV " + "dato " * 100)
    correo = HumanMessage("mi correo es a@b.com")
    mensajes = [
        HumanMessage("hola"),
        AIMessage("x" * 5_000),
        cv,
        AIMessage("y" * 5_000),
        correo,
        preparar(1),
        ToolMessage(content="z" * 5_000, tool_call_id="call_1"),
        HumanMessage("turno actual"),
    ]
    assert recortar_historial(mensajes, 2_000) == [cv, correo, mensajes[-1]]


def test_recorte_incluye_el_primer_turno_si_cabe_e_ignora_metadatos() -> None:
    razonamiento = [{"type": "reasoning", "encrypted_content": "r" * 9_000}]
    mensajes = [HumanMessage("hola"), AIMessage(content=razonamiento), HumanMessage("sigo")]
    assert recortar_historial(mensajes, 1_000) == mensajes


def test_recorte_conserva_cv_y_turno_actual() -> None:
    mensajes = [
        HumanMessage("CV original"),
        AIMessage("x" * 5_000),
        HumanMessage("turno viejo"),
        AIMessage("y" * 5_000),
        HumanMessage("turno actual"),
        preparar(1),
        ToolMessage(content="ok", tool_call_id="call_1"),
    ]
    recorte = recortar_historial(mensajes, 1_000)
    assert recorte == [mensajes[0], *mensajes[4:]]
    assert recortar_historial(mensajes, 100_000) == mensajes
