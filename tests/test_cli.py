import json
import os
from pathlib import Path

from conftest import EvaluadorFalso, evaluar, modelo_con_guion, preparar
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agente_cv.config import Configuracion
from agente_cv.graph import construir_grafo
from agente_cv.runner import ejecutar_turno
from agente_cv.sesion import componer_mensaje
from agente_cv.trace import exportar_traza


async def test_traza_registra_el_ciclo_react(tmp_path: Path, texto_cv: str) -> None:
    config = Configuracion()
    modelo = modelo_con_guion(preparar(1), evaluar(2), AIMessage("CV listo"))
    grafo = construir_grafo(config, InMemorySaver(), modelo, EvaluadorFalso(9))
    await ejecutar_turno(grafo, "t", texto_cv, 10)

    ruta = tmp_path / "trazas" / "t.json"
    await exportar_traza(grafo, "t", config, ruta)
    traza = json.loads(ruta.read_text(encoding="utf-8"))

    pasos = traza["turnos"][0]["pasos"]
    assert [p["tipo"] for p in pasos] == [
        "accion", "observacion", "accion", "observacion", "respuesta",
    ]
    assert pasos[1]["herramienta"] == "preparar_analisis"
    assert pasos[3]["resultado"]["nota"] == 9
    assert traza["recursion_limit"] == 10
    assert traza["turnos"][0]["pid"] == os.getpid()
    assert traza["turnos"][0]["fecha"]


def test_mensaje_combina_texto_y_archivo(tmp_path: Path) -> None:
    cv = tmp_path / "cv.txt"
    cv.write_text("Mi CV", encoding="utf-8-sig")
    assert componer_mensaje("Revisalo", cv) == "Revisalo\n\nMi CV"
    assert componer_mensaje(None, None) == ""
