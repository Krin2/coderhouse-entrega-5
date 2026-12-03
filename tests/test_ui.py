from conftest import EvaluadorFalso, evaluar, modelo_con_guion, preparar
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from rich.console import Console

from agente_cv.config import Configuracion
from agente_cv.graph import construir_grafo
from agente_cv.runner import ejecutar_turno
from agente_cv.ui import Interfaz, describir_progreso


async def test_cada_paso_se_avisa_una_vez_y_solo_el_turno_actual(texto_cv: str) -> None:
    modelo = modelo_con_guion(preparar(1), evaluar(2), AIMessage("listo"), AIMessage("otra"))
    grafo = construir_grafo(Configuracion(), InMemorySaver(), modelo, EvaluadorFalso(9))
    avisos: list[AnyMessage] = []

    assert await ejecutar_turno(grafo, "a", texto_cv, 10, avisos.append) == "listo"
    assert [m.type for m in avisos] == ["ai", "tool", "ai", "tool", "ai"]

    avisos.clear()
    await ejecutar_turno(grafo, "a", "¿y?", 10, avisos.append)
    assert [m.text for m in avisos] == ["otra"]

    lineas = [texto for texto, _ in describir_progreso(AIMessage("hola"), 3)]
    assert lineas == []


def test_describe_evaluacion_y_errores() -> None:
    nota = ToolMessage(
        content='{"nota": 7, "intento": 2, "desglose": {"encaje": 3},'
        ' "palabras_clave_ausentes": ["Docker"]}',
        tool_call_id="1",
    )
    texto = "\n".join(t for t, _ in describir_progreso(nota, 3))
    assert "Evaluación 2 de 3: nota 7/10" in texto
    assert "encaje 3/4" in texto and "Docker" in texto

    fallo = ToolMessage(content="La herramienta falló (OSError).", tool_call_id="2")
    assert "OSError" in describir_progreso(fallo, 3)[0][0]


def test_los_corchetes_del_texto_no_se_interpretan_como_formato() -> None:
    consola = Console(record=True, width=80)
    Interfaz(3, consola).respuesta("[bold]literal[/bold] [/]")
    assert "[bold]literal[/bold] [/]" in consola.export_text()
