from pathlib import Path
from unittest.mock import Mock

import openai
import pytest
from conftest import EvaluadorFalso, ModeloFalso, evaluar, modelo_con_guion, preparar
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from rich.console import Console

from agente_cv.config import Configuracion
from agente_cv.graph import construir_grafo
from agente_cv.main import main
from agente_cv.sesion import Sesion
from agente_cv.ui import Interfaz


def crear_sesion(modelo: ModeloFalso, *notas: int) -> tuple[Sesion, Console]:
    config = Configuracion()
    consola = Console(record=True, width=1000)
    interfaz = Interfaz(config.max_intentos, consola)
    interfaz.errores = consola
    grafo = construir_grafo(config, InMemorySaver(), modelo, EvaluadorFalso(*notas))
    return Sesion(grafo, config, "../raro id", interfaz), consola


async def test_cv_adjunto_viaja_en_el_siguiente_mensaje(tmp_path: Path) -> None:
    cv = tmp_path / "mi cv.txt"
    cv.write_text("Alex, Python", encoding="utf-8")
    modelo = modelo_con_guion(AIMessage("a"), AIMessage("b"))
    sesion, _ = crear_sesion(modelo)

    assert await sesion.atender(f'/cv "{cv}"')
    await sesion.atender("backend")
    assert modelo.recibidos[-1][-1].content == "backend\n\nAlex, Python"
    await sesion.atender("gracias")
    assert modelo.recibidos[-1][-1].content == "gracias"


async def test_guardar_escribe_el_mejor_cv_y_protege_la_entrada(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, texto_cv: str
) -> None:
    monkeypatch.chdir(tmp_path)
    entrada = tmp_path / "original.txt"
    entrada.write_text(texto_cv, encoding="utf-8")
    modelo = modelo_con_guion(preparar(1), evaluar(2, "CV FINAL"), AIMessage("listo"))
    sesion, consola = crear_sesion(modelo, 9)

    await sesion.atender("/guardar")
    await sesion.atender(f"/cv {entrada}")
    await sesion.atender("backend")
    await sesion.atender("/guardar")
    await sesion.atender(f"/guardar {entrada}")
    await sesion.atender("/guardar salida.py")

    guardados = list((tmp_path / "salidas").iterdir())
    assert [g.name for g in guardados] == ["cv____raro_id.txt"]
    assert guardados[0].read_text(encoding="utf-8") == "CV FINAL\n"
    assert entrada.read_text(encoding="utf-8") == texto_cv
    salida = consola.export_text()
    assert "Todavía no hay" in salida
    assert "es el CV de entrada" in salida
    assert "debe terminar en .txt" in salida


async def test_comandos_informativos_y_salida() -> None:
    sesion, consola = crear_sesion(modelo_con_guion())
    for linea in ("\ufeff/ayuda", "/puestos", "/nada", "/cv", ""):
        assert await sesion.atender(linea)
    assert not await sesion.atender("/salir")
    salida = consola.export_text()
    assert "/guardar" in salida and "Analista de Datos" in salida
    assert "Comando desconocido" in salida and "Indica la ruta" in salida


async def test_error_de_api_se_explica_y_conserva_el_cv(tmp_path: Path) -> None:
    class ModeloSinRed(ModeloFalso):
        def _generate(self, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
            raise openai.APIConnectionError(request=Mock(headers={}))

    cv = tmp_path / "cv.txt"
    cv.write_text("datos", encoding="utf-8")
    sesion, consola = crear_sesion(ModeloSinRed(messages=iter([])))
    await sesion.atender(f"/cv {cv}")

    assert await sesion.atender("hola")
    assert sesion.cv_pendiente == "datos"
    assert "No se pudo conectar con OpenAI" in consola.export_text()


def test_sin_clave_termina_con_mensaje_claro(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("agente_cv.main.cargar_configuracion", Configuracion)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit) as salida:
        main(["--mensaje", "hola"])
    assert salida.value.code == 2
    assert "Falta OPENAI_API_KEY" in capsys.readouterr().err


@pytest.mark.parametrize("destino", ["cv.txt", "traza.py"])
def test_traza_no_puede_pisar_el_cv_ni_usar_otra_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destino: str
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cv.txt").write_text("mi cv", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--cv", "cv.txt", "--traza", destino])
    assert (tmp_path / "cv.txt").read_text(encoding="utf-8") == "mi cv"


async def test_adjuntar_el_archivo_de_salida_se_rechaza(tmp_path: Path) -> None:
    destino = tmp_path / "cv.txt"
    destino.write_text("datos", encoding="utf-8")
    sesion, consola = crear_sesion(modelo_con_guion())
    sesion.salida = destino
    assert await sesion.atender(f"/cv {destino}")
    assert sesion.cv_pendiente == ""
    assert "se sobrescribiría" in consola.export_text()


async def test_fallo_al_escribir_no_reenvia_el_cv(tmp_path: Path) -> None:
    cv = tmp_path / "cv.txt"
    cv.write_text("datos", encoding="utf-8")
    (tmp_path / "carpeta.json").mkdir()
    sesion, consola = crear_sesion(modelo_con_guion(AIMessage("a")))
    sesion.traza = tmp_path / "carpeta.json"

    await sesion.atender(f"/cv {cv}")
    await sesion.atender("hola")
    assert (sesion.cv_pendiente, sesion.fallo_escritura) == ("", True)
    assert "No se pudo escribir" in consola.export_text()


@pytest.mark.parametrize(
    ("variable", "valor"), [("MAX_INTENTOS", "4"), ("NOTA_MINIMA", "once")]
)
def test_configuracion_invalida_se_explica(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], variable: str, valor: str
) -> None:
    monkeypatch.setattr("agente_cv.config.load_dotenv", lambda: None)
    monkeypatch.setenv(variable, valor)
    with pytest.raises(SystemExit):
        main(["--mensaje", "hola"])
    assert variable in capsys.readouterr().err
