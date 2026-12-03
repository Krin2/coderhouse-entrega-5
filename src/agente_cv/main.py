"""Interfaz de línea de comandos del agente."""

import argparse
import asyncio
import os
import sys
import uuid
from pathlib import Path
from typing import NoReturn

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import ValidationError

from agente_cv.config import VARIABLES, Configuracion, cargar_configuracion
from agente_cv.entrada import ArchivoInvalido
from agente_cv.errores import FALTA_CLAVE
from agente_cv.graph import construir_grafo
from agente_cv.sesion import Sesion, componer_mensaje, validar_destino
from agente_cv.ui import Interfaz


def leer_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="agente_cv", description="Corrector de CV y ATS")
    parser.add_argument("--thread-id", help="Sesión a continuar (por defecto, una nueva)")
    parser.add_argument("--mensaje", help="Envía un mensaje y termina")
    parser.add_argument("--cv", type=Path, help="Archivo .txt (UTF-8) con el CV a adjuntar")
    parser.add_argument("--salida", type=Path, help="Archivo .txt donde guardar el mejor CV")
    parser.add_argument("--traza", type=Path, help="Archivo JSON donde exportar la traza")
    return parser.parse_args(argv)


def terminar_con_error(texto: str) -> NoReturn:
    print(f"Error: {texto}", file=sys.stderr)
    raise SystemExit(2)


async def conversar(args: argparse.Namespace, inicial: str, config: Configuracion) -> bool:
    """Ejecuta la sesión. Devuelve `False` si un mensaje único falló."""
    thread_id: str = args.thread_id or uuid.uuid4().hex[:8]
    ui = Interfaz(config.max_intentos)
    async with AsyncSqliteSaver.from_conn_string(config.ruta_checkpoints) as saver:
        sesion = Sesion(
            construir_grafo(config, saver),
            config,
            thread_id,
            ui,
            traza=args.traza,
            salida=args.salida,
            cv_inicial=args.cv,
        )
        ui.bienvenida(thread_id)
        correcto = True
        if inicial:
            correcto = await sesion.enviar(inicial) and not sesion.fallo_escritura
        if args.mensaje:
            return correcto
        while True:
            try:
                linea = await asyncio.to_thread(ui.pedir, "Tú: ")
            except EOFError:
                return True
            if not await sesion.atender(linea):
                return True


def main(argv: list[str] | None = None) -> None:
    for flujo in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(encoding="utf-8", errors="replace")
    args = leer_argumentos(argv)
    # Todo lo que se puede comprobar se valida antes de abrir la base o llamar a la API.
    try:
        inicial = componer_mensaje(args.mensaje, args.cv)
        protegidos = {args.cv.resolve()} if args.cv else set()
        if args.salida:
            validar_destino(args.salida, protegidos)
        if args.traza:
            validar_destino(args.traza, protegidos, ".json")
    except ArchivoInvalido as error:
        terminar_con_error(str(error))
    try:
        config = cargar_configuracion()
    except ValidationError as error:
        detalles = "; ".join(
            f"{VARIABLES[str(e['loc'][0])]}: {e['msg']}" if e["loc"] else e["msg"]
            for e in error.errors()
        )
        terminar_con_error(f"Configuración inválida. {detalles} Revisa el archivo .env.")
    if not os.environ.get("OPENAI_API_KEY"):
        terminar_con_error(FALTA_CLAVE)
    try:
        correcto = asyncio.run(conversar(args, inicial, config))
    except KeyboardInterrupt:
        print("\nSesión interrumpida. Puedes retomarla con el mismo --thread-id.")
        return
    if not correcto:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
