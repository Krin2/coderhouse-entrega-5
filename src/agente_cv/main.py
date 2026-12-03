"""Interfaz de línea de comandos del agente."""

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agente_cv.config import Configuracion, cargar_configuracion
from agente_cv.graph import construir_grafo
from agente_cv.runner import ejecutar_turno
from agente_cv.trace import exportar_traza

SALIR = {"salir", "exit", "quit"}


def leer_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="agente_cv", description="Corrector de CV y ATS")
    parser.add_argument("--thread-id", help="Sesión a continuar (por defecto, una nueva)")
    parser.add_argument("--mensaje", help="Envía un mensaje y termina")
    parser.add_argument("--cv", type=Path, help="Archivo de texto con el CV a adjuntar")
    parser.add_argument("--traza", type=Path, help="Archivo JSON donde exportar la traza")
    return parser.parse_args(argv)


def componer_mensaje(mensaje: str | None, cv: Path | None) -> str:
    partes = [mensaje or ""]
    if cv:
        partes.append(cv.read_text(encoding="utf-8-sig"))
    return "\n\n".join(p.strip() for p in partes if p.strip())


async def conversar(args: argparse.Namespace, config: Configuracion) -> None:
    thread_id: str = args.thread_id or uuid.uuid4().hex[:8]
    async with AsyncSqliteSaver.from_conn_string(config.ruta_checkpoints) as saver:
        grafo = construir_grafo(config, saver)

        async def enviar(texto: str) -> None:
            respuesta = await ejecutar_turno(grafo, thread_id, texto, config.recursion_limit)
            print(f"\nAgente: {respuesta}\n")
            if args.traza:
                await exportar_traza(grafo, thread_id, config, args.traza)

        print(f"thread_id: {thread_id}")
        inicial = componer_mensaje(args.mensaje, args.cv)
        if inicial:
            await enviar(inicial)
        if args.mensaje:
            return
        print("Escribe tu mensaje, o 'salir' para terminar.")
        while True:
            try:
                texto = (await asyncio.to_thread(input, "Vos: ")).strip()
            except EOFError:
                return
            if texto.lower() in SALIR:
                return
            if texto:
                await enviar(texto)


def main(argv: list[str] | None = None) -> None:
    for flujo in (sys.stdin, sys.stdout):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(encoding="utf-8", errors="replace")
    args = leer_argumentos(argv)
    config = cargar_configuracion()
    try:
        asyncio.run(conversar(args, config))
    except KeyboardInterrupt:
        print("\nSesión interrumpida.")


if __name__ == "__main__":
    main()
