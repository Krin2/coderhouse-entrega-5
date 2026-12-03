"""Una conversación en la terminal: envío de mensajes y comandos."""

import re
from pathlib import Path

import openai

from agente_cv.config import Configuracion
from agente_cv.database import leer_puestos
from agente_cv.entrada import EXTENSION, ArchivoInvalido, leer_cv
from agente_cv.errores import explicar_error_api
from agente_cv.graph import Grafo
from agente_cv.runner import configuracion_hilo, ejecutar_turno
from agente_cv.trace import exportar_traza
from agente_cv.ui import Interfaz

SALIR = {"salir", "exit", "quit", "/salir"}
CARPETA_SALIDA = Path("salidas")


def componer_mensaje(mensaje: str | None, cv: Path | None) -> str:
    partes = [mensaje or ""]
    if cv:
        partes.append(leer_cv(cv))
    return "\n\n".join(p.strip() for p in partes if p.strip())


def validar_destino(destino: Path, protegidos: set[Path]) -> None:
    """Evita sobrescribir archivos que no son una salida de texto."""
    if destino.suffix.lower() != EXTENSION:
        raise ArchivoInvalido(f"El archivo de salida debe terminar en {EXTENSION}.")
    if destino.resolve() in protegidos:
        raise ArchivoInvalido(f"'{destino}' es el CV de entrada; elige otro nombre.")


class Sesion:
    def __init__(
        self,
        grafo: Grafo,
        config: Configuracion,
        thread_id: str,
        interfaz: Interfaz,
        traza: Path | None = None,
        salida: Path | None = None,
        cv_inicial: Path | None = None,
    ) -> None:
        self.grafo = grafo
        self.config = config
        self.thread_id = thread_id
        self.ui = interfaz
        self.traza = traza
        self.salida = salida
        self.cv_pendiente: str = ""
        self.protegidos: set[Path] = {cv_inicial.resolve()} if cv_inicial else set()

    async def enviar(self, texto: str) -> bool:
        """Envía un mensaje mostrando el progreso. Devuelve `False` si falló."""
        try:
            with self.ui.trabajando():
                respuesta = await ejecutar_turno(
                    self.grafo,
                    self.thread_id,
                    texto,
                    self.config.recursion_limit,
                    avisar=self.ui.progreso,
                )
        except openai.OpenAIError as error:
            self.ui.error(explicar_error_api(error))
            return False
        self.ui.respuesta(respuesta)
        try:
            if self.traza:
                await exportar_traza(self.grafo, self.thread_id, self.config, self.traza)
            if self.salida:
                await self.guardar(self.salida)
        except OSError as error:
            self.ui.error(f"No se pudo escribir el archivo: {error.strerror}.")
            return False
        return True

    async def guardar(self, destino: Path | None = None) -> None:
        """Escribe el mejor CV evaluado del hilo."""
        hilo = configuracion_hilo(self.thread_id, self.config.recursion_limit)
        estado = (await self.grafo.aget_state(hilo)).values
        if not (mejor_cv := estado.get("mejor_cv")):
            self.ui.info("Todavía no hay un CV evaluado para guardar.")
            return
        if destino is None:
            destino = CARPETA_SALIDA / f"cv_{re.sub(r'[^\w-]', '_', self.thread_id)}.txt"
        validar_destino(destino, self.protegidos)
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(mejor_cv.strip() + "\n", encoding="utf-8")
        self.ui.info(f"CV guardado en {destino} (nota {estado.get('mejor_nota')}/10).")

    async def atender(self, linea: str) -> bool:
        """Procesa una línea escrita. Devuelve `False` cuando hay que terminar."""
        linea = linea.strip().lstrip("\ufeff").strip()  # BOM de las tuberías en Windows
        if not linea:
            return True
        if linea.lower() in SALIR:
            return False
        if not linea.startswith("/"):
            texto = "\n\n".join(p for p in (linea, self.cv_pendiente) if p)
            if await self.enviar(texto):
                self.cv_pendiente = ""
            return True
        comando, _, argumento = linea.partition(" ")
        argumento = argumento.strip().strip("\"'")
        try:
            await self._comando(comando.lower(), argumento)
        except ArchivoInvalido as error:
            self.ui.error(str(error))
        except OSError as error:
            self.ui.error(f"No se pudo escribir el archivo: {error.strerror}.")
        return True

    async def _comando(self, comando: str, argumento: str) -> None:
        match comando:
            case "/ayuda":
                self.ui.ayuda()
            case "/puestos":
                self.ui.puestos(leer_puestos())
            case "/cv":
                if not argumento:
                    raise ArchivoInvalido("Indica la ruta: /cv ejemplos\\cv_completo.txt")
                ruta = Path(argumento)
                self.cv_pendiente = leer_cv(ruta).strip()
                self.protegidos.add(ruta.resolve())
                self.ui.info(f"{ruta.name} adjuntado. Escribe tu mensaje, por ejemplo el puesto.")
            case "/guardar":
                await self.guardar(Path(argumento) if argumento else None)
            case _:
                self.ui.error(f"Comando desconocido: {comando}. Usa /ayuda.")
