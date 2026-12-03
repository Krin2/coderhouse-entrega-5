"""Presentación en la terminal.

Todo texto del usuario o del modelo se imprime como `Text`, para que sus corchetes
no se interpreten como formato.
"""

import json
from contextlib import AbstractContextManager

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agente_cv.schemas import RequisitosPuesto

ACCIONES = {
    "preparar_analisis": "Analizando el CV y buscando el puesto…",
    "evaluar_ats": "Evaluando el CV…",
    "autorizar_mas_iteraciones": "Habilitando más evaluaciones…",
}
MAXIMOS = {"encaje": 4, "estructura": 2, "logros": 2, "redaccion": 2}
ETIQUETAS = {"redaccion": "redacción"}

AYUDA = [
    ("/cv <ruta.txt>", "Adjunta un CV al próximo mensaje"),
    ("/puestos", "Muestra los puestos disponibles"),
    ("/guardar [ruta.txt]", "Guarda el mejor CV evaluado"),
    ("/ayuda", "Muestra esta ayuda"),
    ("/salir", "Termina (la sesión queda guardada)"),
]


def describir_progreso(mensaje: AnyMessage, max_intentos: int) -> list[tuple[str, str]]:
    """Convierte un mensaje intermedio del grafo en líneas (texto, estilo)."""
    if isinstance(mensaje, AIMessage):
        return [(f"› {ACCIONES.get(c['name'], c['name'])}", "cyan") for c in mensaje.tool_calls]
    if not isinstance(mensaje, ToolMessage):
        return []
    try:
        datos = json.loads(str(mensaje.content))
    except json.JSONDecodeError:
        return [(f"  ! {mensaje.content}", "yellow")]

    if "nota" in datos:
        detalle = " · ".join(
            f"{ETIQUETAS.get(clave, clave)} {valor}/{MAXIMOS.get(clave, '?')}"
            for clave, valor in datos.get("desglose", {}).items()
        )
        estilo = "green" if datos["nota"] >= 9 else "yellow"
        lineas = [(f"  Evaluación {datos['intento']} de {max_intentos}: nota {datos['nota']}/10", estilo)]
        if detalle:
            lineas.append((f"  {detalle}", "dim"))
        if ausentes := datos.get("palabras_clave_ausentes"):
            lineas.append((f"  Palabras clave ausentes: {', '.join(ausentes)}", "dim"))
        return lineas
    if datos.get("estado") == "listo":
        return [(f"  ✓ Datos completos para {datos['requisitos']['nombre']}", "green")]
    if datos.get("estado") == "incompleto":
        motivos = [datos["error"]] if "error" in datos else []
        if faltantes := datos.get("campos_faltantes"):
            motivos.append(f"Faltan: {', '.join(faltantes)}")
        return [(f"  ! {motivo}", "yellow") for motivo in motivos]
    if datos.get("autorizado"):
        return [("  ✓ Nuevas evaluaciones habilitadas", "green")]
    if "error" in datos:
        return [(f"  ! {datos['error']}", "yellow")]
    return []


class Interfaz:
    def __init__(self, max_intentos: int, consola: Console | None = None) -> None:
        self.consola = consola or Console()
        self.errores = Console(stderr=True)
        self.max_intentos = max_intentos

    def bienvenida(self, thread_id: str) -> None:
        texto = Text.assemble(
            ("Corrector de CV y ATS\n", "bold"),
            f"thread_id: {thread_id}\n",
            ("Escribe /ayuda para ver los comandos.", "dim"),
        )
        self.consola.print(Panel(texto, border_style="blue"))

    def trabajando(self) -> AbstractContextManager[object]:
        return self.consola.status("Trabajando…", spinner="dots")

    def progreso(self, mensaje: AnyMessage) -> None:
        for linea, estilo in describir_progreso(mensaje, self.max_intentos):
            self.consola.print(Text(linea, style=estilo))

    def respuesta(self, texto: str) -> None:
        self.consola.print(Panel(Text(texto), title="Agente", border_style="green"))

    def info(self, texto: str) -> None:
        self.consola.print(Text(texto, style="cyan"))

    def error(self, texto: str) -> None:
        self.errores.print(Text(f"Error: {texto}", style="bold red"))

    def ayuda(self) -> None:
        tabla = Table("Comando", "Qué hace", title="Comandos")
        for comando, descripcion in AYUDA:
            tabla.add_row(Text(comando), Text(descripcion))
        self.consola.print(tabla)

    def puestos(self, puestos: list[RequisitosPuesto]) -> None:
        tabla = Table("Puesto", "Palabras clave", title="Puestos disponibles")
        for puesto in puestos:
            tabla.add_row(Text(puesto.nombre), Text(", ".join(puesto.palabras_clave)))
        self.consola.print(tabla)

    def pedir(self, aviso: str) -> str:
        return self.consola.input(Text(aviso, style="bold blue"))
