"""Validación del archivo de CV antes de enviarlo al agente."""

from pathlib import Path

EXTENSION = ".txt"
MAX_BYTES = 100_000


class ArchivoInvalido(ValueError):
    """El archivo indicado no se puede usar como CV."""


def leer_cv(ruta: Path) -> str:
    """Devuelve el texto del CV o lanza `ArchivoInvalido` explicando el motivo.

    No alcanza con la extensión: un PDF renombrado a .txt también se rechaza.
    """
    if ruta.suffix.lower() != EXTENSION:
        raise ArchivoInvalido(f"'{ruta.name}' no es un archivo {EXTENSION}.")
    if not ruta.is_file():
        raise ArchivoInvalido(f"No existe el archivo '{ruta}'.")
    try:
        with ruta.open("rb") as archivo:
            contenido = archivo.read(MAX_BYTES + 1)
    except OSError as error:
        raise ArchivoInvalido(f"No se pudo leer '{ruta.name}': {error.strerror}.") from error
    if len(contenido) > MAX_BYTES:
        raise ArchivoInvalido(f"'{ruta.name}' supera los {MAX_BYTES // 1000} KB.")
    if b"\x00" in contenido or contenido.startswith(b"%PDF"):
        raise ArchivoInvalido(f"'{ruta.name}' no contiene texto plano.")
    try:
        texto = contenido.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ArchivoInvalido(
            f"'{ruta.name}' no es texto en UTF-8. Guárdalo con esa codificación."
        ) from error
    if not texto.strip():
        raise ArchivoInvalido(f"'{ruta.name}' está vacío.")
    return texto
