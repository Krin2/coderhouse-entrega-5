"""Base de datos simulada de puestos (SQLite en memoria cargada desde un JSON)."""

import json
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import aiosqlite
from pydantic import TypeAdapter

from agente_cv.schemas import RequisitosPuesto

RUTA_PUESTOS = Path(__file__).parent / "data" / "puestos.json"


def normalizar(texto: str) -> str:
    """Pasa a minúsculas, quita acentos y compacta espacios."""
    sin_acentos = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return " ".join(sin_acentos.lower().split())


def leer_puestos(ruta: Path = RUTA_PUESTOS) -> list[RequisitosPuesto]:
    return TypeAdapter(list[RequisitosPuesto]).validate_json(ruta.read_text(encoding="utf-8"))


async def buscar_puesto(nombre: str) -> RequisitosPuesto | None:
    """Busca un puesto por nombre o alias. Devuelve `None` si no existe."""
    async with aiosqlite.connect(":memory:") as db:
        await db.execute("CREATE TABLE puestos (clave TEXT PRIMARY KEY, ficha TEXT NOT NULL)")
        filas = [
            (normalizar(clave), json.dumps(puesto.model_dump(), ensure_ascii=False))
            for puesto in leer_puestos()
            for clave in (puesto.nombre, *puesto.alias)
        ]
        await db.executemany("INSERT OR REPLACE INTO puestos VALUES (?, ?)", filas)
        async with db.execute(
            "SELECT ficha FROM puestos WHERE clave = ?", (normalizar(nombre),)
        ) as cursor:
            fila = await cursor.fetchone()
    return RequisitosPuesto.model_validate_json(fila[0]) if fila else None


def sugerir_puestos(nombre: str, cantidad: int = 3) -> list[str]:
    """Devuelve los puestos disponibles más parecidos al texto buscado."""
    buscado = normalizar(nombre)

    def similitud(puesto: RequisitosPuesto) -> float:
        return max(
            SequenceMatcher(None, buscado, normalizar(clave)).ratio()
            for clave in (puesto.nombre, *puesto.alias)
        )

    return [p.nombre for p in sorted(leer_puestos(), key=similitud, reverse=True)[:cantidad]]
