"""Configuración leída de variables de entorno."""

import os
from collections.abc import Mapping

from dotenv import load_dotenv
from pydantic import BaseModel, Field

VARIABLES: dict[str, str] = {
    "modelo": "OPENAI_MODEL",
    "modelo_evaluador": "OPENAI_EVAL_MODEL",
    "recursion_limit": "RECURSION_LIMIT",
    "max_intentos": "MAX_INTENTOS",
    "nota_minima": "NOTA_MINIMA",
    "ruta_checkpoints": "CHECKPOINT_DB",
    "max_caracteres_historial": "MAX_CARACTERES_HISTORIAL",
}


class Configuracion(BaseModel):
    """Parámetros del agente."""

    modelo: str = "gpt-6-luna"
    modelo_evaluador: str = "gpt-6-luna"
    recursion_limit: int = Field(default=10, ge=1)
    max_intentos: int = Field(default=3, ge=1)
    nota_minima: int = Field(default=9, ge=0, le=10)
    ruta_checkpoints: str = "checkpoints.sqlite"
    max_caracteres_historial: int = Field(default=24_000, ge=1_000)


def cargar_configuracion(entorno: Mapping[str, str] | None = None) -> Configuracion:
    """Construye la configuración. Sin argumentos, lee el archivo `.env` y el entorno."""
    if entorno is None:
        load_dotenv()
        entorno = os.environ
    valores = {campo: entorno[var] for campo, var in VARIABLES.items() if entorno.get(var)}
    return Configuracion.model_validate(valores)
