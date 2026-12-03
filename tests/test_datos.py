import pytest
from pydantic import ValidationError

from agente_cv.config import cargar_configuracion
from agente_cv.database import buscar_puesto, sugerir_puestos
from agente_cv.schemas import DatosCV, Evaluacion


def test_cv_vacio_informa_todos_los_faltantes() -> None:
    assert len(DatosCV().campos_faltantes()) == 4


def test_cv_minimo_no_tiene_faltantes() -> None:
    datos = DatosCV(
        nombre="Alex", telefono="000", educacion=["Tecnicatura"], habilidades=["Python"]
    )
    assert datos.campos_faltantes() == []


@pytest.mark.parametrize("texto", ["Desarrollador Backend Python", "  BACKEND python ", "SRE"])
async def test_busca_por_nombre_o_alias(texto: str) -> None:
    assert await buscar_puesto(texto) is not None


async def test_puesto_inexistente_ofrece_sugerencias() -> None:
    assert await buscar_puesto("astronauta") is None
    assert sugerir_puestos("analista datos")[0] == "Analista de Datos"


def test_evaluacion_recorta_mejoras_y_valida_nota() -> None:
    assert len(Evaluacion(nota=5, mejoras=["a", "b", "c", "d"]).mejoras) == 3
    with pytest.raises(ValidationError):
        Evaluacion(nota=11)


def test_los_intentos_deben_caber_en_el_limite_de_pasos() -> None:
    with pytest.raises(ValidationError, match="RECURSION_LIMIT de 12"):
        cargar_configuracion({"MAX_INTENTOS": "4"})
    assert cargar_configuracion({"MAX_INTENTOS": "4", "RECURSION_LIMIT": "12"}).max_intentos == 4


def test_configuracion_desde_entorno() -> None:
    config = cargar_configuracion({"RECURSION_LIMIT": "15", "OPENAI_MODEL": ""})
    assert config.recursion_limit == 15
    assert config.modelo == "gpt-6-luna"
