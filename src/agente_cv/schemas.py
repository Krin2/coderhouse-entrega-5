"""Modelos Pydantic compartidos por las herramientas y el evaluador."""

from pydantic import BaseModel, Field, field_validator

MAX_MEJORAS = 3


class Experiencia(BaseModel):
    """Una experiencia laboral tal como aparece en el CV."""

    puesto: str = Field(description="Cargo ocupado")
    empresa: str = Field(default="", description="Empresa u organización")
    periodo: str = Field(default="", description="Período, por ejemplo '2021 - 2024'")
    logros: list[str] = Field(default_factory=list, description="Tareas y logros")


class DatosCV(BaseModel):
    """Datos extraídos del CV. Los campos que el CV no menciona quedan vacíos."""

    nombre: str = Field(default="", description="Nombre de la persona")
    email: str = Field(default="", description="Correo electrónico")
    telefono: str = Field(default="", description="Teléfono")
    resumen: str = Field(default="", description="Perfil o resumen profesional")
    experiencia: list[Experiencia] = Field(default_factory=list)
    educacion: list[str] = Field(default_factory=list, description="Estudios y cursos")
    habilidades: list[str] = Field(default_factory=list, description="Habilidades técnicas")

    def campos_faltantes(self) -> list[str]:
        """Devuelve la información mínima que falta para armar un CV ATS."""
        faltantes: list[str] = []
        if not self.nombre.strip():
            faltantes.append("nombre")
        if not (self.email.strip() or self.telefono.strip()):
            faltantes.append("contacto (email o teléfono)")
        if not (self.experiencia or self.educacion):
            faltantes.append("experiencia laboral o educación")
        if not self.habilidades:
            faltantes.append("habilidades")
        return faltantes


class RequisitosPuesto(BaseModel):
    """Ficha de un puesto en la base de datos simulada."""

    nombre: str
    alias: list[str] = Field(default_factory=list)
    palabras_clave: list[str]
    requisitos: list[str]


class Rubrica(BaseModel):
    """Lo que juzga el LLM. La nota final la calcula el código."""

    estructura: int = Field(ge=0, le=2, description="Estructura apta para ATS")
    logros: int = Field(ge=0, le=2, description="Logros concretos y cuantificados")
    redaccion: int = Field(ge=0, le=2, description="Calidad de la redacción")
    datos_inventados: list[str] = Field(
        description="Afirmaciones del CV ATS ausentes en el texto original; vacía si no hay"
    )
    mejoras: list[str] = Field(description="Hasta 3 mejoras concretas, una frase cada una")


class Evaluacion(BaseModel):
    """Resultado de evaluar un CV ATS."""

    nota: int = Field(ge=0, le=10, description="Nota entera de 0 a 10")
    mejoras: list[str] = Field(default_factory=list)
    desglose: dict[str, int] = Field(default_factory=dict)
    palabras_clave_ausentes: list[str] = Field(default_factory=list)

    @field_validator("mejoras")
    @classmethod
    def limitar_mejoras(cls, mejoras: list[str]) -> list[str]:
        return mejoras[:MAX_MEJORAS]
