"""Herramientas del agente.

Los docstrings son lo que el LLM lee para decidir cuándo usar cada herramienta.
Las reglas que no pueden quedar a criterio del modelo (límite de intentos y
autorización del usuario) se controlan aquí, en el código.
"""

import json
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from agente_cv.database import buscar_puesto, sugerir_puestos
from agente_cv.evaluator import Evaluador
from agente_cv.schemas import DatosCV, RequisitosPuesto
from agente_cv.state import EstadoAgente, mensajes_usuario, texto_original


def _responder(tool_call_id: str, contenido: dict[str, Any], **cambios: Any) -> Command[Any]:
    """Devuelve el resultado al modelo y, opcionalmente, actualiza el estado."""
    mensaje = ToolMessage(
        content=json.dumps(contenido, ensure_ascii=False), tool_call_id=tool_call_id
    )
    return Command(update={**cambios, "messages": [mensaje]})


def _marcar_limite(estado: EstadoAgente) -> dict[str, int]:
    """Anota cuándo se le debe preguntar al usuario, si todavía no estaba anotado.

    Cubre el caso en que el último intento aprobó y por eso no se preguntó nada:
    la autorización exige un mensaje posterior a este momento.
    """
    if estado.get("marca_limite") is not None:
        return {}
    return {"marca_limite": len(mensajes_usuario(estado["messages"]))}


def crear_herramientas(
    evaluador: Evaluador, max_intentos: int = 3, nota_minima: int = 9
) -> list[BaseTool]:
    """Construye las herramientas con sus dependencias."""

    @tool
    async def preparar_analisis(
        datos_cv: DatosCV,
        puesto: str,
        estado: Annotated[EstadoAgente, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command[Any]:
        """Valida los datos de un CV y busca los requisitos del puesto en la base de datos.

        Úsala como primer paso, antes de redactar o evaluar un CV ATS. Vuelve a usarla
        solo si antes devolvió "incompleto" o si el usuario cambia de puesto: los datos
        que agregue después ya los ve el evaluador.

        Args:
            datos_cv: datos extraídos literalmente de lo que escribió el usuario. Deja
                vacío todo campo que el usuario no haya mencionado; nunca lo inventes.
            puesto: nombre del puesto al que aspira, por ejemplo "Analista de Datos".

        Devuelve "listo" con los requisitos y palabras clave del puesto, o
        "incompleto" con los campos que faltan o con puestos sugeridos. Si es
        "incompleto", pide esa información al usuario en vez de redactar el CV.
        """
        ficha = await buscar_puesto(puesto)
        faltantes = datos_cv.campos_faltantes()
        mensajes = len(mensajes_usuario(estado["messages"]))
        cambios: dict[str, Any] = {"datos_cv": datos_cv.model_dump()}

        if ficha is None or faltantes:
            resultado: dict[str, Any] = {"estado": "incompleto", "campos_faltantes": faltantes}
            if ficha is None:
                resultado["error"] = f"El puesto '{puesto}' no está en la base de datos."
                resultado["puestos_sugeridos"] = sugerir_puestos(puesto)
            return _responder(tool_call_id, resultado, puesto=None, **cambios)

        anterior = estado.get("ultimo_puesto")
        if anterior is not None and anterior != ficha.nombre:
            # La mejor versión pertenece al puesto anterior.
            cambios.update(mejor_nota=None, mejor_cv="")
            # Los intentos solo se reinician si el cambio lo pidió el usuario en un
            # mensaje nuevo: el modelo no puede usarlo para saltarse el límite.
            if mensajes > estado.get("marca_preparacion", 0):
                cambios.update(intentos=0, marca_limite=None)
        return _responder(
            tool_call_id,
            {"estado": "listo", "requisitos": ficha.model_dump(exclude={"alias"})},
            puesto=ficha.model_dump(),
            ultimo_puesto=ficha.nombre,
            marca_preparacion=mensajes,
            **cambios,
        )

    @tool
    async def evaluar_ats(
        cv_ats: str,
        estado: Annotated[EstadoAgente, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command[Any]:
        """Evalúa un CV ATS ya redactado y devuelve una nota de 0 a 10 con mejoras.

        Úsala después de que preparar_analisis devuelva "listo" y cada vez que redactes
        una versión nueva o corregida. Sigue la indicación del campo "siguiente_paso".

        Args:
            cv_ats: texto completo del CV ATS a evaluar, en texto plano.
        """
        ficha = estado.get("puesto")
        if not ficha:
            return _responder(
                tool_call_id,
                {"error": "Primero usa preparar_analisis y obtén el estado 'listo'."},
            )
        intentos = estado.get("intentos", 0)
        if intentos >= max_intentos:
            return _responder(
                tool_call_id,
                {
                    "error": f"Se agotaron los {max_intentos} intentos.",
                    "siguiente_paso": "Pregunta al usuario si quiere más iteraciones.",
                },
                **_marcar_limite(estado),
            )
        try:
            evaluacion = await evaluador.evaluar(
                texto_original(estado["messages"]),
                cv_ats,
                RequisitosPuesto.model_validate(ficha),
            )
        except Exception as error:  # el fallo vuelve al modelo para que pueda reaccionar
            return _responder(
                tool_call_id,
                {
                    "error": f"El evaluador falló ({type(error).__name__}).",
                    "siguiente_paso": "Reintenta una vez; si vuelve a fallar, avisa al usuario.",
                },
            )

        intentos += 1
        mejor_nota = estado.get("mejor_nota")
        mejor_cv = estado.get("mejor_cv", "")
        if mejor_nota is None or evaluacion.nota >= mejor_nota:
            mejor_nota, mejor_cv = evaluacion.nota, cv_ats
        cambios: dict[str, Any] = {
            "intentos": intentos,
            "mejor_nota": mejor_nota,
            "mejor_cv": mejor_cv,
        }
        resultado = {**evaluacion.model_dump(), "intento": intentos, "mejor_nota": mejor_nota}

        if evaluacion.nota >= nota_minima:
            resultado["siguiente_paso"] = "Nota suficiente: entrega este CV ATS al usuario."
        elif intentos >= max_intentos:
            resultado["siguiente_paso"] = (
                "No quedan intentos: entrega la mejor versión, indica su nota y pregunta "
                f"al usuario si quiere {max_intentos} iteraciones más. Si hay palabras clave "
                "ausentes, pregúntale además si tiene experiencia real en alguna."
            )
            cambios["marca_limite"] = len(mensajes_usuario(estado["messages"]))
        else:
            resultado["siguiente_paso"] = (
                f"No respondas todavía: quedan {max_intentos - intentos} intentos. Aplica las "
                "mejoras posibles y vuelve a llamar a evaluar_ats. Agrega una palabra clave "
                "ausente solo si el texto del usuario la respalda; nunca inventes datos."
            )
        return _responder(tool_call_id, resultado, **cambios)

    @tool
    async def autorizar_mas_iteraciones(
        estado: Annotated[EstadoAgente, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command[Any]:
        """Habilita una nueva tanda de evaluaciones cuando se agotaron los intentos.

        Úsala ÚNICAMENTE si ya preguntaste al usuario si quería más iteraciones y en su
        respuesta posterior dijo que sí. Si dijo que no, no la uses: entrega la mejor
        versión.
        """
        if estado.get("intentos", 0) < max_intentos:
            return _responder(tool_call_id, {"error": "Todavía quedan intentos disponibles."})
        marca = estado.get("marca_limite")
        if marca is None or len(mensajes_usuario(estado["messages"])) <= marca:
            return _responder(
                tool_call_id,
                {"error": "El usuario aún no respondió. Pregúntale y espera su respuesta."},
                **_marcar_limite(estado),
            )
        return _responder(
            tool_call_id,
            {"autorizado": True, "intentos_disponibles": max_intentos},
            intentos=0,
            marca_limite=None,
        )

    return [preparar_analisis, evaluar_ats, autorizar_mas_iteraciones]
