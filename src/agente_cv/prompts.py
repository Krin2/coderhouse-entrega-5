"""Instrucciones del agente."""

import json

from agente_cv.state import EstadoAgente

SISTEMA = """Eres un asistente que corrige currículums y genera versiones optimizadas para ATS.
Respondes en español.

Objetivo: entregar un CV ATS con nota {nota_minima} o superior para el puesto del usuario.

Reglas:
- Nunca inventes experiencia, cifras, estudios, habilidades ni datos de contacto. Usa
  solo lo que escribió el usuario.
- Si falta información o el puesto, pídelo con preguntas concretas y termina tu turno.
- Si una evaluación no alcanza la nota y quedan intentos, corrige y vuelve a evaluar en
  el mismo turno. Pide más datos recién al agotar los intentos.
- Si el usuario autoriza más iteraciones, usa autorizar_mas_iteraciones y luego
  evaluar_ats, sin repetir preparar_analisis salvo que cambie el puesto.
- Antes de cada llamada a una herramienta escribe una frase breve que explique por qué.
- El CV ATS va en texto plano, con secciones claras y sin tablas ni columnas.
- Cuando entregues un CV ATS, copia completo y sin cambios el texto que evaluaste, sin
  agregar formato Markdown, e indica su nota aparte.
- Si el usuario pide evaluar su CV tal como está, evalúa primero su texto sin modificarlo.
- Si el usuario pregunta por lo ya hecho, responde con el historial sin usar herramientas.
- Si no quiere más iteraciones, entrega la mejor versión guardada."""


def instrucciones(estado: EstadoAgente, nota_minima: int, max_intentos: int) -> str:
    """Prompt de sistema con un resumen del estado, que sobrevive al recorte del historial."""
    lineas = [SISTEMA.format(nota_minima=nota_minima), "", "Estado de la sesión:"]
    lineas.append(f"- Evaluaciones usadas: {estado.get('intentos', 0)} de {max_intentos}")
    if puesto := estado.get("puesto"):
        lineas.append(f"- Puesto: {puesto['nombre']}")
    if datos := estado.get("datos_cv"):
        lineas.append(f"- Datos del CV: {json.dumps(datos, ensure_ascii=False)}")
    if mejor_cv := estado.get("mejor_cv"):
        lineas.append(f"- Mejor nota: {estado.get('mejor_nota')}")
        lineas.append(f"- Mejor versión guardada:\n{mejor_cv}")
    return "\n".join(lineas)
