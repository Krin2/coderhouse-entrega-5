from conftest import preparar
from langchain_core.messages import AIMessage, HumanMessage

from agente_cv.state import texto_original


def test_incluye_solo_las_preguntas_que_preceden_a_cada_respuesta() -> None:
    mensajes = [
        HumanMessage("mi cv"),
        preparar(1),
        AIMessage("CV INVENTADO POR EL ASISTENTE\n\n¿Tienes experiencia con Docker?"),
        HumanMessage("sí"),
        AIMessage("Listo."),
        HumanMessage("gracias"),
    ]
    texto = texto_original(mensajes)

    assert texto.startswith("mi cv\n\n[PREGUNTA DEL ASISTENTE")
    assert "¿Tienes experiencia con Docker?\n[RESPUESTA DE LA PERSONA]\nsí" in texto
    assert "CV INVENTADO" not in texto
    assert texto.endswith("\n\ngracias")