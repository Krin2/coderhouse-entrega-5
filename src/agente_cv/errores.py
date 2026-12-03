"""Traducción de errores técnicos a mensajes para la persona usuaria."""

import openai

FALTA_CLAVE = "Falta OPENAI_API_KEY. Copia .env.example como .env y completa tu clave."


def explicar_error_api(error: openai.OpenAIError) -> str:
    if isinstance(error, openai.AuthenticationError):
        return "OpenAI rechazó la clave. Revisa OPENAI_API_KEY en el archivo .env."
    if isinstance(error, openai.RateLimitError):
        return "OpenAI limitó la solicitud. Revisa tu saldo o espera unos minutos."
    if isinstance(error, openai.NotFoundError):
        return "El modelo configurado no está disponible. Revisa OPENAI_MODEL."
    if isinstance(error, openai.APIConnectionError):
        return "No se pudo conectar con OpenAI. Revisa tu conexión y reintenta."
    return f"OpenAI devolvió un error ({type(error).__name__}). Reintenta en unos minutos."
