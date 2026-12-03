# Agente de razonamiento cíclico con memoria persistente

## Qué hace

Un agente ReAct construido con LangGraph que **corrige un currículum y genera una versión
optimizada para ATS** (los sistemas que filtran CV automáticamente).

- Valida que haya información suficiente y, si falta, la pide.
- Redacta el CV ATS, lo evalúa y lo corrige hasta llegar a nota 9 o más.
- Tras 3 evaluaciones sin llegar, pregunta si debe hacer 3 más.
- Recuerda la conversación por `thread_id`, incluso después de cerrar el programa.
- No inventa experiencia, cifras ni habilidades; el evaluador penaliza hacerlo.

## Arquitectura

```mermaid
flowchart LR
    START([▶ Start]) --> A["🧠 <b>agente</b><br/>LLM con bind_tools"]
    A --> C{"tools_condition"}
    C -- "pide una herramienta" --> T["🛠️ <b>tools</b><br/>ToolNode"]
    T -- "observación" --> A
    C -- "responde o pide datos" --> FIN([⏹ END])
    A <-. "estado" .-> DB[("💾 AsyncSqliteSaver<br/>por thread_id")]
    T <-. "estado" .-> DB

    T -.- NOTAS
    subgraph NOTAS["📌 Herramientas del ToolNode"]
        direction TB
        N1["🔎 <b>preparar_analisis</b><br/>Valida el CV y busca el puesto<br/>en la base simulada"]
        N2["📊 <b>evaluar_ats</b><br/>Puntúa de 0 a 10 con LLM y reglas<br/>y propone mejoras"]
        N3["🔁 <b>autorizar_mas_iteraciones</b><br/>Habilita 3 evaluaciones más<br/>si el usuario acepta"]
        N1 ~~~ N2 ~~~ N3
    end

    subgraph REF["🎨 Referencias de colores"]
        direction TB
        R1(["Inicio y fin"])
        R2["Modelo (LLM)"]
        R3{{"Decisión"}}
        R4["Ejecución de herramientas"]
        R5["Nota: herramienta disponible"]
        R6[("Persistencia")]
        R7["Flechas<br/>🟠 ciclo ReAct<br/>🟢 entrada y salida<br/>🟣 lectura y guardado del estado"]
        R1 ~~~ R2 ~~~ R3 ~~~ R4 ~~~ R5 ~~~ R6 ~~~ R7
    end

    classDef extremo fill:#00C853,stroke:#00692C,stroke-width:2px,color:#000
    classDef modelo fill:#2962FF,stroke:#0D2F99,stroke-width:2px,color:#fff
    classDef decision fill:#FFD600,stroke:#B38F00,stroke-width:2px,color:#000
    classDef herramienta fill:#FF6D00,stroke:#A84300,stroke-width:2px,color:#000
    classDef nota fill:#FFE0B2,stroke:#FF6D00,stroke-width:1px,stroke-dasharray:4 3,color:#000
    classDef memoria fill:#AA00FF,stroke:#5E008C,stroke-width:2px,color:#fff
    classDef neutro fill:#FFFFFF,stroke:#757575,color:#000

    class START,FIN,R1 extremo
    class A,R2 modelo
    class C,R3 decision
    class T,R4 herramienta
    class N1,N2,N3,R5 nota
    class DB,R6 memoria
    class R7 neutro

    style NOTAS fill:#FFF3E0,stroke:#FF6D00,stroke-width:2px,color:#000
    style REF fill:#ECEFF1,stroke:#607D8B,stroke-width:2px,color:#000

    linkStyle 0,4 stroke:#00C853,stroke-width:3px
    linkStyle 1,2,3 stroke:#FF6D00,stroke-width:3px
    linkStyle 5,6 stroke:#AA00FF,stroke-width:2px
    linkStyle 7 stroke:#FF6D00,stroke-width:2px,stroke-dasharray:4 3
```

No hay rutas fijas entre las tareas: el LLM decide qué herramienta usar a partir de los
docstrings. La única arista condicional es `tools_condition`.

| Herramienta | Función |
|---|---|
| `preparar_analisis` | Valida los datos del CV (Pydantic) y busca el puesto en una base SQLite simulada |
| `evaluar_ats` | Puntúa el CV de 0 a 10 ([cómo](#cómo-se-calcula-la-nota)) y propone hasta 3 mejoras |
| `autorizar_mas_iteraciones` | Habilita 3 evaluaciones más cuando el usuario lo acepta |

El estado (`EstadoAgente`) hereda de `MessagesState` y agrega los datos del CV, el puesto,
el contador de intentos y la mejor versión.

Puestos disponibles: Desarrollador Backend Python, Analista de Datos, Desarrollador
Frontend e Ingeniero DevOps. Se editan en
[puestos.json](src/agente_cv/data/puestos.json).

## Puesta en marcha (PowerShell)

Requisitos: Python 3.12 o superior y una clave de API de OpenAI.

```powershell
git clone https://github.com/Krin2/coderhouse-entrega-5.git
cd coderhouse-entrega-5
python --version              # debe ser 3.12 o superior
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env   # completar OPENAI_API_KEY
```

Las dependencias y sus versiones están en [pyproject.toml](pyproject.toml). Para instalar
solo la aplicación, sin las pruebas: `pip install -r requirements.txt`.

Si PowerShell bloquea la activación:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`.

En Linux o macOS cambian la activación (`source .venv/bin/activate`) y las barras.

## Uso

```powershell
# Conversación interactiva
python -m agente_cv --thread-id mi-sesion

# Un solo mensaje, adjuntando un CV, guardando el resultado y la traza
python -m agente_cv --thread-id demo --mensaje "Quiero un CV ATS para Desarrollador Backend Python." --cv ejemplos\cv_completo.txt --salida salidas\cv.txt --traza salidas\traza.json

# Continuar la misma sesión, en otro proceso
python -m agente_cv --thread-id demo --mensaje "¿Qué cambiaste y qué nota sacó?"
```

| Opción | Efecto |
|---|---|
| `--thread-id` | Sesión a crear o continuar. Sin ella se genera una nueva |
| `--mensaje` | Envía un mensaje y termina |
| `--cv` | Adjunta un CV. Debe ser un `.txt` de texto plano en UTF-8, no vacío y de hasta 100 KB |
| `--salida` | Guarda en un `.txt` el mejor CV evaluado |
| `--traza` | Exporta a un `.json` toda la conversación del hilo, con los datos del CV |

En la conversación interactiva se ve cada paso del agente (herramienta usada, nota y
desglose) y están disponibles estos comandos:

| Comando | Efecto |
|---|---|
| `/cv <ruta.txt>` | Adjunta un CV al próximo mensaje |
| `/puestos` | Muestra los puestos y sus palabras clave |
| `/guardar [ruta.txt]` | Guarda el mejor CV (por defecto en `salidas/`) |
| `/ayuda` | Lista los comandos |
| `/salir` | Termina; la sesión queda guardada |

Cada línea escrita es un mensaje: para enviar un CV usa `/cv` en lugar de pegarlo.

Los modelos y límites se cambian con las variables descritas en
[.env.example](.env.example).

## Cómo se calcula la nota

| Criterio | Puntos | Quién lo mide |
|---|---|---|
| Encaje: proporción de palabras clave del puesto presentes en el CV | 0 a 4 | Código |
| Estructura apta para ATS | 0 a 2 | LLM |
| Logros concretos y cuantificados | 0 a 2 | LLM |
| Redacción | 0 a 2 | LLM |

Si el LLM detecta datos que la persona no mencionó, la nota máxima es 4. Un perfil con poco
encaje no llega a 9 solo con redacción: el agente agota los intentos y pregunta por la
información que falta. El evaluador recibe esas preguntas junto con las respuestas, para
entender un "sí" sin tomar la pregunta como dato.

## Trazas de ejecución

Salidas reales con `gpt-6-luna`, la configuración por defecto y datos ficticios. Cada
archivo registra los límites y, por turno, la fecha y el identificador del proceso (`pid`).

| Archivo | Qué demuestra | Herramientas del ciclo |
|---|---|---|
| [cv_correccion.json](traces/cv_correccion.json) | Razonamiento multi-paso con corrección | preparar → evaluar (8) → evaluar (10) |
| [cv_limite.json](traces/cv_limite.json) | Límite de intentos y autorización | preparar → evaluar (5, 5, 5) → pregunta; autorizar → evaluar (9) |
| [cv_incompleto.json](traces/cv_incompleto.json) | Pide aclaraciones y continúa | preparar (incompleto) → pregunta; preparar → evaluar (6, 6, 6) → pregunta |
| [cv_completo.json](traces/cv_completo.json) | Memoria entre procesos (`pid` distinto) | preparar → evaluar (10); luego responde sin herramientas |

Fragmento resumido de `cv_correccion.json`:

```text
Usuario: "Primero evaluá mi CV tal como está [...] Si no llega a 9, corregilo."
 1 agente  acción       preparar_analisis(datos_cv, puesto)
 2 tools   observación  estado: listo, requisitos del puesto
 3 agente  acción       evaluar_ats(CV original)
 4 tools   observación  nota 8 y mejoras
 5 agente  acción       evaluar_ats(CV corregido)
 6 tools   observación  nota 10
 7 agente  respuesta    entrega el CV corregido
```

## Decisiones de diseño

- **`AsyncSqliteSaver`:** es la variante asíncrona de `SqliteSaver`. Se usa porque el grafo
  corre con `asyncio` y el `SqliteSaver` síncrono no admite `ainvoke`.
- **`recursion_limit = 10`:** el ciclo normal (preparar, 3 evaluaciones y respuesta) ocupa 9
  pasos, y cada mensaje del usuario tiene su propio presupuesto. Los caminos con pasos
  extra, como reintentar un puesto, pueden alcanzar el límite: en ese caso se entrega la
  mejor versión y se pregunta cómo seguir. La configuración rechaza un `MAX_INTENTOS`
  que no quepa (`RECURSION_LIMIT >= 2 * MAX_INTENTOS + 4`).
- **Límites en el código:** el máximo de intentos y la exigencia de una respuesta del
  usuario antes de autorizar más no dependen de que el modelo obedezca. Que esa respuesta
  sea un "sí" lo interpreta el modelo.
- **Sin herramientas en paralelo:** evita que dos evaluaciones pisen el contador.
- **Estado sucio:** al modelo se le envían los turnos recientes que entren en
  `MAX_CARACTERES_HISTORIAL`, los mensajes del usuario con datos del CV y un resumen del
  estado. En SQLite se conserva todo el historial.
- **Recuperación de errores:** el fallo de una herramienta vuelve al modelo como
  observación. Si una ejecución se interrumpe, el siguiente mensaje cierra las llamadas
  pendientes antes de continuar.
- **LCEL:** el evaluador es una cadena `prompt | modelo`. El ciclo ReAct se mantiene en
  `StateGraph` porque necesita repetición y persistencia.

## Limitaciones

- Estructura, logros y redacción los juzga un LLM y pueden variar entre ejecuciones.
- El encaje busca las palabras clave textualmente (ignora acentos y plurales). No reconoce
  sinónimos ni otro orden ("REST API" no cuenta como "API REST"), y no entiende negaciones.
- La mejor versión se elige por nota. Si corriges un dato y la nueva versión puntúa menos,
  `--salida` y `/guardar` conservan la anterior: en ese caso copia el CV de la respuesta o
  empieza con otro `thread_id`.
- La detección de datos inventados depende del LLM. Conviene revisar el CV antes de usarlo.
- Los pasos de "razonamiento" de la traza son la frase que el modelo escribe antes de cada
  herramienta, no su razonamiento interno.
- Para un CV o puesto sin relación con el anterior conviene usar un `thread_id` nuevo.
- `checkpoints.sqlite`, `salidas/` y las trazas guardan tus datos en texto plano. Los dos
  primeros están excluidos de Git; escribe las trazas con datos reales dentro de `salidas/`.

## Pruebas

```powershell
pytest
```

Usan un modelo y un evaluador falsos, así que no consumen API ni necesitan clave.

## Estructura

```text
src/agente_cv/
  config.py     variables de entorno
  schemas.py    modelos Pydantic
  state.py      estado del grafo
  database.py   base simulada de puestos
  tools.py      herramientas @tool
  evaluator.py  evaluador (cadena LCEL y cálculo de la nota)
  entrada.py    validación del archivo de CV
  prompts.py    instrucciones del agente
  memory.py     recorte del historial
  graph.py      StateGraph y tools_condition
  runner.py     ejecución de turnos y recursion_limit
  trace.py      exportación de la traza
  main.py       argumentos y arranque
  sesion.py     conversación y comandos
  ui.py         presentación en la terminal (rich)
  errores.py    mensajes de error comprensibles
ejemplos/       CV ficticios
traces/         trazas ReAct
tests/          pruebas con Pytest
```
