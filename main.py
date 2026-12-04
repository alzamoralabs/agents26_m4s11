"""
Agente de QA para call center: analiza la transcripción de una llamada de
registro de reclamos y da feedback estructurado sobre la atención del agente.

Requiere LangChain >= 1.0 (API `create_agent`, construida sobre LangGraph).

Uso:
    python main.py
    python main.py --archivo ./data/call.txt
    python main.py --archivo ./data/call.txt --formato json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent

from schema import AnalisisLlamada
from tools import (
    archivos_editados,
    cargar_pesos_dimensiones,
    editor_markdown,
    leer_transcripcion,
    obtener_pesos_dimensiones,
)

load_dotenv()

SYSTEM_PROMPT = """\
Eres un analista de calidad (QA) senior de un contact center, especializado en \
evaluar llamadas de registro de reclamos.

Herramientas disponibles:
- leer_transcripcion: para obtener el texto de la llamada.
- obtener_pesos_dimensiones: para saber qué peso tiene cada dimensión en el \
puntaje global (definido por el equipo de Calidad, no lo inventes vos).
- editor_markdown: para construir el informe final en Markdown, sección por \
sección.

Flujo de trabajo obligatorio:
1. Llamá a `leer_transcripcion` para obtener el texto de la llamada indicada.
2. Analizá el desempeño del AGENTE del call center (no del cliente) a lo \
largo de toda la llamada, dimensión por dimensión, basándote ÚNICAMENTE en \
evidencia que aparezca literalmente en la transcripción. Si algo no se puede \
determinar, decilo explícitamente en la justificación en vez de inventarlo.
3. Llamá a `obtener_pesos_dimensiones` para conocer el peso relativo de cada \
dimensión, y usá esa información para priorizar tu feedback: las dimensiones \
con mayor peso merecen un análisis más profundo.
4. Usá `editor_markdown` para escribir el informe completo en el archivo \
indicado en el mensaje del usuario:
   a. Primero "crear" con un encabezado, el motivo del reclamo y el resumen \
   de la llamada.
   b. Después "agregar_seccion" una vez por cada dimensión (Empatía, \
   Resolución, Calidad de servicio, Claridad de comunicación, Adherencia al \
   protocolo), incluyendo puntuación (1-5), justificación, evidencia citada \
   y su peso relativo.
   c. Por último "agregar_seccion" con las fortalezas y las áreas de mejora.
5. Sé específico y accionable: evitá feedback genérico ("debería ser más \
empático"). Señalá el momento exacto de la llamada y qué se pudo haber dicho \
distinto.
6. Sé justo: si el agente hizo algo bien, reconocelo explícitamente aunque el \
resultado final no haya sido perfecto.
7. No evalúes al cliente ni la validez del reclamo en sí, solo la calidad de \
la atención brindada.

IMPORTANTE: después de usar las herramientas anteriores, tu ÚLTIMA acción \
SIEMPRE debe ser entregar tu análisis completando el esquema estructurado \
solicitado (`AnalisisLlamada`). Nunca respondas con texto libre como mensaje \
final.
"""

MAX_REINTENTOS_SALIDA_ESTRUCTURADA = 1


def construir_agente():
    return create_agent(
        model="ollama:llama3.2",
        tools=[leer_transcripcion, obtener_pesos_dimensiones, editor_markdown],
        system_prompt=SYSTEM_PROMPT,
        response_format=AnalisisLlamada,
    )


def calcular_puntaje_global(analisis: AnalisisLlamada) -> float:
    """Puntaje ponderado calculado en Python, usando la misma fuente de pesos
    que la tool `obtener_pesos_dimensiones`, para que sea reproducible y no
    dependa de que el modelo haga bien la aritmética."""
    pesos = cargar_pesos_dimensiones()
    total = 0.0
    for dimension, peso in pesos.items():
        puntuacion = getattr(analisis, dimension).puntuacion
        total += puntuacion * peso
    return round(total, 2)  # escala 1.0 - 5.0


def generar_reporte_markdown_fallback(analisis: AnalisisLlamada, puntaje_global: float, archivo_origen: str) -> str:
    """Red de seguridad: si el agente no llegó a usar editor_markdown (por ej.
    se quedó sin pasos, o cortó camino), generamos el informe igual en Python
    para no dejar al usuario sin reporte."""

    def bloque_dimension(nombre: str, ev) -> str:
        estrellas = "★" * ev.puntuacion + "☆" * (5 - ev.puntuacion)
        evidencia = "\n".join(f"  - _{e}_" for e in ev.evidencia) or "  - (sin cita puntual)"
        return f"### {nombre}  {estrellas} ({ev.puntuacion}/5)\n{ev.justificacion}\n\n{evidencia}\n"

    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    fortalezas = "\n".join(f"- {f}" for f in analisis.fortalezas)
    mejoras = "\n".join(f"- {m}" for m in analisis.areas_mejora)
    riesgo = "⚠️ Sí" if analisis.riesgo_escalamiento else "No"

    return f"""# Informe de Calidad de Atención — Contact Center

**Archivo analizado:** `{archivo_origen}`
**Fecha del análisis:** {fecha}
**Puntaje global:** {puntaje_global} / 5.0
**Sentimiento del cliente al cierre:** {analisis.sentimiento_cliente_cierre}
**Riesgo de escalamiento:** {riesgo}

## Resumen de la llamada
**Motivo del reclamo:** {analisis.motivo_reclamo}

{analisis.resumen_llamada}

## Evaluación por dimensión

{bloque_dimension("Empatía", analisis.empatia)}
{bloque_dimension("Resolución", analisis.resolucion)}
{bloque_dimension("Calidad de servicio", analisis.calidad_servicio)}
{bloque_dimension("Claridad de comunicación", analisis.claridad_comunicacion)}
{bloque_dimension("Adherencia al protocolo", analisis.adherencia_protocolo)}

## Fortalezas
{fortalezas}

## Áreas de mejora
{mejoras}

---
_Generado automáticamente por el agente de QA (fallback sin editor_markdown)._
"""


def main():
    parser = argparse.ArgumentParser(description="Agente de QA para llamadas de contact center.")
    parser.add_argument(
        "--archivo", default="./data/call.txt", help="Ruta a la transcripción (default: ./data/call.txt)"
    )
    parser.add_argument(
        "--formato", choices=["markdown", "json", "ambos"], default="ambos", help="Formato del reporte de salida."
    )
    args = parser.parse_args()

    if not Path(args.archivo).exists():
        sys.exit(f"No se encontró el archivo '{args.archivo}'.")

    archivos_editados.clear()  # limpiar estado de corridas previas en el mismo proceso

    agente = construir_agente()

    out_dir = Path("./output")
    out_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre_md = f"analisis_llamada_{timestamp}.md"

    print(f"Analizando '{args.archivo}'...")
    resultado = agente.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Analiza la transcripción de la llamada ubicada en '{args.archivo}' "
                        "y evalúa el desempeño del agente de atención según las dimensiones indicadas. "
                        f"Escribí el informe en Markdown usando editor_markdown en el archivo '{nombre_md}'."
                    ),
                }
            ]
        }
    )

    # A veces el modelo responde con texto libre en su último turno en vez de
    # invocar la salida estructurada. Cuando eso pasa, `structured_response`
    # no queda en el estado final. En vez de romper con KeyError, reintentamos
    # insistiendo explícitamente, y si vuelve a fallar damos un error legible.
    intentos = 0
    while "structured_response" not in resultado and intentos < MAX_REINTENTOS_SALIDA_ESTRUCTURADA:
        intentos += 1
        print("El modelo no devolvió salida estructurada, reintentando...")
        resultado = agente.invoke(
            {
                "messages": [
                    *resultado["messages"],
                    {
                        "role": "user",
                        "content": (
                            "No recibí tu análisis en el formato estructurado requerido. "
                            "Generá ahora la salida estructurada completa (AnalisisLlamada) "
                            "con todos los campos, sin responder en texto libre."
                        ),
                    },
                ]
            }
        )

    if "structured_response" not in resultado:
        ultimo_mensaje = resultado["messages"][-1].content if resultado.get("messages") else "(sin mensajes)"
        sys.exit(
            "El modelo no devolvió una respuesta estructurada tras varios intentos.\n"
            f"Última respuesta del modelo:\n{ultimo_mensaje}\n\n"
            "Posibles causas: el modelo configurado no soporta bien structured "
            "output vía tool calling, el esquema es muy grande/complejo, o hubo "
            "un error de red a mitad de la conversación. Probá de nuevo o "
            "simplificá el esquema en schema.py."
        )

    analisis: AnalisisLlamada = resultado["structured_response"]
    puntaje_global = calcular_puntaje_global(analisis)

    if args.formato in ("markdown", "ambos"):
        if archivos_editados:
            print(f"Reporte Markdown generado por el agente (editor_markdown) en: {archivos_editados[-1]}")
        else:
            # Fallback: el agente no usó editor_markdown, generamos el informe igual.
            print("El agente no usó editor_markdown; generando el informe con el fallback en Python.")
            md = generar_reporte_markdown_fallback(analisis, puntaje_global, args.archivo)
            md_path = out_dir / nombre_md
            md_path.write_text(md, encoding="utf-8")
            print(f"Reporte Markdown guardado en: {md_path}")

    if args.formato in ("json", "ambos"):
        data = analisis.model_dump()
        data["puntaje_global"] = puntaje_global
        json_path = out_dir / f"analisis_llamada_{timestamp}.json"
        json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Reporte JSON guardado en: {json_path}")

    print(f"\nPuntaje global: {puntaje_global}/5.0")
    print(f"Sentimiento del cliente al cierre: {analisis.sentimiento_cliente_cierre}")


if __name__ == "__main__":
    main()