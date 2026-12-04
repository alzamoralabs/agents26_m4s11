"""
Herramientas (tools) del agente de QA para call center.

- leer_transcripcion:        lee el archivo de la llamada.
- obtener_pesos_dimensiones: obtiene los pesos de cada dimensión desde un
                              archivo de configuración externo (no hardcodeados
                              en el prompt ni en el código del agente).
- editor_markdown:           permite crear/editar el informe .md paso a paso,
                              como lo haría un editor de texto real.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from langchain.tools import tool

CONFIG_PESOS_PATH = Path("./config/pesos_dimensiones.json")
OUTPUT_DIR = Path("./output")

DIMENSIONES_VALIDAS = {
    "empatia",
    "resolucion",
    "calidad_servicio",
    "claridad_comunicacion",
    "adherencia_protocolo",
}

# Se completa cada vez que el agente escribe/edita un archivo con editor_markdown.
# main.py lo usa para saber si el agente ya generó el informe o si hace falta
# un fallback.
archivos_editados: list[str] = []


# ---------------------------------------------------------------------------
# Pesos de las dimensiones
# ---------------------------------------------------------------------------
def cargar_pesos_dimensiones() -> dict[str, float]:
    """Carga los pesos desde el archivo de configuración (fuente de verdad única,
    compartida entre la tool del agente y el cálculo del puntaje en Python)."""
    if not CONFIG_PESOS_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de configuración de pesos: {CONFIG_PESOS_PATH}"
        )

    datos = json.loads(CONFIG_PESOS_PATH.read_text(encoding="utf-8"))
    pesos = {k: v for k, v in datos.items() if not k.startswith("_")}

    faltantes = DIMENSIONES_VALIDAS - pesos.keys()
    if faltantes:
        raise ValueError(f"Faltan pesos para las dimensiones: {faltantes}")

    total = sum(pesos.values())
    if not (0.99 <= total <= 1.01):
        raise ValueError(f"Los pesos en {CONFIG_PESOS_PATH} deben sumar 1.0 (suma actual: {total}).")

    return pesos


@tool
def obtener_pesos_dimensiones() -> str:
    """Devuelve el peso relativo (0-1) de cada dimensión de evaluación de la
    llamada, definido por el equipo de Calidad del contact center. La suma de
    todos los pesos es 1.0. Usalo para saber qué dimensiones son más críticas
    en el puntaje global y para explicar la metodología en el informe.
    """
    pesos = cargar_pesos_dimensiones()
    lineas = "\n".join(f"- {dim}: {peso:.0%}" for dim, peso in pesos.items())
    return f"Pesos actuales de las dimensiones (suman 100%):\n{lineas}"


# ---------------------------------------------------------------------------
# Editor de Markdown
# ---------------------------------------------------------------------------
def _ruta_segura(nombre_archivo: str) -> Path:
    """Evita path traversal: solo toma el nombre de archivo, siempre dentro
    de OUTPUT_DIR, y fuerza extensión .md."""
    nombre = Path(nombre_archivo).name or "informe.md"
    if not nombre.endswith(".md"):
        nombre += ".md"
    OUTPUT_DIR.mkdir(exist_ok=True)
    return OUTPUT_DIR / nombre


@tool
def editor_markdown(
    operacion: Literal["crear", "agregar_seccion", "reemplazar_seccion", "leer"],
    nombre_archivo: str,
    titulo_seccion: str = "",
    contenido: str = "",
) -> str:
    """Editor de documentos Markdown para construir el informe de la llamada.

    Operaciones disponibles:
    - "crear": crea (o sobrescribe por completo) el archivo con `contenido` como
      cuerpo inicial. Usalo una sola vez, al principio, para el título e
      información general del informe.
    - "agregar_seccion": agrega al final del archivo una sección nueva
      "## {titulo_seccion}" con `contenido`. Si el archivo no existe, lo crea.
    - "reemplazar_seccion": reemplaza el contenido de una sección "##
      {titulo_seccion}" ya existente por `contenido`. Si esa sección no existe
      todavía, la agrega al final.
    - "leer": devuelve el contenido actual del archivo, útil para revisar lo
      escrito hasta ahora antes de seguir editando.

    Args:
        operacion: una de "crear", "agregar_seccion", "reemplazar_seccion", "leer".
        nombre_archivo: nombre del archivo .md (siempre se guarda dentro de ./output/).
        titulo_seccion: encabezado de la sección sin '##'. Requerido para
            agregar_seccion y reemplazar_seccion.
        contenido: contenido en Markdown a escribir en esa sección o archivo.
    """
    ruta = _ruta_segura(nombre_archivo)

    if operacion == "leer":
        if not ruta.exists():
            return f"El archivo '{ruta.name}' todavía no existe."
        return ruta.read_text(encoding="utf-8")

    if operacion == "crear":
        ruta.write_text(contenido.strip() + "\n", encoding="utf-8")
        archivos_editados.append(str(ruta))
        return f"Archivo '{ruta.name}' creado en {ruta}."

    if operacion in ("agregar_seccion", "reemplazar_seccion") and not titulo_seccion:
        return "ERROR: 'titulo_seccion' es obligatorio para esta operación."

    texto_actual = ruta.read_text(encoding="utf-8") if ruta.exists() else ""
    encabezado = f"## {titulo_seccion}"

    if operacion == "agregar_seccion":
        bloque_nuevo = f"\n\n{encabezado}\n{contenido.strip()}\n"
        ruta.write_text(texto_actual + bloque_nuevo, encoding="utf-8")
        archivos_editados.append(str(ruta))
        return f"Sección '{titulo_seccion}' agregada a '{ruta.name}'."

    # reemplazar_seccion
    patron = re.compile(
        rf"(^##\s+{re.escape(titulo_seccion)}\s*\n)(.*?)(?=\n##\s+|\Z)",
        re.DOTALL | re.MULTILINE,
    )
    if patron.search(texto_actual):
        texto_actualizado = patron.sub(lambda m: m.group(1) + contenido.strip() + "\n", texto_actual)
    else:
        texto_actualizado = texto_actual + f"\n\n{encabezado}\n{contenido.strip()}\n"
    ruta.write_text(texto_actualizado, encoding="utf-8")
    archivos_editados.append(str(ruta))
    return f"Sección '{titulo_seccion}' reemplazada en '{ruta.name}'."


@tool
def leer_transcripcion(ruta: str) -> str:
    """Lee el contenido de un archivo de texto con la transcripción de una llamada.

    Args:
        ruta: Ruta al archivo de transcripción, por ejemplo './data/call.txt'.
    """
    p = Path(ruta)
    if not p.exists():
        return f"ERROR: no se encontró el archivo en '{ruta}'."
    try:
        contenido = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        contenido = p.read_text(encoding="latin-1")
    if not contenido.strip():
        return f"ERROR: el archivo '{ruta}' está vacío."
    return contenido