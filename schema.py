"""
Esquema de salida estructurada para el análisis de calidad de atención.

Cada dimensión se evalúa de 1 (deficiente) a 5 (excelente), con una
justificación obligatoria basada en evidencia real de la transcripción.
Esto evita que el modelo dé puntuaciones "flotantes" sin sustento.
"""

from typing import Literal
from pydantic import BaseModel, Field


class EvaluacionDimension(BaseModel):
    puntuacion: int = Field(
        ...,
        ge=1,
        le=5,
        description="1 = deficiente, 2 = insuficiente, 3 = aceptable, 4 = bueno, 5 = excelente",
    )
    justificacion: str = Field(
        ...,
        description="Explicación concreta de por qué se asignó esa puntuación, "
        "basada únicamente en lo que ocurrió en la llamada.",
    )
    evidencia: list[str] = Field(
        default_factory=list,
        description="Hasta 3 fragmentos breves y textuales de la transcripción "
        "que respaldan la evaluación (frases del agente o del cliente).",
    )


class AnalisisLlamada(BaseModel):
    resumen_llamada: str = Field(
        ..., description="Resumen de 2-3 frases: motivo del reclamo y cómo terminó la llamada."
    )
    motivo_reclamo: str = Field(..., description="Categoría/motivo del reclamo del cliente.")

    empatia: EvaluacionDimension = Field(
        ...,
        description="Evalúa si el agente reconoció las emociones del cliente, usó un "
        "tono cálido, evitó sonar robótico o indiferente, y validó la molestia del cliente "
        "sin ser condescendiente.",
    )
    resolucion: EvaluacionDimension = Field(
        ...,
        description="Evalúa si el reclamo quedó efectivamente resuelto o encaminado, si se "
        "dieron pasos claros y plazos concretos, y si el agente tomó ownership del problema "
        "en vez de derivar sin explicación.",
    )
    calidad_servicio: EvaluacionDimension = Field(
        ...,
        description="Evalúa profesionalismo general: claridad al hablar, precisión de la "
        "información brindada, cumplimiento del protocolo de apertura/cierre, y tiempos "
        "de espera o silencios injustificados.",
    )
    claridad_comunicacion: EvaluacionDimension = Field(
        ...,
        description="Evalúa si el agente explicó las cosas de forma comprensible, sin jerga "
        "innecesaria, confirmando que el cliente entendió los próximos pasos.",
    )
    adherencia_protocolo: EvaluacionDimension = Field(
        ...,
        description="Evalúa si se siguieron los pasos esperados del protocolo de registro de "
        "reclamos: identificación del cliente, verificación de datos, número de caso/ticket, "
        "explicación de siguientes pasos, despedida.",
    )

    fortalezas: list[str] = Field(
        ..., description="3 a 5 puntos fuertes concretos y específicos del agente en esta llamada."
    )
    areas_mejora: list[str] = Field(
        ...,
        description="3 a 5 recomendaciones concretas y accionables para mejorar, evitando "
        "consejos genéricos como 'ser más empático'.",
    )

    sentimiento_cliente_cierre: Literal["positivo", "neutral", "negativo"] = Field(
        ..., description="Estado emocional del cliente al finalizar la llamada."
    )
    riesgo_escalamiento: bool = Field(
        ...,
        description="True si el cliente parece propenso a volver a quejarse, pedir un "
        "supervisor, o escalar el reclamo por otro canal.",
    )