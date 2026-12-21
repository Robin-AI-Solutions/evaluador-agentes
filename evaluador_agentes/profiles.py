"""Perfiles de evaluadores por tipo de tarea y política de aprobación desde la configuración del bot.

Configuración (todo opcional): ``evaluators``, ``perfiles``, ``por_componente``,
``latencia_ms``, ``criticos``, ``umbrales``, ``umbral_promedio``, ``evaluadores_propios``.
"""

from __future__ import annotations

from dataclasses import replace
from fnmatch import fnmatchcase
from typing import Any

from .evaluators import DEFAULT_LATENCY_MS, all_specs, latency_spec, register_specs_from_dicts
from .models import Case, EvaluationPolicy, EvaluatorSpec

TASKS = ("clasificacion", "busqueda", "conversacion", "herramientas")

DEFAULT_PROFILES: dict[str, list[str]] = {
    "clasificacion": ["json_valido", "acierto_campos", "cumple_reglas", "latencia"],
    "busqueda": ["encontro_resultados", "relevancia_contexto", "latencia"],
    "conversacion": ["goal_success", "helpfulness", "correctness", "harmlessness", "latencia"],
    "herramientas": ["tool_selection", "tool_parameters", "goal_success", "latencia"],
}


def task_of(case: Case, config: dict[str, Any] | None = None) -> str:
    """Tipo de tarea del caso: ``task_type``; si falta, ``por_componente`` (glob sobre
    ``component``); si no, "busqueda" con label "retrieval", "herramientas" con
    ``tool_calls`` y "conversacion" en otro caso."""
    config = config or {}
    known = set(TASKS) | set(config.get("perfiles") or {})
    task = case.get("task_type")
    if isinstance(task, str) and task in known:
        return task
    component = case.get("component")
    if isinstance(component, str) and component:
        for pattern, mapped in (config.get("por_componente") or {}).items():
            if fnmatchcase(component, pattern):
                return mapped
    labels = case.get("labels") or []
    if "retrieval" in ([labels] if isinstance(labels, str) else labels):
        return "busqueda"
    if case.tool_calls:
        return "herramientas"
    return "conversacion"


def _latency_limit(config: dict[str, Any], task: str) -> float:
    limits = config.get("latencia_ms")
    if isinstance(limits, (int, float)):
        return float(limits)
    return float((limits or {}).get(task, DEFAULT_LATENCY_MS))


def specs_for_case(
    case: Case, config: dict[str, Any] | None = None, extra_specs: list[EvaluatorSpec] | None = None,
) -> list[EvaluatorSpec]:
    """Evaluadores del caso según la configuración.

    Con ``perfiles``: el perfil de su tarea (los del bot reemplazan por tarea a
    ``DEFAULT_PROFILES``). Sin ``perfiles``: ``evaluators`` (misma lista para todo).
    Sin ninguno: ``DEFAULT_PROFILES``. Aplica ``umbrales`` y liga ``latencia`` al
    límite de ``latencia_ms`` de la tarea. ``evaluadores_propios`` y ``extra_specs``
    se suman al catálogo solo para esta llamada. Nombres desconocidos → ``KeyError``.
    """
    config = config or {}
    task = task_of(case, config)
    own = register_specs_from_dicts(config.get("evaluadores_propios") or [])
    available = {**all_specs(), **{s.name: s for s in [*own, *(extra_specs or [])]}}

    profiles = {**DEFAULT_PROFILES, **(config.get("perfiles") or {})}
    if config.get("perfiles"):
        names = profiles.get(task) or config.get("evaluators") or profiles["conversacion"]
    else:
        names = config.get("evaluators") or profiles.get(task) or profiles["conversacion"]

    unknown = [n for n in names if n not in available]
    if unknown:
        raise KeyError(
            f"Evaluadores desconocidos para la tarea '{task}': {', '.join(unknown)}. "
            f"Disponibles: {', '.join(sorted(available))}"
        )
    thresholds = config.get("umbrales") or {}
    specs = []
    for name in names:
        spec = latency_spec(_latency_limit(config, task)) if name == "latencia" else available[name]
        if name in thresholds:
            spec = replace(spec, threshold=float(thresholds[name]))
        specs.append(spec)
    return specs


def policy_from_config(config: dict[str, Any] | None) -> EvaluationPolicy | None:
    """Política de aprobación del bot; ``None`` si no define ``criticos``, ``umbrales`` ni ``umbral_promedio``."""
    config = config or {}
    if not any(config.get(k) not in (None, [], {}) for k in ("criticos", "umbrales", "umbral_promedio")):
        return None
    avg = config.get("umbral_promedio")
    return EvaluationPolicy(
        criticos=tuple(config.get("criticos") or ()),
        umbrales={k: float(v) for k, v in (config.get("umbrales") or {}).items()},
        umbral_promedio=None if avg is None else float(avg),
    )
