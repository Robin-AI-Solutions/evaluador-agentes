from __future__ import annotations

from pathlib import Path
from typing import Callable

import yaml

from ..models import Case, EvaluatorSpec
from .builtin import BUILTIN_SPECS

_CODE: dict[str, EvaluatorSpec] = {}
_CUSTOM: dict[str, EvaluatorSpec] = {}


def code_evaluator(name: str, *, level: str = "case", threshold: float = 0.5, description: str = ""):
    """Registra una función ``(Case) -> (score 0..1, explicación)`` como evaluador."""

    def deco(func: Callable[[Case], tuple[float, str]]):
        _CODE[name] = EvaluatorSpec(
            name=name, kind="code", level=level, threshold=threshold,
            description=description or (func.__doc__ or "").strip(), func=func,
        )
        return func

    return deco


@code_evaluator("output_not_empty", description="La salida no está vacía")
def _output_not_empty(case: Case) -> tuple[float, str]:
    ok = case.has("output")
    return (1.0, "Hay salida.") if ok else (0.0, "La salida está vacía.")


@code_evaluator("latency_under_5s", description="latency_ms menor a 5000")
def _latency(case: Case) -> tuple[float, str]:
    ms = (case.get("metrics") or {}).get("latency_ms")
    if ms is None:
        return 0.0, "Sin latency_ms en metrics."
    return (1.0, f"{ms} ms.") if ms < 5000 else (0.0, f"{ms} ms supera 5000.")


def load_specs_from_yaml(path: str | Path) -> list[EvaluatorSpec]:
    """Carga evaluadores LLM propios desde YAML y los registra.

    Formato: lista de {name, description, level, prompt, requires, threshold}.
    """
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    specs = []
    for item in items:
        spec = EvaluatorSpec(
            name=item["name"], description=item.get("description", ""), kind="llm",
            level=item.get("level", "case"), prompt=item["prompt"],
            requires=tuple(item.get("requires", ())), threshold=float(item.get("threshold", 0.5)),
        )
        _CUSTOM[spec.name] = spec
        specs.append(spec)
    return specs


def all_specs() -> dict[str, EvaluatorSpec]:
    return {**BUILTIN_SPECS, **_CODE, **_CUSTOM}


def get_specs(names: list[str]) -> list[EvaluatorSpec]:
    available = all_specs()
    unknown = [n for n in names if n not in available]
    if unknown:
        raise KeyError(f"Evaluadores desconocidos: {', '.join(unknown)}. Disponibles: {', '.join(sorted(available))}")
    return [available[n] for n in names]
