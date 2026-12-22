from __future__ import annotations

import json
import re
import string
import unicodedata
from pathlib import Path
from typing import Any, Callable

import yaml

from ..models import Case, EvaluatorSpec, SkipEvaluation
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


DEFAULT_LATENCY_MS = 5000


def latency_spec(limit_ms: float = DEFAULT_LATENCY_MS) -> EvaluatorSpec:
    """Evaluador ``latencia`` ligado a un límite: ``metrics.latency_ms`` <= ``limit_ms``."""

    def check(case: Case) -> tuple[float, str]:
        ms = (case.get("metrics") or {}).get("latency_ms")
        if ms is None:
            raise SkipEvaluation("sin latency_ms en metrics")
        return (1.0, f"{ms} ms (límite {limit_ms:g}).") if ms <= limit_ms else (0.0, f"{ms} ms supera {limit_ms:g}.")

    return EvaluatorSpec(name="latencia", kind="code", func=check,
                         description=f"latency_ms <= límite de la tarea ({limit_ms:g} ms)")


_CODE["latencia"] = latency_spec()


def parse_json_output(value: Any) -> Any:
    """La salida como JSON: acepta dict/list ya parseados y texto, con o sin bloque ```json```."""
    if isinstance(value, (dict, list)):
        return value
    text = str(value or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return json.loads(fence.group(1) if fence else text)


def _norm(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return " ".join(text.lower().split())


@code_evaluator("json_valido", description="La salida es JSON válido (acepta bloque ```json```)")
def _json_valido(case: Case) -> tuple[float, str]:
    try:
        parse_json_output(case.get("output"))
    except ValueError as exc:
        return 0.0, f"La salida no es JSON válido: {exc}"
    return 1.0, "JSON válido."


@code_evaluator("acierto_campos", description="Fracción de campos de expected que coinciden con la salida JSON")
def _acierto_campos(case: Case) -> tuple[float, str]:
    expected = case.get("expected")
    if isinstance(expected, str):
        try:
            expected = parse_json_output(expected)
        except ValueError:
            pass
    if not isinstance(expected, dict) or not expected:
        raise SkipEvaluation("expected no es un dict de campos")
    if not case.has("output"):
        raise SkipEvaluation("falta output")
    try:
        output = parse_json_output(case.get("output"))
    except ValueError:
        return 0.0, "La salida no es JSON; ningún campo comparable."
    if not isinstance(output, dict):
        return 0.0, "La salida JSON no es un objeto."
    got = {_norm(k): v for k, v in output.items()}
    failed = []
    for key, want in expected.items():
        value = got.get(_norm(key))
        if value is None or _norm(value) != _norm(want):
            failed.append(f"{key} (esperado {want!r}, obtenido {value!r})")
    ok = len(expected) - len(failed)
    why = f"{ok}/{len(expected)} campos correctos."
    return ok / len(expected), why + (f" Fallidos: {'; '.join(failed)}." if failed else "")


_EMPTY = {"", "sin resultados", "no se encontraron resultados", "[]", "{}", "null", "none"}


@code_evaluator("encontro_resultados", description="La búsqueda devolvió al menos un resultado")
def _encontro_resultados(case: Case) -> tuple[float, str]:
    n = (case.get("metrics") or {}).get("results")
    if isinstance(n, (int, float)) and not isinstance(n, bool):
        return (1.0, f"{n:g} resultados.") if n > 0 else (0.0, "0 resultados.")
    output = case.get("output")
    if output in (None, [], {}) or _norm(output).strip(" .") in _EMPTY:
        return 0.0, "Sin resultados."
    return 1.0, "Hay resultados en la salida."


_FIELDS = {"input", "output", "expected", "context", "tool_call", "available_tools", "rules"}


def register_specs_from_dicts(
    items: list[dict], *, register: bool = False, strict: bool = True,
) -> list[EvaluatorSpec]:
    """Crea evaluadores LLM propios desde dicts {name, description, level, prompt, requires, threshold}.

    Valida los campos y lanza ``ValueError`` legible. Por defecto NO los registra
    globalmente (para no mezclar evaluadores de distintos bots): pásalos como
    ``extra_specs`` a ``specs_for_case``. Con ``register=True`` quedan en el catálogo.
    ``strict=False`` acepta marcadores desconocidos (se rinden como "(no disponible)").
    """
    specs = []
    for i, item in enumerate(items or []):
        where = f"evaluador #{i + 1}"
        if not isinstance(item, dict):
            raise ValueError(f"{where}: debe ser un objeto")
        name = item.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
            raise ValueError(f"{where}: 'name' es obligatorio (letras, números, _ o -)")
        where = f"evaluador '{name}'"
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{where}: 'prompt' es obligatorio")
        try:
            used = {f.split(".")[0].split("[")[0] for _, f, _, _ in string.Formatter().parse(prompt) if f}
        except ValueError as exc:
            raise ValueError(f"{where}: prompt mal formado ({exc}); usa {{{{ }}}} para llaves literales") from exc
        if strict and used - _FIELDS:
            raise ValueError(f"{where}: marcadores desconocidos {sorted(used - _FIELDS)}; válidos: {sorted(_FIELDS)}")
        level = item.get("level", "case")
        if level not in ("case", "tool"):
            raise ValueError(f"{where}: 'level' debe ser 'case' o 'tool'")
        requires = item.get("requires", ())
        if isinstance(requires, str) or not all(isinstance(r, str) for r in requires):
            raise ValueError(f"{where}: 'requires' debe ser una lista de nombres de campo")
        try:
            threshold = float(item.get("threshold", 0.5))
        except (TypeError, ValueError):
            threshold = -1.0
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"{where}: 'threshold' debe ser un número entre 0 y 1")
        specs.append(EvaluatorSpec(
            name=name, description=str(item.get("description", "")), kind="llm", level=level,
            prompt=prompt, requires=tuple(requires), threshold=threshold,
        ))
    if register:
        _CUSTOM.update({s.name: s for s in specs})
    return specs


def load_specs_from_yaml(path: str | Path) -> list[EvaluatorSpec]:
    """Carga evaluadores LLM propios desde YAML y los registra.

    Formato: lista de {name, description, level, prompt, requires, threshold}.
    """
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    return register_specs_from_dicts(items, register=True, strict=False)


def all_specs() -> dict[str, EvaluatorSpec]:
    return {**BUILTIN_SPECS, **_CODE, **_CUSTOM}


def get_specs(names: list[str]) -> list[EvaluatorSpec]:
    available = all_specs()
    unknown = [n for n in names if n not in available]
    if unknown:
        raise KeyError(f"Evaluadores desconocidos: {', '.join(unknown)}. Disponibles: {', '.join(sorted(available))}")
    return [available[n] for n in names]
