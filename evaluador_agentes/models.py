from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Case:
    """Un caso evaluable: el ``data`` de un log ``type="evaluation"``."""

    data: dict[str, Any]

    @property
    def run_id(self) -> str | None:
        return self.data.get("run_id")

    @property
    def case_id(self) -> str | None:
        return self.data.get("case_id")

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        calls = self.data.get("tool_calls")
        return calls if isinstance(calls, list) else []

    def get(self, key: str) -> Any:
        return self.data.get(key)

    def has(self, key: str) -> bool:
        value = self.data.get(key)
        return value not in (None, "", [], {})


@dataclass
class EvaluatorSpec:
    """Definición de un evaluador.

    ``kind="llm"``: un juez LLM con ``prompt``. ``kind="code"``: una función Python.
    ``level="case"`` juzga el caso completo; ``level="tool"`` juzga cada llamada
    a herramienta de ``data["tool_calls"]`` y promedia.
    """

    name: str
    description: str = ""
    kind: str = "llm"
    level: str = "case"
    prompt: str = ""
    requires: tuple[str, ...] = ()
    threshold: float = 0.5
    func: Callable[[Case], tuple[float, str]] | None = field(default=None, repr=False)


@dataclass
class EvaluationResult:
    evaluator: str
    score: float | None = None
    passed: bool | None = None
    reasoning: str = ""
    skipped: bool = False
    error: bool = False

    @property
    def status(self) -> str:
        return "skipped" if self.skipped else "error" if self.error else "ok"


@dataclass
class CaseResult:
    case: Case
    results: list[EvaluationResult]

    @property
    def scored(self) -> list[EvaluationResult]:
        return [r for r in self.results if r.score is not None]

    @property
    def score(self) -> float | None:
        s = self.scored
        return round(sum(r.score for r in s) / len(s), 4) if s else None

    @property
    def passed(self) -> bool | None:
        s = self.scored
        return all(r.passed for r in s) if s else None

    @property
    def scores_map(self) -> dict[str, dict[str, Any]]:
        """Detalle por evaluador para guardarlo en el veredicto (``data["scores"]``)."""
        return {
            r.evaluator: {
                "score": r.score,
                "passed": r.passed,
                "status": r.status,
                "note": (r.reasoning or "")[:300],
            }
            for r in self.results
        }

    @property
    def reasoning(self) -> str:
        parts = []
        for r in self.results:
            if r.skipped or r.error:
                parts.append(f"[{r.evaluator}] {'omitido' if r.skipped else 'error'}: {r.reasoning}")
            else:
                parts.append(f"[{r.evaluator}] {r.score:.2f}: {r.reasoning}")
        return " | ".join(parts)


def dumps(value: Any) -> str:
    if value is None:
        return "(no disponible)"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)
