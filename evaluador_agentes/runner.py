from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Protocol

from .judge import SYSTEM_PROMPT, Judge, JudgeError, parse_judgement
from .models import Case, CaseResult, EvaluationResult, EvaluatorSpec, dumps


class Source(Protocol):
    def pending(self) -> list[Case]: ...
    def submit(self, result: CaseResult, evaluator_id: str) -> None: ...


class _Safe(defaultdict):
    def __missing__(self, key: str) -> str:
        return "(no disponible)"


def _render(spec: EvaluatorSpec, case: Case, tool_call: dict[str, Any] | None = None) -> str:
    values = _Safe(str)
    for key in ("input", "output", "expected", "context"):
        values[key] = dumps(case.get(key))
    values["available_tools"] = dumps(case.get("available_tools"))
    values["tool_call"] = dumps(tool_call)
    return spec.prompt.format_map(values)


def _judge_once(judge: Judge, spec: EvaluatorSpec, case: Case, tool_call=None) -> tuple[float, str]:
    return parse_judgement(judge.complete(SYSTEM_PROMPT, _render(spec, case, tool_call)))


def evaluate_one(case: Case, spec: EvaluatorSpec, judge: Judge | None) -> EvaluationResult:
    missing = [f for f in spec.requires if not case.has(f)]
    if missing:
        return EvaluationResult(spec.name, skipped=True, reasoning=f"falta {', '.join(missing)}")
    try:
        if spec.kind == "code":
            score, why = spec.func(case)  # type: ignore[misc]
        else:
            if judge is None:
                raise JudgeError("No hay juez configurado.")
            if spec.level == "tool":
                scored = [_judge_once(judge, spec, case, tc) for tc in case.tool_calls]
                score = sum(s for s, _ in scored) / len(scored)
                why = "; ".join(r for _, r in scored if r)
            else:
                score, why = _judge_once(judge, spec, case)
    except Exception as exc:  # un evaluador fallido no tumba el caso
        return EvaluationResult(spec.name, error=True, reasoning=str(exc) or type(exc).__name__)
    score = max(0.0, min(1.0, float(score)))
    return EvaluationResult(spec.name, round(score, 4), score >= spec.threshold, why)


def evaluate_case(case: Case, specs: list[EvaluatorSpec], judge: Judge | None) -> CaseResult:
    return CaseResult(case, [evaluate_one(case, s, judge) for s in specs])


def sampled(case: Case, rate: float) -> bool:
    """Muestreo determinista: el mismo caso cae siempre del mismo lado."""
    if rate >= 1.0:
        return True
    if rate <= 0.0:
        return False
    digest = hashlib.sha256(f"{case.run_id}:{case.case_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") / 2**32 < rate


def run(
    source: Source,
    specs: list[EvaluatorSpec],
    judge: Judge | None,
    *,
    sample_rate: float = 1.0,
    limit: int | None = None,
    dry_run: bool = False,
    evaluator_id: str = "evaluador-agentes@0.1.0",
) -> dict[str, Any]:
    """Evalúa los casos pendientes de la fuente y registra el veredicto de cada uno."""
    pending = [c for c in source.pending() if sampled(c, sample_rate)]
    if limit is not None:
        pending = pending[:limit]
    results, submitted, failed = [], 0, 0
    for case in pending:
        result = evaluate_case(case, specs, judge)
        results.append(result)
        if result.score is None:
            failed += 1
            continue
        if not dry_run:
            source.submit(result, f"{evaluator_id}({','.join(s.name for s in specs)})")
            submitted += 1
    judged = [r for r in results if r.score is not None]
    return {
        "pending": len(pending),
        "evaluated": len(judged),
        "submitted": submitted,
        "without_verdict": failed,
        "passed": sum(1 for r in judged if r.passed),
        "avg_score": round(sum(r.score for r in judged) / len(judged), 4) if judged else None,
        "results": results,
    }
