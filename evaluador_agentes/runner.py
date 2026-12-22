from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import replace
from typing import Any, Protocol

from .judge import SYSTEM_PROMPT, Judge, JudgeError, parse_judgement
from .models import Case, CaseResult, EvaluationPolicy, EvaluationResult, EvaluatorSpec, SkipEvaluation, dumps
from .profiles import policy_from_config, specs_for_case


class Source(Protocol):
    def pending(self) -> list[Case]: ...
    def submit(self, result: CaseResult, evaluator_id: str) -> None: ...


class _Safe(defaultdict):
    def __missing__(self, key: str) -> str:
        return "(no disponible)"


def _text(content: Any) -> str:
    if isinstance(content, list):  # bloques [{"type": "text", "text": ...}]
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content if isinstance(content, str) else dumps(content)


def rules_of(case: Case) -> str:
    """Reglas del agente: los mensajes ``system`` de ``input.messages``; si no hay, ``context``."""
    data = case.get("input")
    if isinstance(data, str) and data.lstrip().startswith("{"):
        try:
            data = json.loads(data)
        except ValueError:
            pass
    messages = data.get("messages") if isinstance(data, dict) else None
    system = [_text(m.get("content")) for m in messages or [] if isinstance(m, dict) and m.get("role") == "system"]
    rules = "\n\n".join(t for t in system if t.strip())
    return rules or (dumps(case.get("context")) if case.has("context") else "")


def _render(spec: EvaluatorSpec, case: Case, tool_call: dict[str, Any] | None = None) -> str:
    values = _Safe(str)
    for key in ("input", "output", "expected", "context"):
        values[key] = dumps(case.get(key))
    values["available_tools"] = dumps(case.get("available_tools"))
    values["tool_call"] = dumps(tool_call)
    if "{rules}" in spec.prompt:
        values["rules"] = rules_of(case)
    return spec.prompt.format_map(values)


def _judge_once(judge: Judge, spec: EvaluatorSpec, case: Case, tool_call=None) -> tuple[float, str]:
    return parse_judgement(judge.complete(SYSTEM_PROMPT, _render(spec, case, tool_call)))


def evaluate_one(case: Case, spec: EvaluatorSpec, judge: Judge | None) -> EvaluationResult:
    missing = [f for f in spec.requires if not case.has(f)]
    if missing:
        return EvaluationResult(spec.name, skipped=True, reasoning=f"falta {', '.join(missing)}")
    if "{rules}" in spec.prompt and not rules_of(case):
        return EvaluationResult(spec.name, skipped=True, reasoning="faltan reglas (system en input.messages o context)")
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
    except SkipEvaluation as exc:
        return EvaluationResult(spec.name, skipped=True, reasoning=str(exc))
    except Exception as exc:  # un evaluador fallido no tumba el caso
        return EvaluationResult(spec.name, error=True, reasoning=str(exc) or type(exc).__name__)
    score = max(0.0, min(1.0, float(score)))
    return EvaluationResult(spec.name, round(score, 4), score >= spec.threshold, why)


def evaluate_case(
    case: Case, specs: list[EvaluatorSpec], judge: Judge | None, policy: EvaluationPolicy | None = None,
) -> CaseResult:
    """Juzga el caso con cada spec. Con ``policy``, sus ``umbrales`` reemplazan los de los specs."""
    if policy is not None and policy.umbrales:
        specs = [replace(s, threshold=float(policy.umbrales[s.name])) if s.name in policy.umbrales else s
                 for s in specs]
    return CaseResult(case, [evaluate_one(case, s, judge) for s in specs], policy)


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
    evaluator_id: str = "evaluador-agentes@0.3.0",
    config: dict[str, Any] | None = None,
    extra_specs: list[EvaluatorSpec] | None = None,
) -> dict[str, Any]:
    """Evalúa los casos pendientes de la fuente y registra el veredicto de cada uno.

    Con ``config`` (la del bot), cada caso usa ``specs_for_case`` y la política de
    ``policy_from_config``; si la config no trae ``perfiles`` ni ``evaluators``, se
    usan los ``specs`` dados. Sin ``config``, todo como antes.
    """
    policy = policy_from_config(config)
    if config is not None and specs and not (config.get("perfiles") or config.get("evaluators")):
        config = {**config, "evaluators": [s.name for s in specs]}
    extra = [*specs, *(extra_specs or [])]
    pending = [c for c in source.pending() if sampled(c, sample_rate)]
    if limit is not None:
        pending = pending[:limit]
    results, submitted, failed = [], 0, 0
    for case in pending:
        case_specs = specs if config is None else specs_for_case(case, config, extra)
        result = evaluate_case(case, case_specs, judge, policy)
        results.append(result)
        if result.score is None:
            failed += 1
            continue
        if not dry_run:
            source.submit(result, f"{evaluator_id}({','.join(s.name for s in case_specs)})")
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
