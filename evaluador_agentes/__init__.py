"""Evaluador propio de agentes (sin dependencia de servicios de evaluación de terceros)."""

from .evaluators import (
    all_specs, code_evaluator, get_specs, latency_spec, load_specs_from_yaml, register_specs_from_dicts,
)
from .judge import AnthropicJudge, JudgeError, parse_judgement
from .models import Case, CaseResult, EvaluationPolicy, EvaluationResult, EvaluatorSpec, SkipEvaluation
from .profiles import DEFAULT_PROFILES, TASKS, policy_from_config, specs_for_case, task_of
from .runner import evaluate_case, run

__all__ = [
    "Case", "CaseResult", "EvaluationPolicy", "EvaluationResult", "EvaluatorSpec", "SkipEvaluation",
    "AnthropicJudge", "JudgeError", "parse_judgement",
    "all_specs", "get_specs", "code_evaluator", "load_specs_from_yaml", "register_specs_from_dicts",
    "latency_spec", "DEFAULT_PROFILES", "TASKS", "task_of", "specs_for_case", "policy_from_config",
    "evaluate_case", "run",
]
__version__ = "0.3.0"
