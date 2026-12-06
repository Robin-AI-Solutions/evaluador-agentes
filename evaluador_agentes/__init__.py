"""Evaluador propio de agentes (sin dependencia de servicios de evaluación de terceros)."""

from .evaluators import all_specs, code_evaluator, get_specs, load_specs_from_yaml
from .judge import AnthropicJudge, JudgeError, parse_judgement
from .models import Case, CaseResult, EvaluationResult, EvaluatorSpec
from .runner import evaluate_case, run

__all__ = [
    "Case", "CaseResult", "EvaluationResult", "EvaluatorSpec",
    "AnthropicJudge", "JudgeError", "parse_judgement",
    "all_specs", "get_specs", "code_evaluator", "load_specs_from_yaml",
    "evaluate_case", "run",
]
__version__ = "0.2.0"
