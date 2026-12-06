import json

import pytest

from evaluador_agentes import (
    Case, JudgeError, all_specs, code_evaluator, evaluate_case, get_specs,
    load_specs_from_yaml, parse_judgement, run,
)
from evaluador_agentes.runner import sampled
from evaluador_agentes.sources import JsonlSource


class FakeJudge:
    def __init__(self, reply='{"score": 0.8, "reasoning": "bien"}'):
        self.reply, self.prompts = reply, []

    def complete(self, system, user):
        self.prompts.append(user)
        return self.reply


CASE = {"run_id": "r1", "case_id": "a", "input": "hola", "output": "buenas", "expected": "buenas"}


def test_parse_judgement_clamps_and_rejects():
    assert parse_judgement('texto {"score": 1.7, "reasoning": "x"} fin') == (1.0, "x")
    with pytest.raises(JudgeError):
        parse_judgement("sin json")
    with pytest.raises(JudgeError):
        parse_judgement('{"reasoning": "falta score"}')


def test_catalog_has_core_evaluators():
    names = set(all_specs())
    assert {"correctness", "faithfulness", "tool_selection", "goal_success_gt", "output_not_empty"} <= names
    with pytest.raises(KeyError):
        get_specs(["no_existe"])


def test_llm_evaluator_scores_and_prompt_contains_case():
    judge = FakeJudge()
    res = evaluate_case(Case(CASE), get_specs(["correctness"]), judge)
    assert res.score == 0.8 and res.passed is True
    assert "hola" in judge.prompts[0] and "buenas" in judge.prompts[0]


def test_missing_required_field_is_skipped_not_judged():
    judge = FakeJudge()
    res = evaluate_case(Case({**CASE, "expected": None}), get_specs(["correctness_gt"]), judge)
    assert res.score is None and res.results[0].skipped and judge.prompts == []


def test_judge_error_does_not_break_other_evaluators():
    class Boom(FakeJudge):
        def complete(self, system, user):
            if "equivalencia" in user:
                raise JudgeError("caído")
            return super().complete(system, user)

    res = evaluate_case(Case(CASE), get_specs(["correctness_gt", "helpfulness"]), Boom())
    assert res.results[0].error and res.score == 0.8


def test_tool_level_averages_calls():
    replies = iter(['{"score": 1.0}', '{"score": 0.0}'])

    class J:
        def complete(self, s, u):
            return next(replies)

    case = Case({**CASE, "tool_calls": [{"name": "a"}, {"name": "b"}]})
    res = evaluate_case(case, get_specs(["tool_selection"]), J())
    assert res.score == 0.5 and res.passed is True


def test_code_evaluators_and_aggregate_pass_all():
    case = Case({**CASE, "metrics": {"latency_ms": 9000}})
    res = evaluate_case(case, get_specs(["output_not_empty", "latency_under_5s"]), None)
    assert res.score == 0.5 and res.passed is False


def test_custom_yaml_and_registry(tmp_path):
    f = tmp_path / "e.yaml"
    f.write_text("- name: mi_eval\n  prompt: 'Evalúa {output}'\n  requires: [output]\n", encoding="utf-8")
    load_specs_from_yaml(f)
    res = evaluate_case(Case(CASE), get_specs(["mi_eval"]), FakeJudge())
    assert res.score == 0.8

    @code_evaluator("siempre_ok")
    def ok(case):
        return 1.0, "ok"

    assert evaluate_case(Case(CASE), get_specs(["siempre_ok"]), None).passed is True


def test_sampling_is_deterministic():
    c = Case(CASE)
    assert sampled(c, 1.0) and not sampled(c, 0.0)
    assert sampled(c, 0.5) == sampled(c, 0.5)


def test_run_jsonl_end_to_end(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps(CASE) + "\n" + json.dumps({**CASE, "case_id": "b", "evaluator": "x"}) + "\n")
    out = tmp_path / "out.jsonl"
    summary = run(JsonlSource(src, out), get_specs(["correctness"]), FakeJudge())
    assert summary["pending"] == 1 and summary["submitted"] == 1 and summary["avg_score"] == 0.8
    row = json.loads(out.read_text())
    assert row["case_id"] == "a" and row["evaluator"].startswith("evaluador-agentes@") and row["passed"] is True


def test_dry_run_writes_nothing(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps(CASE) + "\n")
    out = tmp_path / "out.jsonl"
    summary = run(JsonlSource(src, out), get_specs(["correctness"]), FakeJudge(), dry_run=True)
    assert summary["evaluated"] == 1 and summary["submitted"] == 0 and not out.exists()


def test_scores_map_has_per_evaluator_detail():
    res = evaluate_case(Case({**CASE, "expected": None}), get_specs(["correctness", "correctness_gt"]), FakeJudge())
    m = res.scores_map
    assert m["correctness"]["status"] == "ok" and m["correctness"]["score"] == 0.8
    assert m["correctness_gt"]["status"] == "skipped" and m["correctness_gt"]["score"] is None


def test_jsonl_verdict_includes_scores(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps(CASE) + "\n")
    out = tmp_path / "out.jsonl"
    run(JsonlSource(src, out), get_specs(["correctness"]), FakeJudge())
    assert json.loads(out.read_text())["scores"]["correctness"]["score"] == 0.8
