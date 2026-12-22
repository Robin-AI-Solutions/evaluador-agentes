import json

import pytest

from evaluador_agentes import (
    DEFAULT_PROFILES, Case, EvaluationPolicy, evaluate_case, get_specs, policy_from_config,
    register_specs_from_dicts, run, specs_for_case, task_of,
)
from evaluador_agentes.sources import JsonlSource


class FakeJudge:
    def __init__(self, reply='{"score": 0.8, "reasoning": "bien"}'):
        self.reply, self.prompts = reply, []

    def complete(self, system, user):
        self.prompts.append(user)
        return self.reply


def names(specs):
    return [s.name for s in specs]


# --- task_of ---------------------------------------------------------------

def test_task_of_explicit_task_type_wins():
    case = Case({"task_type": "clasificacion", "component": "busqueda_x", "labels": ["retrieval"]})
    assert task_of(case, {"por_componente": {"busqueda_*": "busqueda"}}) == "clasificacion"


def test_task_of_por_componente_glob():
    cfg = {"por_componente": {"clasificar_*": "clasificacion", "busqueda_*": "busqueda"}}
    assert task_of(Case({"component": "clasificar_ticket"}), cfg) == "clasificacion"
    assert task_of(Case({"component": "busqueda_kb", "tool_calls": [{"name": "a"}]}), cfg) == "busqueda"


def test_task_of_retrieval_label_then_tool_calls_then_conversation():
    assert task_of(Case({"component": "otro", "labels": ["retrieval"]}), None) == "busqueda"
    assert task_of(Case({"tool_calls": [{"name": "a"}]}), None) == "herramientas"
    assert task_of(Case({"input": "hola"}), None) == "conversacion"
    assert task_of(Case({"task_type": "inventada"}), {}) == "conversacion"


# --- specs_for_case --------------------------------------------------------

def test_specs_for_case_default_profiles_without_config():
    case = Case({"task_type": "busqueda"})
    assert names(specs_for_case(case, None)) == DEFAULT_PROFILES["busqueda"]


def test_specs_for_case_bot_profile_replaces_only_its_task():
    cfg = {"perfiles": {"clasificacion": ["json_valido", "latencia"]}, "evaluators": ["helpfulness"]}
    assert names(specs_for_case(Case({"task_type": "clasificacion"}), cfg)) == ["json_valido", "latencia"]
    assert names(specs_for_case(Case({"task_type": "busqueda"}), cfg)) == DEFAULT_PROFILES["busqueda"]


def test_specs_for_case_por_componente_selects_profile():
    cfg = {"perfiles": {"busqueda": ["encontro_resultados"]}, "por_componente": {"busqueda_*": "busqueda"}}
    assert names(specs_for_case(Case({"component": "busqueda_kb"}), cfg)) == ["encontro_resultados"]


def test_specs_for_case_evaluators_without_profiles_is_same_list_for_all():
    cfg = {"evaluators": ["correctness", "output_not_empty"]}
    for t in ("clasificacion", "busqueda"):
        assert names(specs_for_case(Case({"task_type": t}), cfg)) == ["correctness", "output_not_empty"]


def test_specs_for_case_applies_umbrales_and_latency_per_task():
    cfg = {"perfiles": {"clasificacion": ["cumple_reglas", "latencia"]},
           "umbrales": {"cumple_reglas": 0.7}, "latencia_ms": {"clasificacion": 8000}}
    specs = specs_for_case(Case({"task_type": "clasificacion"}), cfg)
    assert specs[0].threshold == 0.7
    assert get_specs(["cumple_reglas"])[0].threshold == 0.5  # el catálogo no cambia
    case = Case({"task_type": "clasificacion", "metrics": {"latency_ms": 7000}})
    assert evaluate_case(case, specs[1:], None).passed is True


def test_specs_for_case_extra_specs_and_evaluadores_propios():
    propio = {"name": "gdc_desbloqueo", "prompt": "Evalúa {output}", "requires": ["output"]}
    cfg = {"perfiles": {"conversacion": ["gdc_desbloqueo", "otro_bot"]}, "evaluadores_propios": [propio]}
    extra = register_specs_from_dicts([{"name": "otro_bot", "prompt": "Evalúa {input}"}])
    assert names(specs_for_case(Case({}), cfg, extra_specs=extra)) == ["gdc_desbloqueo", "otro_bot"]
    with pytest.raises(KeyError):  # no quedaron registrados globalmente
        get_specs(["gdc_desbloqueo"])


def test_specs_for_case_unknown_name_raises_readable_keyerror():
    with pytest.raises(KeyError, match="no_existe"):
        specs_for_case(Case({"task_type": "busqueda"}), {"perfiles": {"busqueda": ["no_existe"]}})


def test_register_specs_from_dicts_validates():
    with pytest.raises(ValueError, match="prompt"):
        register_specs_from_dicts([{"name": "x"}])
    with pytest.raises(ValueError, match="name"):
        register_specs_from_dicts([{"prompt": "p"}])
    with pytest.raises(ValueError, match="threshold"):
        register_specs_from_dicts([{"name": "x", "prompt": "p", "threshold": 2}])
    with pytest.raises(ValueError, match="marcadores"):
        register_specs_from_dicts([{"name": "x", "prompt": "Evalúa {salida}"}])


# --- política --------------------------------------------------------------

def _case_with(scores):
    """Caso con evaluadores en código que devuelven los puntajes dados."""
    from evaluador_agentes import EvaluatorSpec
    specs = [EvaluatorSpec(name=n, kind="code", func=lambda c, v=v: (v, "")) for n, v in scores.items()]
    return Case({"output": "x"}), specs


def test_policy_none_keeps_all_must_pass():
    case, specs = _case_with({"critico": 1.0, "apoyo": 0.2})
    assert evaluate_case(case, specs, None).passed is False
    assert policy_from_config({"evaluators": ["x"]}) is None and policy_from_config(None) is None


def test_policy_with_criticos_ignores_failed_support():
    case, specs = _case_with({"critico": 1.0, "apoyo": 0.2})
    policy = policy_from_config({"criticos": ["critico"]})
    res = evaluate_case(case, specs, None, policy)
    assert res.passed is True and res.score == 0.6
    case, specs = _case_with({"critico": 0.3, "apoyo": 1.0})
    assert evaluate_case(case, specs, None, policy).passed is False


def test_policy_with_criticos_and_average():
    case, specs = _case_with({"critico": 1.0, "apoyo": 0.2})
    policy = EvaluationPolicy(criticos=("critico",), umbral_promedio=0.7)
    assert evaluate_case(case, specs, None, policy).passed is False


def test_policy_without_criticos_uses_average_only():
    case, specs = _case_with({"a": 0.9, "b": 0.4})
    assert evaluate_case(case, specs, None, policy_from_config({"umbral_promedio": 0.6})).passed is True
    assert evaluate_case(case, specs, None, policy_from_config({"umbral_promedio": 0.7})).passed is False


def test_policy_umbrales_override_spec_threshold():
    case, specs = _case_with({"a": 0.6})
    assert evaluate_case(case, specs, None, EvaluationPolicy(umbrales={"a": 0.7})).passed is False


def test_skipped_critical_does_not_block():
    res = evaluate_case(Case({"output": "x"}), get_specs(["acierto_campos", "output_not_empty"]), None,
                        EvaluationPolicy(criticos=("acierto_campos",), umbral_promedio=0.5))
    assert res.results[0].skipped and res.passed is True


# --- evaluadores en código -------------------------------------------------

def test_json_valido_accepts_fenced_block():
    ok = Case({"output": 'Respuesta:\n```json\n{"tipo": "Incidente"}\n```'})
    bad = Case({"output": "tipo: incidente"})
    spec = get_specs(["json_valido"])
    assert evaluate_case(ok, spec, None).score == 1.0
    assert evaluate_case(bad, spec, None).score == 0.0


def test_acierto_campos_normalizes_accents_case_spaces_and_fence():
    case = Case({
        "expected": {"tipo": "Petición", "categoria": "Facturación  Errada", "prioridad": "alta"},
        "output": '```json\n{"Tipo": "peticion", "categoria": "FACTURACION errada", "prioridad": "media"}\n```',
    })
    res = evaluate_case(case, get_specs(["acierto_campos"]), None).results[0]
    assert res.score == round(2 / 3, 4) and res.passed is True
    assert "prioridad" in res.reasoning and "tipo" not in res.reasoning.split("Fallidos:")[1]


def test_acierto_campos_non_json_output_and_missing_expected():
    spec = get_specs(["acierto_campos"])
    assert evaluate_case(Case({"expected": {"a": "1"}, "output": "no json"}), spec, None).score == 0.0
    assert evaluate_case(Case({"output": "{}"}), spec, None).results[0].skipped


def test_latencia_default_limit_and_skip_without_metric():
    spec = get_specs(["latencia"])
    assert evaluate_case(Case({"metrics": {"latency_ms": 5000}}), spec, None).passed is True
    assert evaluate_case(Case({"metrics": {"latency_ms": 5001}}), spec, None).passed is False
    assert evaluate_case(Case({"output": "x"}), spec, None).results[0].skipped


def test_latencia_per_task_limit():
    cfg = {"perfiles": {"busqueda": ["latencia"], "clasificacion": ["latencia"]},
           "latencia_ms": {"busqueda": 1000, "clasificacion": 8000}}
    slow = {"metrics": {"latency_ms": 3000}}
    busq = Case({**slow, "task_type": "busqueda"})
    clas = Case({**slow, "task_type": "clasificacion"})
    assert evaluate_case(busq, specs_for_case(busq, cfg), None).passed is False
    assert evaluate_case(clas, specs_for_case(clas, cfg), None).passed is True


def test_encontro_resultados():
    spec = get_specs(["encontro_resultados"])
    assert evaluate_case(Case({"metrics": {"results": 3}}), spec, None).score == 1.0
    assert evaluate_case(Case({"metrics": {"results": 0}, "output": "algo"}), spec, None).score == 0.0
    assert evaluate_case(Case({"output": "Sin resultados."}), spec, None).score == 0.0
    assert evaluate_case(Case({"output": "Doc 1: tarifa"}), spec, None).score == 1.0


# --- evaluadores LLM -------------------------------------------------------

def test_cumple_reglas_reads_system_message_from_input():
    judge = FakeJudge()
    case = Case({
        "input": {"messages": [
            {"role": "system", "content": [{"type": "text", "text": "REGLA: prioridad alta si hay fuga"}]},
            {"role": "user", "content": "huele a gas"},
        ]},
        "output": '{"prioridad": "alta"}', "context": "contexto que no se usa",
    })
    res = evaluate_case(case, get_specs(["cumple_reglas"]), judge)
    assert res.score == 0.8
    reglas = judge.prompts[0].split("Reglas:")[1].split("Entrada:")[0]
    assert "REGLA: prioridad alta si hay fuga" in reglas and "contexto que no se usa" not in reglas


def test_cumple_reglas_falls_back_to_context_or_skips():
    judge = FakeJudge()
    evaluate_case(Case({"input": "x", "output": "y", "context": "REGLAS DEL CONTEXTO"}),
                  get_specs(["cumple_reglas"]), judge)
    assert "REGLAS DEL CONTEXTO" in judge.prompts[0].split("Reglas:")[1]
    res = evaluate_case(Case({"input": "x", "output": "y"}), get_specs(["cumple_reglas"]), judge)
    assert res.results[0].skipped and len(judge.prompts) == 1


def test_relevancia_contexto_requires_context():
    judge = FakeJudge()
    assert evaluate_case(Case({"input": "q"}), get_specs(["relevancia_contexto"]), judge).results[0].skipped
    assert evaluate_case(Case({"input": "q", "context": "doc"}), get_specs(["relevancia_contexto"]), judge).score == 0.8


# --- run con config --------------------------------------------------------

def test_run_with_config_uses_profiles_and_policy(tmp_path):
    rows = [
        {"run_id": "r", "case_id": "c1", "task_type": "clasificacion",
         "expected": {"tipo": "Incidente"}, "output": '{"tipo": "incidente"}', "metrics": {"latency_ms": 7000}},
        {"run_id": "r", "case_id": "c2", "component": "busqueda_kb", "input": "q",
         "output": "Doc 1", "context": "doc", "metrics": {"latency_ms": 900}},
    ]
    src = tmp_path / "in.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = tmp_path / "out.jsonl"
    cfg = {
        "perfiles": {"clasificacion": ["json_valido", "acierto_campos", "latencia"]},
        "por_componente": {"busqueda_*": "busqueda"},
        "latencia_ms": {"clasificacion": 8000, "busqueda": 1000},
        "criticos": ["acierto_campos"], "umbral_promedio": 0.7,
    }
    summary = run(JsonlSource(src, out), [], FakeJudge(), config=cfg)
    assert summary["submitted"] == 2 and summary["passed"] == 2
    verdicts = [json.loads(line) for line in out.read_text().splitlines()]
    assert set(verdicts[0]["scores"]) == {"json_valido", "acierto_campos", "latencia"}
    assert set(verdicts[1]["scores"]) == {"encontro_resultados", "relevancia_contexto", "latencia"}
    assert verdicts[0]["evaluator"].startswith("evaluador-agentes@0.3.0(json_valido")


def test_run_with_config_without_lists_uses_given_specs(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"run_id": "r", "case_id": "a", "input": "h", "output": "b"}) + "\n")
    out = tmp_path / "out.jsonl"
    summary = run(JsonlSource(src, out), get_specs(["correctness"]), FakeJudge(), config={"umbral_promedio": 0.9})
    assert summary["evaluated"] == 1 and summary["passed"] == 0
