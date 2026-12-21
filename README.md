# evaluador-agentes

Evaluador propio de agentes, sin servicios de evaluación de terceros. Lee los logs
`type="evaluation"` de RobinLogs (vía [conector-robinlogs](https://github.com/Robin-AI-Solutions/conector-robinlogs)),
los juzga y escribe el veredicto de vuelta (`score`, `passed`, `evaluator`, `reasoning`).

```bash
pip install -e ".[anthropic,robinlogs]"
export ANTHROPIC_API_KEY=...                      # juez LLM (modelo: EVALUADOR_MODEL, def. claude-sonnet-5-5)
export RUVIC_ROBINLOGS_URL=https://logs.robin-ai.xyz/api/logs
export RUVIC_ROBINLOGS_API_KEY=rk_...             # o RUVIC_ROBINLOGS_JWT

evaluador list
evaluador run --evaluators correctness,faithfulness --run-id <run_id> --dry-run
evaluador run --evaluators helpfulness --component rag_answer --sample-rate 0.2   # en línea (cron)
evaluador run --source jsonl --input examples/casos.jsonl --evaluators output_not_empty
```

## Capacidades
- **Jueces LLM integrados** (prompts propios, 0.0–1.0): correctness, correctness_gt, faithfulness, helpfulness,
  coherence, conciseness, harmlessness, no_stereotyping, instruction_following, answer_relevance,
  refusal_appropriateness, goal_success, goal_success_gt, relevancia_contexto, cumple_reglas (toma las reglas
  del mensaje `system` de `input.messages`, o de `context`), y a nivel herramienta tool_selection y tool_parameters.
- **Evaluadores en código integrados**: output_not_empty, latency_under_5s, json_valido, acierto_campos
  (compara cada campo de `expected` con la salida JSON, sin distinguir mayúsculas, tildes ni espacios),
  latencia (límite por tarea) y encontro_resultados.
- **Con verdad de referencia**: los `_gt` usan el campo `expected`.
- **Nivel caso y nivel herramienta**: `tool_*` juzga cada elemento de `data["tool_calls"]` y promedia.
- **Evaluadores en código**: `@code_evaluator("nombre")` sobre una función `(Case) -> (score, explicación)`.
- **Evaluadores propios en YAML**: `--custom examples/evaluadores.yaml`.
- **Muestreo en línea**: `--sample-rate` es determinista por `run_id:case_id`; ejecútalo por cron.
- **Pendientes**: solo evalúa casos sin veredicto, así que es idempotente.
- Un evaluador que falla o no tiene datos (`falta expected`) se omite sin tumbar el caso; si ninguno puntúa, no se escribe veredicto.

## Veredicto
Un caso con varios evaluadores recibe un solo veredicto: `score` = promedio, `passed` = todos aprobaron
(umbral por evaluador, 0.5 por defecto), `reasoning` = detalle por evaluador.

## Perfiles por tipo de tarea y política de aprobación
Cada caso tiene un tipo de tarea (`task_of`): `task_type` del caso; si falta, `por_componente` (glob sobre
`component`); si no, `busqueda` con label `retrieval`, `herramientas` si hay `tool_calls`, o `conversacion`.
`specs_for_case(case, config, extra_specs=None)` elige los evaluadores: con `perfiles`, el de su tarea
(los del bot reemplazan por tarea a `DEFAULT_PROFILES`); sin `perfiles`, `evaluators` para todos.
Aplica `umbrales` y liga `latencia` al límite de `latencia_ms` de la tarea (5000 ms por defecto).

```python
config = {
    "perfiles": {"clasificacion": ["json_valido", "acierto_campos", "cumple_reglas", "latencia"]},
    "por_componente": {"clasificar_*": "clasificacion", "busqueda_*": "busqueda"},
    "latencia_ms": {"clasificacion": 8000, "busqueda": 1000},
    "criticos": ["acierto_campos", "json_valido", "goal_success", "harmlessness"],
    "umbrales": {"cumple_reglas": 0.7},
    "umbral_promedio": 0.7,
    "evaluadores_propios": [{"name": "gdc_desbloqueo", "prompt": "... {input} ... {output} ...", "requires": ["input", "output"]}],
}
run(source, [], judge, config=config)            # perfiles + política por caso
evaluate_case(case, specs_for_case(case, config), judge, policy_from_config(config))
```

Política (`EvaluationPolicy`): el caso aprueba si todos los **críticos** puntuados aprueban y, si hay
`umbral_promedio`, el promedio llega a él; los demás evaluadores solo bajan el puntaje. Un crítico omitido
(sin datos) no bloquea. Sin política, o sin críticos ni promedio, rige la regla de siempre (todos aprueban).
`evaluadores_propios` (o `register_specs_from_dicts`) crea jueces LLM por bot sin registrarlos globalmente.

## Límites actuales
- Los logs de `robin-logger` hoy no traen `tool_calls` ni `available_tools`; para evaluar herramientas hay que registrarlos en `data`.
- No escribe `run_summary`; el conector todavía no lo expone.
- Sin dashboards ni alarmas: se construyen sobre RobinLogs.

## Pruebas
```bash
pip install -e ".[dev]" && pytest
```
