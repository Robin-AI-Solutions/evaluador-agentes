from __future__ import annotations

import json
from pathlib import Path

from .models import Case, CaseResult


class RobinLogsSource:
    """Lee casos pendientes de RobinLogs y escribe el veredicto de vuelta.

    Requiere el extra ``robinlogs`` y las variables ``RUVIC_ROBINLOGS_*``.
    """

    def __init__(self, *, run_id: str | None = None, component: str | None = None,
                 start_date: str | None = None, end_date: str | None = None, client=None) -> None:
        if client is None:
            from ruvic_robinlogs_connector import RobinLogsClient

            client = RobinLogsClient()
        self.client = client
        self.filters = dict(run_id=run_id, component=component, start_date=start_date, end_date=end_date)

    def pending(self) -> list[Case]:
        raw = self.client.evaluation_cases(pending_only=True, **self.filters)
        return [Case(r) for r in raw]

    def submit(self, result: CaseResult, evaluator_id: str) -> None:
        self.client.submit_verdict(
            result.case.data, score=result.score, passed=bool(result.passed),
            evaluator=evaluator_id, reasoning=result.reasoning,
            scores=result.scores_map,
        )


class JsonlSource:
    """Fuente offline: un caso por línea (JSON con el ``data``). Veredictos a otro .jsonl."""

    def __init__(self, path_in: str | Path, path_out: str | Path) -> None:
        self.path_in, self.path_out = Path(path_in), Path(path_out)

    def pending(self) -> list[Case]:
        cases = []
        for line in self.path_in.read_text(encoding="utf-8").splitlines():
            if line.strip():
                data = json.loads(line)
                if not data.get("evaluator"):
                    cases.append(Case(data))
        return cases

    def submit(self, result: CaseResult, evaluator_id: str) -> None:
        row = {**result.case.data, "score": result.score, "passed": result.passed,
               "evaluator": evaluator_id, "reasoning": result.reasoning,
               "scores": result.scores_map}
        with self.path_out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
