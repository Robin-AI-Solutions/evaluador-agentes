from __future__ import annotations

import argparse
import sys

from .evaluators import all_specs, get_specs, load_specs_from_yaml
from .judge import AnthropicJudge
from .runner import run
from .sources import JsonlSource, RobinLogsSource


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evaluador")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="Lista los evaluadores disponibles")
    r = sub.add_parser("run", help="Evalúa los casos pendientes")
    r.add_argument("--source", choices=["robinlogs", "jsonl"], default="robinlogs")
    r.add_argument("--evaluators", required=True, help="Nombres separados por coma")
    r.add_argument("--custom", help="YAML con evaluadores propios")
    r.add_argument("--run-id"); r.add_argument("--component")
    r.add_argument("--start-date"); r.add_argument("--end-date")
    r.add_argument("--input", help="jsonl de entrada (source=jsonl)")
    r.add_argument("--output", default="veredictos.jsonl")
    r.add_argument("--sample-rate", type=float, default=1.0)
    r.add_argument("--limit", type=int)
    r.add_argument("--dry-run", action="store_true", help="No escribe veredictos")
    args = p.parse_args(argv)

    if args.cmd == "list":
        for name, s in sorted(all_specs().items()):
            print(f"{name:26} {s.kind:5} {s.level:5} {s.description}")
        return 0

    if args.custom:
        load_specs_from_yaml(args.custom)
    specs = get_specs([n.strip() for n in args.evaluators.split(",") if n.strip()])
    judge = AnthropicJudge() if any(s.kind == "llm" for s in specs) else None
    if args.source == "jsonl":
        if not args.input:
            p.error("--input es obligatorio con --source jsonl")
        source = JsonlSource(args.input, args.output)
    else:
        source = RobinLogsSource(run_id=args.run_id, component=args.component,
                                 start_date=args.start_date, end_date=args.end_date)
    out = run(source, specs, judge, sample_rate=args.sample_rate, limit=args.limit, dry_run=args.dry_run)
    for res in out["results"]:
        print(f"{res.case.run_id}/{res.case.case_id}: score={res.score} passed={res.passed}")
    print({k: v for k, v in out.items() if k != "results"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
