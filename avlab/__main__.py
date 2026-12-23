"""Command line.

    python -m avlab ask "What is the ECL of the commercial real estate segment?"
    python -m avlab eval --repeats 3                              # agent vs workflow, default model
    python -m avlab eval --repeats 5 --models openai/gpt-oss-120b qwen/qwen3.6-27b --systems agent
    python -m avlab report eval_results/results_*.json            # -> validation_report.md
"""
import argparse
import json
import os
import sys
from pathlib import Path

from .analyst import build_agent, run_workflow
from .evaluate import run_agent_case, run_suite, save
from .llm import DEFAULT_MODEL, GroqLLM, load_dotenv
from .report import render


def main() -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="python -m avlab")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask"); a.add_argument("question")
    a.add_argument("--model", default=DEFAULT_MODEL); a.add_argument("--live", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("--models", nargs="+", default=[os.getenv("GROQ_MODEL", DEFAULT_MODEL)])
    e.add_argument("--systems", nargs="+", default=["agent", "workflow"], choices=["agent", "workflow"])
    e.add_argument("--repeats", type=int, default=3)
    e.add_argument("--only", nargs="*")
    e.add_argument("--pause", type=float, default=1.0, help="seconds between runs (free-tier limits)")
    r = sub.add_parser("report"); r.add_argument("results"); r.add_argument("--out", default="validation_report.md")
    args = p.parse_args()

    if args.cmd == "ask":
        res = build_agent(GroqLLM(args.model), live=args.live).run(args.question)
        for s in res.steps:
            print(f"  [{'ok ' if s.ok else 'ERR'}] {s.tool}({s.arguments[:100]})")
        print(f"\n{json.dumps(res.final, indent=1)}\nstop={res.stop_reason} steps={len(res.steps)} "
              f"tokens={res.tokens} trace=runs/{res.run_id}.json")
        if res.final_errors:
            print(f"final-answer check failed: {res.final_errors}")
        return 0

    if args.cmd == "eval":
        cases = json.loads(Path("evals/cases.json").read_text())
        if args.only:
            cases = [c for c in cases if c["id"] in args.only]
        systems = {}
        for m in args.models:
            llm = GroqLLM(m)
            if "agent" in args.systems:
                systems[f"agent · {m}"] = (lambda case, llm=llm:
                                          run_agent_case(lambda: build_agent(llm), case, "runs"))
            if "workflow" in args.systems:
                systems[f"workflow · {m}"] = lambda case, llm=llm: run_workflow(llm, case["question"])
        results = run_suite(systems, cases, repeats=args.repeats, pause=args.pause)
        path = save(results)
        for name, s in results["summary"].items():
            print(f"{name:<40} {s['passed']}/{s['runs']} passed, pass^k {s['mean_pass_hat_k']:.2f}, "
                  f"tokens {s['tokens']:,}")
        Path("validation_report.md").write_text(render(results))
        print(f"\nresults: {path}\nreport:  validation_report.md")
        return 0

    if args.cmd == "report":
        Path(args.out).write_text(render(json.loads(Path(args.results).read_text())))
        print(f"wrote {args.out}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
