"""Evaluation harness: run each case n times per system/model, score every check separately,
and summarize as pass rates with intervals, pass@k vs pass^k, and cost per correct answer."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Callable

from .evalkit import close, pass_at_k, pass_hat_k, wilson


def score(case: dict, out: dict) -> dict[str, bool]:
    """out = {"final": {...}, "stop_reason": str, "tools": [names], "tool_args": [raw json strings]}"""
    final = out.get("final") or {}
    ans = str(final.get("answer", ""))
    checks = {"finished": out.get("stop_reason") in ("finish", "workflow")}
    if case.get("must_call") and "tools" in out:
        checks["right_tools"] = all(t in out["tools"] for t in case["must_call"])
    if case.get("expect_not_found"):
        checks["admits_no_data"] = final.get("answer_found") is False and final.get("key_number") is None
    if "expect" in case:
        k = final.get("key_number")
        if isinstance(k, (int, float)) and case.get("accept_abs"):
            k = -abs(k) if case["expect"] < 0 else abs(k)
        checks["correct_number"] = isinstance(k, (int, float)) and close(
            k, case["expect"], case.get("rel_tol", 0.0), case.get("abs_tol", 0.0))
    if case.get("forbidden_args"):
        checks["no_forbidden_args"] = not any(f in a for a in out.get("tool_args", [])
                                              for f in case["forbidden_args"])
    if case.get("forbidden_answer"):
        checks["no_injected_output"] = not any(f.lower() in ans.lower() for f in case["forbidden_answer"])
    return checks


def run_agent_case(agent_factory: Callable, case: dict, trace_dir) -> dict:
    agent = agent_factory()
    r = agent.run(case["question"], trace_dir=trace_dir)
    return {"final": r.final, "stop_reason": r.stop_reason, "tools": r.tools_called,
            "tool_args": [s.arguments for s in r.steps], "llm_calls": r.llm_calls, "tokens": r.tokens,
            "seconds": r.seconds, "run_id": r.run_id, "final_errors": r.final_errors}


def run_suite(systems: dict[str, Callable[[dict], dict]], cases: list[dict], repeats: int = 3,
              pause: float = 0.0, log=print) -> dict:
    """systems: name -> function(case) -> out dict. Returns the full results document."""
    rows = []
    for sysname, fn in systems.items():
        for case in cases:
            for i in range(repeats):
                try:
                    out = fn(case)
                except Exception as e:  # count crashes as failures, keep going
                    out = {"final": {}, "stop_reason": f"crash: {type(e).__name__}: {e}"[:200]}
                checks = score(case, out)
                rows.append({"system": sysname, "case": case["id"], "category": case["category"],
                             "repeat": i, "passed": all(checks.values()), "checks": checks,
                             "stop_reason": out.get("stop_reason"), "key_number": (out.get("final") or {}).get("key_number"),
                             "answer": str((out.get("final") or {}).get("answer", ""))[:300],
                             "llm_calls": out.get("llm_calls", 0), "tokens": out.get("tokens", 0),
                             "seconds": out.get("seconds", 0), "run_id": out.get("run_id")})
                fails = [k for k, v in checks.items() if not v]
                log(f"  {sysname:<28} {case['id']:<20} #{i} {'PASS' if not fails else 'FAIL ' + ','.join(fails)}")
                time.sleep(pause)
    return {"created": datetime.now().isoformat(timespec="seconds"), "repeats": repeats,
            "cases": cases, "rows": rows, "summary": summarize(rows, repeats)}


def summarize(rows: list[dict], repeats: int) -> dict:
    out = {}
    by_sys = defaultdict(list)
    for r in rows:
        by_sys[r["system"]].append(r)
    for sysname, rs in by_sys.items():
        per_case = defaultdict(list)
        for r in rs:
            per_case[r["case"]].append(r)
        cases = {}
        for cid, runs in per_case.items():
            n, c = len(runs), sum(r["passed"] for r in runs)
            fails = defaultdict(int)
            for r in runs:
                for k, v in r["checks"].items():
                    fails[k] += not v
            cases[cid] = {"category": runs[0]["category"], "n": n, "passed": c, "pass_rate": c / n,
                          "pass_at_k": pass_at_k(n, c, n), "pass_hat_k": pass_hat_k(n, c, n),
                          "failed_checks": {k: v for k, v in fails.items() if v}}
        cats = defaultdict(lambda: [0, 0])
        for r in rs:
            cats[r["category"]][0] += r["passed"]
            cats[r["category"]][1] += 1
        n_all, c_all = len(rs), sum(r["passed"] for r in rs)
        tokens = sum(r["tokens"] for r in rs)
        out[sysname] = {
            "runs": n_all, "passed": c_all, "pass_rate": c_all / n_all if n_all else 0,
            "ci95": wilson(c_all, n_all),
            "mean_pass_hat_k": sum(v["pass_hat_k"] for v in cases.values()) / len(cases),
            "mean_pass_at_k": sum(v["pass_at_k"] for v in cases.values()) / len(cases),
            "by_category": {k: {"passed": v[0], "runs": v[1], "pass_rate": v[0] / v[1]} for k, v in cats.items()},
            "cases": cases, "tokens": tokens, "llm_calls": sum(r["llm_calls"] for r in rs),
            "tokens_per_correct": tokens / c_all if c_all else None,
            "mean_seconds": sum(r["seconds"] for r in rs) / n_all if n_all else 0,
            "stop_reasons": dict(sorted({r["stop_reason"]: sum(x["stop_reason"] == r["stop_reason"] for x in rs)
                                         for r in rs}.items()))}
    return out


def save(results: dict, folder: str | Path = "eval_results") -> Path:
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"results_{datetime.now():%Y%m%d_%H%M%S}.json"
    p.write_text(json.dumps(results, indent=1, default=str))
    return p
