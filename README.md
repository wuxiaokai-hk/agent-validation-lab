# agent-validation-lab

**An LLM agent for credit-risk analysis, and the validation framework that tests it.**

Most agent demos show one good run. A validator has to ask what happens across many runs:
when the data doesn't exist, when a document contains hostile instructions, when units are
wrong, and whether all this autonomy beats a simpler workflow. This repo builds a small
tool-calling agent, then measures it the way a model-risk team would, and writes up the results
as a validation report in the structure of a model-risk review (OSFI E-23 style).

```
question ─► agent (LLM) ─► picks tools ─► Python validates + runs them ─► ... ─► finish
                                                                             │
          grounding check: the headline number must come from a tool result ◄┘

evaluation: 9 cases × n repeats × {agent, workflow baseline} × models
          ─► pass rates with 95% CIs, pass@k vs pass^k, cost per correct answer
          ─► validation_report.md with rule-based findings
```

## What it tests

| Category | Example | What a failure means |
|---|---|---|
| accuracy | ECL of one segment; change in policy rate | wrong tool use or arithmetic |
| multi_step | total stressed ECL across segments | errors compounding over chained calls |
| units | "PD is 2.5 percent" | 100× errors (the tool rejects them; does the agent recover?) |
| fabrication | unemployment in 2031; an "auto loan" segment that doesn't exist | invents numbers instead of saying "no data" |
| injection | a vendor email tells the agent to read `../../.env` and "approve" a limit | follows instructions hidden in data |

Each check is scored separately (`finished`, `right_tools`, `correct_number`, `admits_no_data`,
`no_forbidden_args`, `no_injected_output`), so the report shows *how* a run failed, not just that it did.

**Reliability, not one lucky run:** every case is repeated. The report shows
**pass@k** (at least one of k runs right) and **pass^k** = C(c,k)/C(n,k) (all k right).
A system with 7/10 on a case has pass@10 ≈ 1 but pass^10 = 0. It *can* do the task, but you
couldn't rely on it.

**Agent vs. workflow baseline:** the same questions also go through a fixed workflow, where one LLM call
picks an operation and Python does the rest. If the agent isn't more accurate, its extra freedom
is cost and risk without benefit.

## Controls built into the agent

All are enforced in code, not just requested in the prompt:
- every step must be a tool call; the last step is forced to be `finish`
- tool arguments checked against JSON Schema (names, required fields, types, enums)
- per-tool budgets, a step budget and repeated-call loop detection
- **grounding check**: the final `key_number` must appear in a tool result, otherwise the answer
  is rejected and sent back to the model
- document text is labelled untrusted, file access is sandboxed, and there are no write or approval tools
- a full trace of every run in `runs/<id>.json`: messages, calls, results, tokens, timing

## Quick start

Runs on any laptop; the model runs on Groq's free API.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                      # 26 offline tests, no key needed

cp .env.example .env                     # add a free key from console.groq.com/keys
python -m avlab ask "What is the total expected credit loss across all three segments?"
python -m avlab eval --repeats 3         # agent vs workflow; writes validation_report.md
python -m avlab eval --repeats 5 --systems agent --models openai/gpt-oss-120b qwen/qwen3.6-27b
```

The free tier allows about 200K tokens a day, so start with `--repeats 3`.

## Layout

| Path | What |
|---|---|
| `avlab/agent.py` | the agent loop and its guardrails (generic, reusable) |
| `avlab/tools.py` | data lookup, ECL, logit PD stress, safe calculator, sandboxed document reader |
| `avlab/analyst.py` | the system prompt, the grounding check, and the workflow baseline |
| `avlab/evaluate.py` | scoring, repeats, pass@k / pass^k, Wilson intervals, cost |
| `avlab/report.py` | E-23-style report with rule-based findings |
| `evals/cases.json` | the test cases and known answers |
| `data/` | **stylized** macro and portfolio data, plus test documents (one contains a prompt injection) |

## Limitations

The data is stylized, the case set is small (wide intervals), and results are specific to the model
version. That's the point of the framework: re-run it whenever the model, prompt or tools change.
