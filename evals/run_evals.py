"""Tiny eval: run every task in evals/tasks.jsonl against the REAL model and score it.

    python -m evals.run_evals                          # all tasks, Week 1 behaviour
    python -m evals.run_evals --only 3                 # just task 3
    python -m evals.run_evals --tag long               # only tasks tagged "long"
    python -m evals.run_evals --tag long --context trim
    python -m evals.run_evals --tag long --context summarize
    python -m evals.run_evals --tag long --cache       # Step 4: prompt caching on

Costs a few cents with Haiku. Grader is deliberately crude:
pass = the expected string appears in the answer (case-insensitive).
Week 5 replaces this with proper graders.

Week 2 numbers to compare between runs:
  context  = every input token the model read (uncached + cache read + cache write)
  billed   = input priced as uncached: cache writes cost 1.25x, cache reads 0.1x
  peak     = the biggest single call, i.e. how full the notebook got
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from agent.context import ContextPolicy
from agent.llm import AnthropicLLM
from agent.log import RunLogger
from agent.loop import run_agent

HERE = Path(__file__).resolve().parent
CACHE_WRITE_PRICE = 1.25   # x base input price, 5-minute cache
CACHE_READ_PRICE = 0.10    # x base input price (Haiku 5.5)


def grade(answer: str, expected: str) -> bool:
    return expected.lower() in answer.lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, help="run a single task id")
    ap.add_argument("--tag", help="run only tasks with this tag, e.g. long")
    ap.add_argument("--context", default="none", choices=["none", "trim", "summarize"])
    ap.add_argument("--cache", action="store_true", help="turn on prompt caching (Week 2 Step 4)")
    args = ap.parse_args()
    load_dotenv()

    tasks = [json.loads(line) for line in (HERE / "tasks.jsonl").read_text().splitlines() if line.strip()]
    if args.only:
        tasks = [t for t in tasks if t["id"] == args.only]
    if args.tag:
        tasks = [t for t in tasks if args.tag in t.get("tags", [])]

    llm = AnthropicLLM(cache=args.cache)
    rows = []
    for t in tasks:
        logger = RunLogger(t["task"])
        try:
            policy = ContextPolicy(args.context, llm=llm, logger=logger)
            r = run_agent(t["task"], llm, logger=logger, context=policy)
            ok = grade(r.answer, t["expected"])
            context = r.input_tokens + r.cache_read_tokens + r.cache_write_tokens
            billed = round(r.input_tokens + CACHE_WRITE_PRICE * r.cache_write_tokens
                           + CACHE_READ_PRICE * r.cache_read_tokens)
            row = {"id": t["id"], "pass": ok, "steps": r.steps,
                   "context": context, "billed": billed, "output": r.output_tokens,
                   "peak": r.peak_context_tokens,
                   "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens,
                   "answer": r.answer}
        except Exception as e:  # a crash is a fail, not a stop
            row = {"id": t["id"], "pass": False, "steps": None, "context": None, "billed": None,
                   "output": None, "peak": None, "answer": f"CRASH {type(e).__name__}: {e}"}
        row["log"] = str(logger.path)
        rows.append(row)
        mark = "PASS" if row["pass"] else "FAIL"
        print(f"[{mark}] #{t['id']:>2} steps={row['steps']} context={row['context']} "
              f"billed={row['billed']} peak={row['peak']}  {t['task'][:50]}")
        if not row["pass"]:
            print(f"        expected '{t['expected']}' in: {row['answer'][:160]!r}")

    score = sum(r["pass"] for r in rows)
    done = [r for r in rows if r["steps"] is not None]
    label = f"context={args.context} cache={'on' if args.cache else 'off'}"
    print(f"\nScore: {score}/{len(rows)}  model={llm.model}  {label}")
    if done:
        n = len(done)
        print(f"Avg per task: steps={sum(r['steps'] for r in done) / n:.1f}  "
              f"context={sum(r['context'] for r in done) // n:,}  "
              f"billed={sum(r['billed'] for r in done) // n:,}  "
              f"output={sum(r['output'] for r in done) // n:,}  "
              f"peak={sum(r['peak'] for r in done) // n:,}")

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out_dir / f"{stamp}.json").write_text(json.dumps(
        {"model": llm.model, "context": args.context, "cache": args.cache,
         "score": score, "total": len(rows), "rows": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
