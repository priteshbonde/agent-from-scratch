"""Tiny eval: run every task in evals/tasks.jsonl against the REAL model and score it.

    python -m evals.run_evals                          # all tasks, Week 1 behaviour
    python -m evals.run_evals --only 3                 # just task 3
    python -m evals.run_evals --tag long               # only tasks tagged "long"
    python -m evals.run_evals --tag long --context trim
    python -m evals.run_evals --tag long --context summarize
    python -m evals.run_evals --tag long --cache       # Step 4: prompt caching on
    python -m evals.run_evals --tag memory             # Week 3: no memory (session 2 alone)
    python -m evals.run_evals --tag memory --memory    # Week 3: session 1 (setup) then session 2
    python -m evals.run_evals --tag team               # Week 4: one agent reads all 40 files
    python -m evals.run_evals --tag team --team        # Week 4: an orchestrator + workers
    python -m evals.run_evals --tag big                # Week 4: one agent, 200 files (~400k tokens)
    python -m evals.run_evals --tag big --team         # Week 4: the same with a team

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
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from agent.context import ContextPolicy
from agent.llm import AnthropicLLM
from agent.log import RunLogger
from agent.loop import run_agent
from agent.memory import MemoryStore, build_memory_preamble, with_memory
from agent.team import ORCHESTRATOR_PROMPT, Team
from agent.tools import TOOLS, run_tool

HERE = Path(__file__).resolve().parent
CACHE_WRITE_PRICE = 1.25   # x base input price, 5-minute cache
CACHE_READ_PRICE = 0.10    # x base input price (Haiku 5.5)


def grade(answer: str, expected) -> bool:
    """expected is a string, or a list of strings that must ALL appear.

    Thousands separators are dropped first: "2,465 minutes" is the same answer
    as "2465". (Week 4 big run: the team answered "2,465" and was marked wrong.)
    """
    wanted = expected if isinstance(expected, list) else [expected]
    answer = re.sub(r"(?<=\d),(?=\d{3}\b)", "", answer)
    return all(w.lower() in answer.lower() for w in wanted)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, help="run a single task id")
    ap.add_argument("--tag", help="run only tasks with this tag, e.g. long")
    ap.add_argument("--context", default="none", choices=["none", "trim", "summarize"])
    ap.add_argument("--cache", action="store_true", help="turn on prompt caching (Week 2 Step 4)")
    ap.add_argument("--memory", action="store_true",
                    help="Week 3: give each task a fresh memory store; tasks with a 'setup' run it first")
    ap.add_argument("--team", action="store_true",
                    help="Week 4: the agent becomes an orchestrator that can delegate to workers")
    args = ap.parse_args()
    load_dotenv()

    tasks = [json.loads(line) for line in (HERE / "tasks.jsonl").read_text().splitlines() if line.strip()]
    if args.only:
        tasks = [t for t in tasks if t["id"] == args.only]
    if args.tag:
        tasks = [t for t in tasks if args.tag in t.get("tags", [])]

    llm = AnthropicLLM(cache=args.cache)
    mem_dir = Path(tempfile.mkdtemp(prefix="evals-memory-"))
    rows = []
    for t in tasks:
        logger = RunLogger(t["task"])
        try:
            tools, runner, task_text = TOOLS, run_tool, t["task"]
            if args.memory:
                # A fresh diary per task, so tasks can't help each other.
                store = MemoryStore(mem_dir / f"task-{t['id']}.jsonl")
                tools, runner = with_memory(store, TOOLS, run_tool)
                for fact in t.get("memories", []):
                    # Planted straight into the diary, like an old entry that has gone stale.
                    # (Asking the agent to save it doesn't work: it checks the file and refuses.)
                    store.add(fact, source="user")
                if t.get("memories"):
                    print(f"        seeded #{t['id']}: {t['memories']}")
                if t.get("setup"):
                    # Session 1: not graded, only fills the diary.
                    setup_log = RunLogger(t["setup"])
                    s1 = run_agent(t["setup"], llm, tools=tools, run_tool=runner, logger=setup_log,
                                   context=ContextPolicy(args.context, llm=llm, logger=setup_log))
                    print(f"        setup #{t['id']}: steps={s1.steps} memories={len(store.all())} "
                          f"saved={[m.text for m in store.all()]}")
                # Session 2: a brand-new agent; only the diary carries over.
                task_text = build_memory_preamble(t["task"], store)
            system, team = None, None
            if args.team:
                team = Team(llm, tools, runner)
                tools, runner = team.tools_and_runner()
                system = ORCHESTRATOR_PROMPT
            policy = ContextPolicy(args.context, llm=llm, logger=logger)
            t0 = time.monotonic()
            kw = {"system": system} if system else {}
            r = run_agent(task_text, llm, tools=tools, run_tool=runner, logger=logger, context=policy, **kw)
            seconds = round(time.monotonic() - t0, 1)
            ok = grade(r.answer, t["expected"])
            # Workers' tokens count too, or multi-agent looks cheaper than it is.
            team_in = team.input_tokens if team else 0
            team_out = team.output_tokens if team else 0
            context = r.input_tokens + r.cache_read_tokens + r.cache_write_tokens + team_in
            billed = round(r.input_tokens + CACHE_WRITE_PRICE * r.cache_write_tokens
                           + CACHE_READ_PRICE * r.cache_read_tokens + team_in)
            row = {"id": t["id"], "pass": ok, "steps": r.steps,
                   "context": context, "billed": billed, "output": r.output_tokens + team_out,
                   "peak": r.peak_context_tokens, "seconds": seconds,
                   "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens,
                   "workers": len(team.workers) if team else 0,
                   "workers_failed": sum(not w.ok for w in team.workers) if team else 0,
                   "answer": r.answer}
        except Exception as e:  # a crash is a fail, not a stop
            row = {"id": t["id"], "pass": False, "steps": None, "context": None, "billed": None,
                   "output": None, "peak": None, "seconds": None, "workers": None,
                   "answer": f"CRASH {type(e).__name__}: {e}"}
        row["log"] = str(logger.path)
        rows.append(row)
        mark = "PASS" if row["pass"] else "FAIL"
        extra = f" workers={row['workers']}" if args.team else ""
        print(f"[{mark}] #{t['id']:>2} steps={row['steps']} context={row['context']} "
              f"billed={row['billed']} peak={row['peak']} time={row['seconds']}s{extra}  {t['task'][:45]}")
        if not row["pass"]:
            print(f"        expected '{t['expected']}' in: {row['answer'][:160]!r}")

    score = sum(r["pass"] for r in rows)
    done = [r for r in rows if r["steps"] is not None]
    label = (f"context={args.context} cache={'on' if args.cache else 'off'} "
             f"memory={'on' if args.memory else 'off'} team={'on' if args.team else 'off'}")
    print(f"\nScore: {score}/{len(rows)}  model={llm.model}  {label}")
    if done:
        n = len(done)
        print(f"Avg per task: steps={sum(r['steps'] for r in done) / n:.1f}  "
              f"context={sum(r['context'] for r in done) // n:,}  "
              f"billed={sum(r['billed'] for r in done) // n:,}  "
              f"output={sum(r['output'] for r in done) // n:,}  "
              f"peak={sum(r['peak'] for r in done) // n:,}  "
              f"time={sum(r['seconds'] for r in done) / n:.1f}s"
              + (f"  workers={sum(r['workers'] for r in done) / n:.1f}" if args.team else ""))

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out_dir / f"{stamp}.json").write_text(json.dumps(
        {"model": llm.model, "context": args.context, "cache": args.cache, "memory": args.memory, "team": args.team,
         "score": score, "total": len(rows), "rows": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
