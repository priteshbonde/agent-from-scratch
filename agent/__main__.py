"""Command line.

    python -m agent "How many .md files are in docs?"
    python -m agent --context trim --cache "Follow the chain from incidents/INC-2017.md ..."
    python -m agent --memory "Remember: my team calls INC-2039 the Big Outage."
    python -m agent --memory "How long was the Big Outage?"      # a new session, same diary
    python -m agent --team "Across all 40 incidents, which service had the most downtime?"
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from agent.context import ContextPolicy
from agent.llm import AnthropicLLM
from agent.log import RunLogger
from agent.loop import run_agent
from agent.memory import DEFAULT_PATH, MemoryStore, build_memory_preamble, with_memory
from agent.team import ORCHESTRATOR_PROMPT, Team
from agent.tools import TOOLS, run_tool


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m agent")
    ap.add_argument("task", nargs="+")
    ap.add_argument("--context", default="none", choices=["none", "trim", "summarize"])
    ap.add_argument("--cache", action="store_true", help="turn on prompt caching")
    ap.add_argument("--memory", action="store_true", help=f"long-term memory in {DEFAULT_PATH}")
    ap.add_argument("--team", action="store_true", help="orchestrator + workers (Week 4)")
    args = ap.parse_args()
    load_dotenv()

    task = " ".join(args.task)
    tools, runner = TOOLS, run_tool
    if args.memory:
        store = MemoryStore()
        tools, runner = with_memory(store, TOOLS, run_tool)
        task = build_memory_preamble(task, store)
    logger = RunLogger(task)
    llm = AnthropicLLM(cache=args.cache)
    team, kw = None, {}
    if args.team:
        team = Team(llm, tools, runner)
        tools, runner = team.tools_and_runner()
        kw["system"] = ORCHESTRATOR_PROMPT
    result = run_agent(task, llm, tools=tools, run_tool=runner, logger=logger,
                       context=ContextPolicy(args.context, llm=llm, logger=logger), **kw)
    if team:
        print(f"[{len(team.workers)} workers · {team.input_tokens} in / {team.output_tokens} out tokens]",
              file=sys.stderr)
    print(result.answer)
    print(
        f"\n[{result.steps} model calls · {result.input_tokens} in "
        f"(+{result.cache_read_tokens} cache read, +{result.cache_write_tokens} cache write) / "
        f"{result.output_tokens} out · peak {result.peak_context_tokens} · log: {logger.path}]",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
