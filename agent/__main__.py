"""Command line.

    python -m agent "How many .md files are in docs?"
    python -m agent --context trim --cache "Follow the chain from incidents/INC-2017.md ..."
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from agent.context import ContextPolicy
from agent.llm import AnthropicLLM
from agent.log import RunLogger
from agent.loop import run_agent


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m agent")
    ap.add_argument("task", nargs="+")
    ap.add_argument("--context", default="none", choices=["none", "trim", "summarize"])
    ap.add_argument("--cache", action="store_true", help="turn on prompt caching")
    args = ap.parse_args()
    load_dotenv()

    task = " ".join(args.task)
    logger = RunLogger(task)
    llm = AnthropicLLM(cache=args.cache)
    result = run_agent(task, llm, logger=logger, context=ContextPolicy(args.context, llm=llm, logger=logger))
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
