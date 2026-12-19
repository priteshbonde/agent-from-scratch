"""Multi-agent: an orchestrator that hands work to workers. THE file of Week 4.

Picture it: one kid reading 40 incident reports keeps every page on the desk.
By report 30 the desk is buried, and adding up 40 numbers from a messy desk
goes wrong. A teacher with 4 helpers hands each helper 10 reports. Each helper
has a clean desk and comes back with a short sticky note. The teacher only ever
reads 4 sticky notes.

    orchestrator ──delegate("read INC-2001..2010, return service + downtime per file")──▶ worker 1 ┐
                 ──delegate("read INC-2011..2020, ...")──────────────────────────────▶ worker 2 │ at the
                 ──delegate(...)─────────────────────────────────────────────────────▶ worker 3 │ same time
                 ──delegate(...)─────────────────────────────────────────────────────▶ worker 4 ┘
                 ◀── 4 short answers ── adds them up ──▶ final answer

A worker is just run_agent again: a fresh chat, the file tools, its own system
prompt. That's the whole trick. The questions this week answers with numbers:
is the team more ACCURATE, FASTER, and how much MORE does it cost?

Tests: tests/test_team.py. Run `pytest -q tests/test_team.py`.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from agent.log import RunLogger
from agent.loop import TooManySteps, run_agent
from agent.tools import ToolError, truncate

WORKER_MAX_STEPS = 15
WORKER_ANSWER_CHARS = 2000      # a worker's answer is a sticky note, not a report


# --- Step 3: the two prompts ---------------------------------------------------
#
# The model never sees your Python, only these words (Week 1 lesson). Good
# orchestrator prompts say, in plain words:
#   - when to delegate at all (small jobs: just do them yourself)
#   - how to split: by independent chunks that don't overlap, a sensible number of workers
#   - what each worker's task must contain: the exact files or scope, the goal,
#     and the EXACT format of the answer to send back (a worker has none of your context)
#   - to put all delegate calls in ONE turn, so they run at the same time
#   - to check and combine the answers, and redo a chunk if a worker failed
# Good worker prompts say: you are one helper; do only your chunk; read every
# file you were given; answer in the requested format, short, no essay.

ORCHESTRATOR_PROMPT = ""   # TODO Week 4 Step 3
WORKER_PROMPT = ""         # TODO Week 4 Step 3


# --- the delegate tool (given) ---------------------------------------------------

DELEGATE_TOOL: dict[str, Any] = {
    "name": "delegate",
    "description": (
        "Hand one self-contained job to a worker agent and get its answer back. The worker starts "
        "with an empty memory: it sees ONLY the task text you write, plus the same file tools you have. "
        "So say exactly which files or scope to cover, what to find, and the exact format to answer in. "
        f"Workers can't delegate. Answers longer than {WORKER_ANSWER_CHARS} characters are cut. "
        "Several delegate calls in the same turn run at the same time."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"task": {"type": "string", "description": "The complete instructions for the worker."}},
        "required": ["task"],
    },
}


@dataclass
class WorkerRecord:
    task: str
    ok: bool
    steps: int
    input_tokens: int
    output_tokens: int
    seconds: float


class Team:
    """Runs workers for the orchestrator and keeps the books on what they cost."""

    def __init__(self, llm, tools: list[dict], run_tool: Callable[[str, dict], str], new_logger=RunLogger):
        self.llm = llm
        self.worker_tools = [t for t in tools if t["name"] != "delegate"]   # no grandchildren
        self.worker_run_tool = run_tool
        self.new_logger = new_logger            # tests pass a fake; real runs log to runs/
        self.workers: list[WorkerRecord] = []
        self._lock = threading.Lock()           # several workers finish at the same time

    # --- Step 1 ----------------------------------------------------------------

    def delegate(self, task: str) -> str:
        """Run one worker on `task` and return its answer. TODO Week 4 Step 1.

        Rules (tests/test_team.py checks each one):
          - Empty or whitespace-only task: raise ToolError.
          - Run a fresh worker:
                run_agent(task, self.llm, tools=self.worker_tools, run_tool=self.worker_run_tool,
                          logger=self.new_logger(f"[worker] {task}"),
                          max_steps=WORKER_MAX_STEPS, system=WORKER_PROMPT)
            Time it with time.monotonic().
          - Worker finished: record a WorkerRecord(ok=True, its steps and tokens, seconds)
            and return truncate(answer, WORKER_ANSWER_CHARS).
          - Worker raised TooManySteps: record WorkerRecord(ok=False, steps=WORKER_MAX_STEPS,
            tokens 0, seconds) and raise ToolError saying the worker gave up, so the
            orchestrator sees an error result and can retry or split the job.
          - Append records inside `with self._lock:`. Workers run in parallel threads
            (Step 2), and two threads changing one list at once is how bugs hide.

        Why record tokens here: the orchestrator's own token count doesn't include
        its workers. Leave them out and multi-agent looks cheap. It isn't.
        """
        raise NotImplementedError("Week 4 Step 1: write Team.delegate")

    # --- given ------------------------------------------------------------------

    @property
    def input_tokens(self) -> int:
        return sum(w.input_tokens for w in self.workers)

    @property
    def output_tokens(self) -> int:
        return sum(w.output_tokens for w in self.workers)

    def tools_and_runner(self) -> tuple[list[dict], Callable[[str, dict], str]]:
        """The orchestrator's tools: the workers' tools plus delegate."""
        def run(name: str, args: dict) -> str:
            if name == "delegate":
                return self.delegate(**args)
            return self.worker_run_tool(name, args)
        return self.worker_tools + [DELEGATE_TOOL], run
