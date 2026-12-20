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
from collections import Counter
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

ORCHESTRATOR_PROMPT = (
    "You lead a small team. You can work yourself with the file tools, or hand self-contained "
    "jobs to worker agents with the delegate tool. Never guess file contents.\n\n"
    "When to delegate: only when a job has many independent parts, such as reading many files. "
    "For a question about one or two files, use the file tools yourself.\n\n"
    "How to delegate:\n"
    "- First look at what exists (list_dir). Then split the work into chunks that don't overlap: "
    "about 8 to 12 files per worker, at most 10 workers. With more files than that, give each "
    "worker a bigger chunk instead of hiring more workers.\n"
    "- Make every delegate call in ONE turn, so the workers run at the same time.\n"
    "- A worker knows nothing except your task text. In each task, name the exact files (a list, "
    "or an exact range such as 'incidents/INC-2001.md to incidents/INC-2010.md'), say what to "
    "extract, and give the exact answer format, for example one line per file: "
    "'INC-2001 | service | severity | downtime minutes | resolved by'. Ask only for the fields the "
    "question needs, so answers stay short.\n"
    "- Ask for raw facts per file, not conclusions: one line per file, fields separated by ' | ', "
    "and the file's ID always first.\n\n"
    "After the workers answer:\n"
    "- Never count or add up worker lines in your head. Call the tally tool: it counts or sums "
    "every worker line exactly, and tells you how many unique IDs it saw.\n"
    "- If tally saw fewer IDs than files you assigned, delegate only the missing files again, "
    "then tally again.\n"
    "- Reply with the answer directly and briefly, using tally's numbers."
)

WORKER_PROMPT = (
    "You are one worker on a team. A lead gave you one job and sees only your final reply.\n"
    "- Do only that job. Read every file it lists; never guess file contents.\n"
    "- Read several files in one turn, so they load at the same time.\n"
    "- Reply in exactly the format the job asks for, one line per item, with no introduction "
    "or commentary.\n"
    "- If a file is missing or unreadable, say so on its line instead of leaving it out."
)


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


# --- the tally tool (Week 4 big experiment) -------------------------------------
#
# Picture it: 10 helpers each hand the teacher a sticky note with 20 lines. The
# helpers were perfect (200/200 lines right), but the teacher counted 200 lines
# in her head, lost Jonas Berg completely, and then said she had double-checked.
# A language model is a word machine, not a calculator. So the teacher gets a
# calculator: tally reads every worker line itself and counts or sums in Python.
#
# The model doesn't even re-type the lines (200 lines would eat its output
# budget). It only says WHICH column to group by and WHICH column to add up.

TALLY_TOOL: dict[str, Any] = {
    "name": "tally",
    "description": (
        "Count or add up the facts your workers sent back, exactly, with code. Use it instead of "
        "counting in your head. It reads every line of every worker answer so far that looks like "
        "'ID | field | field ...' (fields separated by '|', the ID first; column 1 is the ID). "
        "Each ID counts once, even if two workers reported it. "
        "group_by: the column to group by, e.g. 2 for the second field. "
        "sum: optional column of numbers to add up per group; leave it out to count lines per group. "
        "It reports how many unique IDs it saw, so you can check that no file is missing."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "group_by": {"type": "integer", "description": "Column number to group by (1 = the ID)."},
            "sum": {"type": "integer", "description": "Optional column number of numbers to add up."},
        },
        "required": ["group_by"],
    },
}


def tally_lines(answers: list[str], group_by: int, sum_col: int | None = None) -> str:
    """Group worker lines by one column; count them, or add up another column.

    Rules (tests/test_team.py):
      - A row is a line with at least 2 '|'-separated fields. Other lines are skipped.
      - Column numbers start at 1. Column 1 is the ID; the first row seen for an ID wins.
      - Bold markers (**) and spaces around fields are ignored.
      - With sum: numbers may have thousands commas ("2,465"). A row whose sum field
        isn't a number is skipped and counted as a problem, never guessed.
      - Groups are listed biggest first; ties in alphabetical order.
      - ToolError if a column number is below 1, or if there are no rows at all.
    """
    if group_by < 1 or (sum_col is not None and sum_col < 1):
        raise ToolError("Column numbers start at 1 (column 1 is the ID).")
    rows: dict[str, list[str]] = {}
    for answer in answers:
        for line in answer.splitlines():
            fields = [f.replace("**", "").strip() for f in line.strip().strip("|").split("|")]
            if len(fields) < 2 or not fields[0]:
                continue
            rows.setdefault(fields[0], fields)          # the first report of an ID wins
    if not rows:
        raise ToolError("No worker lines like 'ID | field | ...' found. Delegate first.")

    totals: Counter[str] = Counter()
    problems = 0
    for fields in rows.values():
        needed = max(group_by, sum_col or 0)
        if len(fields) < needed:
            problems += 1
            continue
        key = fields[group_by - 1]
        if sum_col is None:
            totals[key] += 1
            continue
        raw = fields[sum_col - 1].replace(",", "")
        try:
            totals[key] += int(raw) if raw.lstrip("-").isdigit() else float(raw)
        except ValueError:
            problems += 1

    what = f"sum of column {sum_col}" if sum_col else "count"
    lines = [f"unique IDs: {len(rows)}   rows skipped (too few fields or not a number): {problems}",
             f"group by column {group_by}, {what}:"]
    for key, value in sorted(totals.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"{key}: {value}")
    return "\n".join(lines)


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
        self.answers: list[str] = []            # what the orchestrator saw from each worker; tally reads these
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
        if not task.strip():
            raise ToolError("Task text cannot be empty or whitespace only.")
        start = time.monotonic()
        try:
            result = run_agent(                      # run_agent returns an AgentResult, not a string
                task,
                self.llm,
                tools=self.worker_tools,
                run_tool=self.worker_run_tool,
                logger=self.new_logger(f"[worker] {task}"),
                max_steps=WORKER_MAX_STEPS,
                system=WORKER_PROMPT,
            )
            ok = True
            answer = result.answer                   # this worker's numbers come from ITS result,
            steps = result.steps                     # not from self.llm: the model is shared by
            input_tokens = result.input_tokens       # every worker and keeps no per-worker counts
            output_tokens = result.output_tokens
        except TooManySteps:
            ok = False
            steps = WORKER_MAX_STEPS
            input_tokens = 0
            output_tokens = 0
            answer = None
        seconds = time.monotonic() - start

        with self._lock:
            self.workers.append(WorkerRecord(task, ok, steps, input_tokens, output_tokens, seconds))

        if not ok:
            raise ToolError(f"Worker gave up after {WORKER_MAX_STEPS} steps.")
        answer = truncate(answer, WORKER_ANSWER_CHARS)
        with self._lock:
            self.answers.append(answer)
        return answer

    def tally(self, group_by: int, sum: int | None = None) -> str:   # noqa: A002 ("sum" is the tool's word)
        """The tally tool: count or sum over every worker answer so far."""
        with self._lock:
            answers = list(self.answers)
        return tally_lines(answers, group_by, sum)

    # --- given ------------------------------------------------------------------

    @property
    def input_tokens(self) -> int:
        return sum(w.input_tokens for w in self.workers)

    @property
    def output_tokens(self) -> int:
        return sum(w.output_tokens for w in self.workers)

    def tools_and_runner(self) -> tuple[list[dict], Callable[[str, dict], str]]:
        """The orchestrator's tools: the workers' tools plus tally and delegate."""
        def run(name: str, args: dict) -> str:
            if name == "delegate":
                return self.delegate(**args)
            if name == "tally":
                return self.tally(**args)
            return self.worker_run_tool(name, args)
        return self.worker_tools + [TALLY_TOOL, DELEGATE_TOOL], run
