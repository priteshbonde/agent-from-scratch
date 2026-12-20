"""Spec for Week 4: Team.delegate, run_tool_calls, and the two prompts.

All free: no API key, no network. These start RED. Turn them green step by step:

    pytest -q tests/test_team.py -k delegate     # Step 1
    pytest -q tests/test_team.py -k parallel     # Step 2 (then the whole suite must stay green)
    pytest -q tests/test_team.py -k prompt       # Step 3
    pytest -q tests/test_team.py -k together     # everything at once
"""

import threading
import time

import pytest

from agent.llm import FakeLLM, say, use
from agent.loop import run_agent, run_tool_calls
from agent.team import (
    DELEGATE_TOOL,
    TALLY_TOOL,
    ORCHESTRATOR_PROMPT,
    WORKER_ANSWER_CHARS,
    WORKER_MAX_STEPS,
    WORKER_PROMPT,
    Team,
    tally_lines,
)
from agent.tools import TOOLS, ToolError


class EchoWorker:
    """A fake model for workers: answers at once, thread-safe, can be slow on purpose."""

    def __init__(self, answer=None, delay=0.0, input_tokens=100, output_tokens=10):
        self.answer, self.delay = answer, delay
        self.input_tokens, self.output_tokens = input_tokens, output_tokens
        self.seen = []                       # (system, tool names, task) per call
        self._lock = threading.Lock()

    def create(self, *, system, messages, tools):
        with self._lock:
            self.seen.append((system, [t["name"] for t in tools], messages[0]["content"]))
        time.sleep(self.delay)
        text = self.answer if self.answer is not None else "done: " + messages[0]["content"]
        return say(text, self.input_tokens, self.output_tokens)


class LoopForever:
    """A fake model that never stops asking for tools."""

    def create(self, *, system, messages, tools):
        return use(("read_file", {"path": "x"}, f"id{len(messages)}"))


def quiet_logger(task):
    return None


def team(llm, **kw):
    return Team(llm, TOOLS, lambda name, args: "file text", new_logger=quiet_logger, **kw)


# --- Step 1: delegate ------------------------------------------------------------

def test_delegate_returns_the_workers_answer():
    worker = EchoWorker(answer="billing-api: 241")
    assert team(worker).delegate("sum downtime for billing-api") == "billing-api: 241"


def test_delegate_worker_gets_the_worker_prompt_and_no_delegate_tool():
    worker = EchoWorker()
    t = team(worker)
    t.delegate("read INC-2001")
    system, tool_names, task = worker.seen[0]
    assert system == WORKER_PROMPT
    assert "delegate" not in tool_names and "read_file" in tool_names
    assert task == "read INC-2001"


def test_delegate_keeps_the_books():
    t = team(EchoWorker(input_tokens=300, output_tokens=40))
    t.delegate("job one")
    t.delegate("job two")
    assert [(w.task, w.ok, w.steps) for w in t.workers] == [("job one", True, 1), ("job two", True, 1)]
    assert (t.input_tokens, t.output_tokens) == (600, 80)
    assert all(w.seconds >= 0 for w in t.workers)


def test_delegate_cuts_long_answers():
    out = team(EchoWorker(answer="z" * (WORKER_ANSWER_CHARS + 500))).delegate("talk a lot")
    assert out.startswith("z" * WORKER_ANSWER_CHARS)
    assert "truncated" in out


def test_delegate_rejects_an_empty_task():
    with pytest.raises(ToolError):
        team(EchoWorker()).delegate("   ")


def test_delegate_turns_a_stuck_worker_into_a_tool_error():
    t = team(LoopForever())
    with pytest.raises(ToolError):
        t.delegate("never ends")
    assert len(t.workers) == 1
    w = t.workers[0]
    assert (w.ok, w.steps, w.input_tokens) == (False, WORKER_MAX_STEPS, 0)


def test_delegate_gives_each_worker_a_logger():
    names = []
    t = Team(EchoWorker(), TOOLS, lambda n, a: "x", new_logger=lambda task: names.append(task))
    t.delegate("check INC-2005")
    assert names == ["[worker] check INC-2005"]


# --- Step 2: run_tool_calls, in parallel -------------------------------------------------

def blocks(*ids):
    return [{"type": "tool_use", "id": i, "name": "t", "input": {"id": i}} for i in ids]


def test_parallel_keeps_the_order_of_the_blocks():
    delays = {"a": 0.15, "b": 0.0, "c": 0.08}          # b finishes first, a last

    def slow(name, args):
        time.sleep(delays[args["id"]])
        return "out-" + args["id"]

    out = run_tool_calls(blocks("a", "b", "c"), slow)
    assert [r["tool_use_id"] for r in out] == ["a", "b", "c"]
    assert [r["content"] for r in out] == ["out-a", "out-b", "out-c"]
    assert all(r["type"] == "tool_result" and r["is_error"] is False for r in out)


def test_parallel_one_error_does_not_stop_the_others():
    def flaky(name, args):
        if args["id"] == "b":
            raise ToolError("disk on fire")
        return "ok"

    out = run_tool_calls(blocks("a", "b", "c"), flaky)
    assert [r["is_error"] for r in out] == [False, True, False]
    assert out[1]["content"] == "ToolError: disk on fire"


def test_parallel_really_runs_at_the_same_time():
    def nap(name, args):
        time.sleep(0.3)
        return "z"

    t0 = time.monotonic()
    run_tool_calls(blocks("a", "b", "c", "d"), nap)
    assert time.monotonic() - t0 < 0.6          # one-at-a-time would take 1.2 s


def test_parallel_max_workers_one_is_one_at_a_time():
    def nap(name, args):
        time.sleep(0.2)
        return "z"

    t0 = time.monotonic()
    run_tool_calls(blocks("a", "b", "c"), nap, max_workers=1)
    assert time.monotonic() - t0 >= 0.55


def test_parallel_is_wired_into_run_agent():
    def nap(name, args):
        time.sleep(0.3)
        return "z" + args["path"]

    llm = FakeLLM([
        use(("read_file", {"path": "1"}, "i1"), ("read_file", {"path": "2"}, "i2"), ("read_file", {"path": "3"}, "i3")),
        say("done"),
    ])
    t0 = time.monotonic()
    run_agent("t", llm, tools=[], run_tool=nap)
    assert time.monotonic() - t0 < 0.6
    results = llm.calls[1][-1]["content"]
    assert [r["content"] for r in results] == ["z1", "z2", "z3"]


# --- Step 3: the prompts ------------------------------------------------------------

def test_prompts_are_written():
    assert len(ORCHESTRATOR_PROMPT) > 200, "write the orchestrator prompt"
    assert "delegate" in ORCHESTRATOR_PROMPT
    assert len(WORKER_PROMPT) > 100, "write the worker prompt"


# --- given: the orchestrator's tools ---------------------------------------------------------

def test_tools_and_runner_adds_delegate_and_routes_calls():
    t = team(EchoWorker(answer="from worker"))
    tools, run = t.tools_and_runner()
    assert tools[-1] is DELEGATE_TOOL
    assert run("read_file", {"path": "x"}) == "file text"
    assert run("delegate", {"task": "go"}) == "from worker"


# --- all together: an orchestrator with three slow workers ---------------------------------------

def test_together_three_workers_at_once():
    worker = EchoWorker(delay=0.3, input_tokens=1000, output_tokens=50)
    t = team(worker)
    tools, run = t.tools_and_runner()
    boss = FakeLLM([
        use(("delegate", {"task": "files 1-10"}, "d1"),
            ("delegate", {"task": "files 11-20"}, "d2"),
            ("delegate", {"task": "files 21-30"}, "d3")),
        say("search-indexer, 632 minutes"),
    ])
    t0 = time.monotonic()
    result = run_agent("which service had the most downtime?", boss, tools=tools, run_tool=run,
                       system=ORCHESTRATOR_PROMPT)
    assert time.monotonic() - t0 < 0.7                          # 3 x 0.3 s, at the same time
    assert result.answer == "search-indexer, 632 minutes"
    replies = boss.calls[1][-1]["content"]
    assert [r["content"] for r in replies] == ["done: files 1-10", "done: files 11-20", "done: files 21-30"]
    assert t.input_tokens == 3000                               # the workers' cost, kept


# --- the tally tool: the orchestrator's calculator ------------------------------------------

NOTES = [
    "INC-3001 | gateway | SEV1 | 120 | Jonas Berg\nINC-3002 | billing-api | SEV2 | 30 | Mei Tanaka",
    "**INC-3003** | gateway | SEV1 | 2,000 | Jonas Berg\nsome chatter the worker added",
]


def test_tally_counts_per_group():
    out = tally_lines(NOTES, group_by=5)
    assert "unique IDs: 3" in out
    assert "Jonas Berg: 2" in out and "Mei Tanaka: 1" in out
    assert out.index("Jonas Berg") < out.index("Mei Tanaka")          # biggest first


def test_tally_sums_a_column_and_reads_thousands_commas():
    out = tally_lines(NOTES, group_by=2, sum_col=4)
    assert "gateway: 2120" in out and "billing-api: 30" in out


def test_tally_counts_each_id_once():
    out = tally_lines(NOTES + ["INC-3001 | gateway | SEV1 | 120 | Jonas Berg"], group_by=3)
    assert "unique IDs: 3" in out and "SEV1: 2" in out


def test_tally_skips_a_bad_number_instead_of_guessing():
    out = tally_lines(["INC-1 | a | 10", "INC-2 | a | unknown"], group_by=2, sum_col=3)
    assert "a: 10" in out and "not a number): 1" in out


def test_tally_errors_on_bad_columns_or_no_rows():
    with pytest.raises(ToolError):
        tally_lines(NOTES, group_by=0)
    with pytest.raises(ToolError):
        tally_lines(["no pipes here"], group_by=2)


def test_tally_tool_reads_what_the_workers_sent():
    t = team(EchoWorker(answer="INC-1 | gateway | 5\nINC-2 | gateway | 7"))
    tools, run = t.tools_and_runner()
    assert TALLY_TOOL in tools and tools[-1] is DELEGATE_TOOL
    run("delegate", {"task": "read files 1-2"})
    assert "gateway: 12" in run("tally", {"group_by": 2, "sum": 3})


def test_orchestrator_prompt_says_use_tally():
    assert "tally" in ORCHESTRATOR_PROMPT
