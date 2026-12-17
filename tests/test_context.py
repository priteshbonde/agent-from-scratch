"""Spec for Week 2: agent/context.py and add_cache_breakpoints in agent/llm.py.

All free: no API key, no network. These start RED. Turn them green step by step:

    pytest -q tests/test_context.py -k estimate      # Step 2a
    pytest -q tests/test_context.py -k trim          # Step 2b
    pytest -q tests/test_context.py -k summar        # Step 3
    pytest -q tests/test_context.py -k cache         # Step 4
    pytest -q tests/test_context.py -k policy        # wiring (green once Steps 2-3 are)
"""

import copy
import json

from agent.context import (
    MIN_CHARS_TO_CLEAR,
    SUMMARY_MARKER,
    SUMMARY_PROMPT,
    TRIM_AT_TOKENS,
    ContextPolicy,
    estimate_tokens,
    summarize_old_turns,
    trim_old_tool_results,
)
from agent.llm import CACHE, FakeLLM, add_cache_breakpoints, say, use
from agent.loop import run_agent

BIG = "x" * 1000          # a "file" well above MIN_CHARS_TO_CLEAR
SMALL = "ok"              # a result too small to bother clearing


# --- helpers: build a realistic history ---------------------------------------

def assistant_reads(*reads):
    """Assistant message asking for read_file on each (path, id)."""
    return {"role": "assistant", "content": [
        {"type": "tool_use", "id": i, "name": "read_file", "input": {"path": p}} for p, i in reads
    ]}


def results(*pairs, is_error=False):
    """User message with tool results for each (id, content)."""
    return {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": i, "content": c, "is_error": is_error} for i, c in pairs
    ]}


def history(n, content=BIG):
    """task, then n rounds of (assistant reads f{k}.md, user gets its contents)."""
    msgs = [{"role": "user", "content": "the task"}]
    for k in range(1, n + 1):
        msgs.append(assistant_reads((f"f{k}.md", f"id{k}")))
        msgs.append(results((f"id{k}", content + str(k))))
    return msgs


def result_contents(msgs):
    return [b["content"] for m in msgs if isinstance(m["content"], list)
            for b in m["content"] if b["type"] == "tool_result"]


# --- Step 2a: estimate_tokens -------------------------------------------------

def test_estimate_empty_is_zero():
    assert estimate_tokens([]) == 0


def test_estimate_plain_string_is_chars_over_four():
    assert estimate_tokens([{"role": "user", "content": "a" * 400}]) == 100


def test_estimate_counts_every_block_type():
    msgs = [
        {"role": "user", "content": "a" * 40},                                          # 40
        {"role": "assistant", "content": [
            {"type": "text", "text": "b" * 20},                                          # 20
            {"type": "tool_use", "id": "id1", "name": "read_file", "input": {"path": "x"}},
        ]},
        results(("id1", "c" * 100)),                                                     # 100
    ]
    tool_use_chars = len("read_file") + len(json.dumps({"path": "x"}))
    assert estimate_tokens(msgs) == (40 + 20 + tool_use_chars + 100) // 4


# --- Step 2b: trim_old_tool_results ---------------------------------------------

def test_trim_keeps_the_newest_results_intact():
    out = trim_old_tool_results(history(4), keep_last=2)
    contents = result_contents(out)
    assert contents[2] == BIG + "3"
    assert contents[3] == BIG + "4"


def test_trim_replaces_old_results_with_a_useful_stub():
    out = trim_old_tool_results(history(4), keep_last=2)
    stub = result_contents(out)[0]
    assert stub.startswith("[cleared: ")
    assert "read_file" in stub
    assert json.dumps({"path": "f1.md"}) in stub          # says WHAT was cleared
    assert str(len(BIG + "1")) in stub                     # and how big it was
    assert len(stub) < MIN_CHARS_TO_CLEAR


def test_trim_keeps_ids_and_error_flags():
    msgs = history(3)
    msgs[2]["content"][0]["is_error"] = True
    out = trim_old_tool_results(msgs, keep_last=1)
    block = out[2]["content"][0]
    assert block["tool_use_id"] == "id1"
    assert block["is_error"] is True
    assert [m["role"] for m in out] == [m["role"] for m in msgs]   # nothing dropped


def test_trim_leaves_small_results_alone():
    out = trim_old_tool_results(history(3, content=SMALL), keep_last=1)
    assert result_contents(out)[0] == SMALL + "1"


def test_trim_does_not_mutate_the_input():
    msgs = history(4)
    snapshot = copy.deepcopy(msgs)
    trim_old_tool_results(msgs, keep_last=1)
    assert msgs == snapshot


def test_trim_twice_is_the_same_as_once():
    once = trim_old_tool_results(history(4), keep_last=2)
    assert trim_old_tool_results(once, keep_last=2) == once


def test_trim_keep_zero_clears_everything_big():
    out = trim_old_tool_results(history(3), keep_last=0)
    assert all(c.startswith("[cleared: ") for c in result_contents(out))


def test_trim_finds_names_in_parallel_calls():
    msgs = [
        {"role": "user", "content": "t"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "list_dir", "input": {"path": "docs"}},
            {"type": "tool_use", "id": "b", "name": "read_file", "input": {"path": "docs/faq.md"}},
        ]},
        results(("a", BIG), ("b", BIG)),
        assistant_reads(("z.md", "z")),
        results(("z", BIG)),
    ]
    out = trim_old_tool_results(msgs, keep_last=1)
    first, second = out[2]["content"]
    assert "list_dir" in first["content"] and "read_file" in second["content"]


# --- Step 3: summarize_old_turns ----------------------------------------------

def test_summarize_does_nothing_when_history_is_short():
    llm = FakeLLM([])                                       # any model call would fail
    msgs = history(2)
    assert summarize_old_turns(msgs, llm, keep_last_turns=2) == msgs
    assert llm.calls == []


def test_summarize_shape_and_what_the_model_saw():
    llm = FakeLLM([say("f1 said 1, f2 said 2")])
    msgs = history(4)
    out = summarize_old_turns(msgs, llm, keep_last_turns=2)

    # [task + summary] [A3] [R3] [A4] [R4]
    assert len(out) == 5
    assert out[0] == {"role": "user", "content": "the task" + SUMMARY_MARKER + "f1 said 1, f2 said 2"}
    assert out[1:] == msgs[5:]
    assert [m["role"] for m in out] == ["user", "assistant", "user", "assistant", "user"]

    # the summarizer got the old part as one plain-text user message, no tools
    seen = llm.calls[0]
    assert len(seen) == 1 and seen[0]["role"] == "user" and isinstance(seen[0]["content"], str)
    assert BIG + "1" in seen[0]["content"] and BIG + "2" in seen[0]["content"]
    assert BIG + "3" not in seen[0]["content"]


def test_summarize_uses_the_summary_prompt_and_no_tools():
    seen = {}

    class Spy(FakeLLM):
        def create(self, *, system, messages, tools):
            seen.update(system=system, tools=tools)
            return super().create(system=system, messages=messages, tools=tools)

    summarize_old_turns(history(3), Spy([say("s")]), keep_last_turns=1)
    assert seen == {"system": SUMMARY_PROMPT, "tools": []}


def test_summarize_twice_keeps_the_first_summary():
    llm = FakeLLM([say("FIRST"), say("SECOND")])
    once = summarize_old_turns(history(4), llm, keep_last_turns=1)
    grown = once + [assistant_reads(("f9.md", "id9")), results(("id9", BIG))]
    twice = summarize_old_turns(grown, llm, keep_last_turns=1)

    assert "FIRST" in llm.calls[1][0]["content"]             # old summary went into the new one
    assert twice[0]["content"] == "the task" + SUMMARY_MARKER + "SECOND"   # task not duplicated


def test_summarize_does_not_mutate_the_input():
    msgs = history(4)
    snapshot = copy.deepcopy(msgs)
    summarize_old_turns(msgs, FakeLLM([say("s")]), keep_last_turns=1)
    assert msgs == snapshot


# --- Step 4: add_cache_breakpoints ------------------------------------------------

def test_cache_marks_the_system_prompt():
    system, _ = add_cache_breakpoints("be careful", [{"role": "user", "content": "hi"}])
    assert system == [{"type": "text", "text": "be careful", "cache_control": CACHE}]


def test_cache_marks_a_plain_string_last_message():
    _, msgs = add_cache_breakpoints("s", [{"role": "user", "content": "hi"}])
    assert msgs == [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": CACHE}]}]


def test_cache_marks_only_the_last_block_of_the_last_message():
    _, out = add_cache_breakpoints("s", history(2))
    marked = [b for m in out if isinstance(m["content"], list) for b in m["content"] if "cache_control" in b]
    assert marked == [out[-1]["content"][-1]]


def test_cache_does_not_mutate_the_input():
    msgs = history(2)
    snapshot = copy.deepcopy(msgs)
    add_cache_breakpoints("s", msgs)
    assert msgs == snapshot


# --- wiring: ContextPolicy inside the real loop -------------------------------

def stub_tools(name, args):
    return BIG + args["path"]


def chain_script(n):
    return [use(("read_file", {"path": f"f{k}.md"}, f"id{k}")) for k in range(1, n + 1)] + [say("done")]


def test_policy_none_changes_nothing():
    llm = FakeLLM(chain_script(6))
    run_agent("t", llm, tools=[], run_tool=stub_tools, context=ContextPolicy("none"))
    assert all(not c.startswith("[cleared") for c in result_contents(llm.calls[-1]))


def test_policy_trim_kicks_in_only_after_the_threshold():
    big = "y" * (TRIM_AT_TOKENS * 4 // 3)     # one result = 1/3 of the threshold
    llm = FakeLLM(chain_script(6))
    run_agent("t", llm, tools=[], run_tool=lambda n, a: big, context=ContextPolicy("trim"))
    early = result_contents(llm.calls[2])      # 2 results: under the threshold
    late = result_contents(llm.calls[-1])      # 6 results: well over it
    assert not any(c.startswith("[cleared") for c in early)
    assert late[0].startswith("[cleared") and not late[-1].startswith("[cleared")


def test_policy_summarize_counts_the_summary_tokens():
    big = "y" * (TRIM_AT_TOKENS * 4)
    script = chain_script(3)
    script.insert(3, say("summary", input_tokens=500, output_tokens=50))   # the summarizer's reply
    llm = FakeLLM(script)
    result = run_agent("t", llm, tools=[], run_tool=lambda n, a: big,
                       context=ContextPolicy("summarize", llm=llm))
    assert result.answer == "done"
    assert result.input_tokens == 4 * 10 + 500       # 4 agent calls x 10 + the summary call
    assert result.output_tokens == 4 * 5 + 50
