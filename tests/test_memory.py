"""Spec for Week 3: the note tool (agent/tools.py) and long-term memory (agent/memory.py).

All free: no API key, no network. These start RED. Turn them green step by step:

    pytest -q tests/test_memory.py -k note        # Step 1  (also tests/test_tools.py)
    pytest -q tests/test_memory.py -k "add or search"   # Step 2
    pytest -q tests/test_memory.py -k preamble    # Step 3
    pytest -q tests/test_memory.py -k session     # all together, across two sessions
"""

import json

import pytest

from agent.llm import FakeLLM, say, use
from agent.loop import run_agent
from agent.memory import (
    MAX_MEMORY_CHARS,
    MEMORY_HEADER,
    MemoryStore,
    build_memory_preamble,
    make_memory_registry,
    with_memory,
)
from agent.tools import TOOLS, ToolError, note, run_tool


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "memories.jsonl")


# --- Step 1: note --------------------------------------------------------------

def test_note_says_noted():
    assert note("INC-2017 downtime 42, next INC-2031") == "Noted."


def test_note_rejects_empty_text():
    with pytest.raises(ToolError):
        note("   ")


def test_note_has_a_schema():
    schema = next((t for t in TOOLS if t["name"] == "note"), None)
    assert schema is not None, "add the note schema to TOOLS"
    assert schema["input_schema"]["required"] == ["text"]
    assert schema["input_schema"]["properties"]["text"]["type"] == "string"
    assert len(schema["description"]) > 40, "write a real description: the model only sees this"


def test_note_runs_through_run_tool():
    assert run_tool("note", {"text": "x"}) == "Noted."


# --- Step 2: add -----------------------------------------------------------------

def test_add_returns_the_memory(store):
    m = store.add("  Team calls INC-2039 the Big Outage  ", source="user")
    assert (m.id, m.text, m.source) == (1, "Team calls INC-2039 the Big Outage", "user")
    assert m.created[:4].isdigit() and "T" in m.created          # ISO timestamp


def test_add_ids_count_up(store):
    assert [store.add(t).id for t in ("one fact", "two fact", "red fact")] == [1, 2, 3]


def test_add_survives_a_restart(store, tmp_path):
    store.add("the chain from INC-2017 totals 430 minutes")
    again = MemoryStore(tmp_path / "memories.jsonl")
    assert [m.text for m in again.all()] == ["the chain from INC-2017 totals 430 minutes"]


def test_add_skips_duplicates_ignoring_case_and_spaces(store, tmp_path):
    first = store.add("Lena is in Berlin")
    second = store.add("  lena IS in   berlin ")
    assert second.id == first.id
    lines = (tmp_path / "memories.jsonl").read_text().splitlines()
    assert len(lines) == 1


def test_add_rejects_empty_and_huge(store):
    with pytest.raises(ValueError):
        store.add("   ")
    with pytest.raises(ValueError):
        store.add("x" * (MAX_MEMORY_CHARS + 1))
    assert store.all() == []


def test_add_continues_ids_after_a_restart(store, tmp_path):
    store.add("first")
    store.add("second")
    again = MemoryStore(tmp_path / "memories.jsonl")
    assert again.add("third").id == 3


# --- Step 2: search ------------------------------------------------------------------

def test_search_best_match_first(store):
    store.add("Lena is based in Berlin")
    store.add("INC-2039 had 120 minutes of downtime")
    store.add("INC-2039 is what the team calls the Big Outage")
    hits = store.search("How long was the Big Outage, INC-2039?")
    assert [m.id for m in hits] == [3, 2]          # 3 shares big/outage/inc-2039; 2 only inc-2039


def test_search_leaves_out_zero_matches(store):
    store.add("Lena is based in Berlin")
    assert store.search("default port in the FAQ") == []


def test_search_ignores_stopwords_and_case(store):
    store.add("The port is 8080")
    assert store.search("what is the") == []                  # only stopwords
    assert [m.id for m in store.search("PORT")] == [1]


def test_search_tie_goes_to_the_newer_memory(store):
    store.add("port was 8080")
    store.add("port is 9090 now")
    assert [m.id for m in store.search("port")] == [2, 1]


def test_search_returns_at_most_k(store):
    for i in range(8):
        store.add(f"incident note number {i}")
    assert len(store.search("incident", k=3)) == 3


def test_search_empty_store(store):
    assert store.search("anything at all") == []


# --- Step 3: build_memory_preamble -------------------------------------------------

def test_preamble_without_memories_is_just_the_task(store):
    assert build_memory_preamble("How long was the Big Outage?", store) == "How long was the Big Outage?"


def test_preamble_lists_relevant_memories_under_the_task(store):
    store.add("Lena is based in Berlin")
    m = store.add("My team calls INC-2039 the Big Outage", source="user")
    out = build_memory_preamble("How long was the Big Outage?", store)
    assert out == (
        "How long was the Big Outage?\n\n" + MEMORY_HEADER + "\n"
        + f"- (#{m.id}, {m.created[:10]}) My team calls INC-2039 the Big Outage"
    )


def test_preamble_respects_k_and_order(store):
    store.add("outage one")
    store.add("outage two big")
    store.add("outage three")
    lines = build_memory_preamble("big outage", store, k=2).splitlines()
    memory_lines = [line for line in lines if line.startswith("- (#")]
    assert len(memory_lines) == 2
    assert "outage two big" in memory_lines[0]


# --- given: memory tools (green as soon as Step 2 is) -----------------------------------

def test_remember_and_recall_tools(store):
    reg = make_memory_registry(store)
    assert reg["remember"](fact="INC-2017 chain totals 430 minutes") == "Remembered as memory #1."
    assert "430" in reg["recall"](query="INC-2017 total")
    assert reg["recall"](query="weather in Pune") == "No memories match."


def test_remember_turns_bad_facts_into_tool_errors(store):
    with pytest.raises(ToolError):
        make_memory_registry(store)["remember"](fact="")


# --- all together: two sessions --------------------------------------------------------

def test_session_two_starts_with_what_session_one_remembered(store):
    def stub_tools(name, args):
        return "file text"

    tools, runner = with_memory(store, [], stub_tools)

    # session 1: the model calls remember, then answers
    llm1 = FakeLLM([
        use(("remember", {"fact": "My team calls INC-2039 the Big Outage"}, "t1")),
        say("OK"),
    ])
    run_agent("Remember: my team calls INC-2039 the Big Outage.", llm1, tools=tools, run_tool=runner)
    assert llm1.calls[1][-1]["content"][0]["content"] == "Remembered as memory #1."

    # session 2: brand-new agent, same diary on disk
    fresh = MemoryStore(store.path)
    task = build_memory_preamble("How long was the Big Outage?", fresh)
    llm2 = FakeLLM([say("120 minutes")])
    run_agent(task, llm2, tools=tools, run_tool=runner)
    first_message = llm2.calls[0][0]["content"]
    assert "INC-2039" in first_message and MEMORY_HEADER in first_message

    # the diary file is plain JSON lines you can open and read
    row = json.loads(store.path.read_text().splitlines()[0])
    assert row["source"] == "agent" and row["id"] == 1
