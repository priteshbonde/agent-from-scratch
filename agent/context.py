"""Context management. THE file of Week 2, and you write it.

Picture it: the model has no memory between calls. Every call, you hand it the
WHOLE conversation again, like a notebook it re-reads from page 1. Each tool
result adds pages. Read 8 incident reports and the notebook is ~10k tokens,
re-read on every call:

    call 1:  [task]                                         ~200 tokens
    call 2:  [task][file 1]                               ~1,400 tokens
    call 3:  [task][file 1][file 2]                       ~2,600 tokens
    ...
    call 9:  [task][file 1]...[file 8]                   ~10,000 tokens
                                    total paid:          ~45,000 tokens

The cost grows like a triangle, not a line. Three fixes, cheapest first:

    Step 2  trim_old_tool_results   swap old file contents for a one-line stub
    Step 3  summarize_old_turns     ask the model to write a short summary of old turns
    Step 4  prompt caching          (agent/llm.py) pay ~10% to re-read unchanged pages

Each fix can make the agent forget something it needed. The evals tell you
which ones did. Tests: tests/test_context.py. Run `pytest -q tests/test_context.py`.
"""

from __future__ import annotations

import json
from typing import Any

CHARS_PER_TOKEN = 4          # rough rule for English text; good enough to decide "too big?"
MIN_CHARS_TO_CLEAR = 200     # results shorter than this cost less than their stub would save
TRIM_AT_TOKENS = 4_000       # trim mode: start trimming once the history passes this
KEEP_LAST_RESULTS = 2        # trim mode: always keep the newest N tool-result messages intact
SUMMARIZE_AT_TOKENS = 4_000  # summarize mode: summarize once the history passes this
KEEP_LAST_TURNS = 2          # summarize mode: keep the newest N assistant turns word for word

SUMMARY_MARKER = "\n\n[Summary of earlier steps]\n"
SUMMARY_PROMPT = (
    "You compress an AI agent's work log so it can keep going with less to read. "
    "Write a short summary of the log. Keep EVERY fact the agent may still need: "
    "IDs, names, numbers, file paths, what it found, and what it was about to do next. "
    "Drop raw file text that is no longer needed. No preamble."
)


# --- Step 2 -------------------------------------------------------------------

def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Rough token count of a message list: total characters // CHARS_PER_TOKEN. TODO Step 2.

    Count the characters of:
        - a message whose content is a plain string: the string
        - a "text" block: its "text"
        - a "tool_use" block: its "name" + json.dumps(its "input")
        - a "tool_result" block: its "content" (always a string in this project)

    Why estimate instead of asking the API? It is free and instant, and we only
    need it to answer "is the notebook getting too fat?". The real numbers come
    back in every response's usage anyway.
    """
    count = 0
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            count += len(content)
            continue
        for b in content:
            if b["type"] == "text":
                count += len(b["text"])
            elif b["type"] == "tool_use":
                count += len(b["name"]) + len(json.dumps(b["input"]))
            elif b["type"] == "tool_result":
                count += len(b["content"])
    return count // CHARS_PER_TOKEN
   
   


def trim_old_tool_results(messages: list[dict[str, Any]], keep_last: int = KEEP_LAST_RESULTS) -> list[dict[str, Any]]:
    """Replace the content of OLD tool results with a one-line stub. TODO Step 2.

    A "tool-result message" is a user message whose content is a list with
    "tool_result" blocks in it. Keep the newest `keep_last` of those messages
    exactly as they are. In every older one, replace each tool_result's content
    with:

        [cleared: read_file({"path": "incidents/INC-2017.md"}) returned 4210 chars. Call the tool again if you need it.]

    i.e. f"[cleared: {name}({json.dumps(input)}) returned {len(content)} chars. Call the tool again if you need it.]"

    The tool_result block does not know its tool's name or input. Find them on
    the matching "tool_use" block (same id) in an earlier assistant message.

    Rules (each one is a test):
      - Leave results shorter than MIN_CHARS_TO_CLEAR alone.
      - Leave results that are already stubs alone (so trimming twice = trimming once).
      - Keep "tool_use_id" and "is_error" exactly. The API rejects a tool_use
        without its matching tool_result, so you swap the CONTENT, never drop the block.
      - Never mutate the input list or its dicts. Build new ones where you change something.
    """
    calls = {}
    for m in messages:
        if m["role"] == "assistant" and isinstance(m["content"], list):
            for b in m["content"]:
                if b["type"] == "tool_use":
                    calls[b["id"]] = (b["name"], b["input"])
            result_idx = [i for i, m in enumerate(messages)
            if m["role"] == "user" and isinstance(m["content"], list) and any(b["type"] == "tool_result" for b in m["content"])]
            old = set(result_idx[:len(result_idx) - keep_last])
    out = []
    for i, m in enumerate(messages):
        if i not in old:
            out.append(m)              # unchanged: reusing the same dict is fine
            continue
        new_blocks = []
        for b in m["content"]:
            c = b.get("content", "")
            if (b["type"] != "tool_result"
                    or len(c) < MIN_CHARS_TO_CLEAR
                    or c.startswith("[cleared: ")):
                new_blocks.append(b)   # too small, or already a stub: leave it
                continue
            name, inp = calls.get(b["tool_use_id"], ("tool", {}))
            stub = f"[cleared: {name}({json.dumps(inp)}) returned {len(c)} chars. Use your notes from when you read it.]"
            new_blocks.append({**b, "content": stub})
        out.append({**m, "content": new_blocks})
    return out


# --- Step 3 -------------------------------------------------------------------

def render_transcript(messages: list[dict[str, Any]]) -> str:
    """Turn messages into plain text the summarizer can read. (Given, not a TODO.)"""
    lines: list[str] = []
    names: dict[str, str] = {}
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            lines.append(f"{m['role'].upper()}: {content}")
            continue
        for b in content:
            if b["type"] == "text":
                lines.append(f"{m['role'].upper()}: {b['text']}")
            elif b["type"] == "tool_use":
                names[b["id"]] = b["name"]
                lines.append(f"ASSISTANT called {b['name']}({json.dumps(b['input'])})")
            elif b["type"] == "tool_result":
                tag = "ERROR from" if b.get("is_error") else "RESULT of"
                lines.append(f"{tag} {names.get(b['tool_use_id'], 'tool')}: {b['content']}")
    return "\n".join(lines)


def summarize_old_turns(messages: list[dict[str, Any]], llm, keep_last_turns: int = KEEP_LAST_TURNS) -> list[dict[str, Any]]:
    """Replace old turns with a model-written summary. TODO Step 3.

    Shape before and after (keep_last_turns=2):

        before: [task] [A1] [R1] [A2] [R2] [A3] [R3] [A4] [R4]
        after:  [task + summary of task..R2] [A3] [R3] [A4] [R4]

    A = assistant message, R = user message with tool results.

    Steps:
      1. If there are keep_last_turns assistant messages or fewer, return
         `messages` unchanged and do NOT call the model.
      2. cut = index of the keep_last_turns-th assistant message from the end.
      3. Ask the model for a summary of messages[:cut]:
             llm.create(system=SUMMARY_PROMPT,
                        messages=[{"role": "user", "content": render_transcript(messages[:cut])}],
                        tools=[]).text()
         messages[:cut] includes the first message, so a summary from an
         earlier round gets folded into the new one instead of being lost.
      4. The original task is messages[0]["content"] up to SUMMARY_MARKER
         (if the marker isn't there, it's the whole string).
      5. Return [{"role": "user", "content": task + SUMMARY_MARKER + summary}] + messages[cut:]

    Why cut at an assistant message: the result must still go user, assistant,
    user, ... and every tool_use must still have its tool_result right after it.
    Cutting anywhere else breaks one of those and the API returns a 400.

    Never mutate the input.
    """
    assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if len(assistant_indices) <= keep_last_turns:
        return messages
    cut = assistant_indices[-keep_last_turns] if keep_last_turns else len(messages)
    transcript = render_transcript(messages[:cut])
    summary = llm.create(
        system=SUMMARY_PROMPT,
        messages=[{"role": "user", "content": transcript}],
        tools=[],
    ).text()
    task = messages[0]["content"].split(SUMMARY_MARKER)[0]
    new_first_message = {"role": "user", "content": task + SUMMARY_MARKER + summary}
    return [new_first_message] + messages[cut:]


# --- the policy: plumbing that decides WHEN to use the tools above (given) ------

class _MeteredLLM:
    """Wraps the llm so the summary calls' tokens are counted, not hidden."""

    def __init__(self, llm, policy: "ContextPolicy"):
        self.llm = llm
        self.policy = policy

    def create(self, **kw):
        r = self.llm.create(**kw)
        self.policy.extra_input_tokens += r.context_tokens
        self.policy.extra_output_tokens += r.output_tokens
        return r


class ContextPolicy:
    """Called by the loop before every model call: messages in, (maybe smaller) messages out.

    Modes:
      none       do nothing (the Week 1 baseline)
      trim       once over TRIM_AT_TOKENS, stub out old tool results
      summarize  once over SUMMARIZE_AT_TOKENS, summarize old turns

    Why wait for a threshold instead of trimming every step? Every change to
    earlier messages breaks the prompt cache from that point on (Step 4).
    Trimming in occasional big batches keeps the cache warm in between.
    """

    def __init__(self, mode: str = "none", llm=None, logger=None):
        if mode not in ("none", "trim", "summarize"):
            raise ValueError(f"unknown context mode: {mode}")
        if mode == "summarize" and llm is None:
            raise ValueError("summarize mode needs an llm")
        self.mode = mode
        self.logger = logger
        self.llm = _MeteredLLM(llm, self) if llm is not None else None
        self.extra_input_tokens = 0
        self.extra_output_tokens = 0

    def __call__(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.mode == "none":
            return messages
        before = estimate_tokens(messages)
        out = messages
        if self.mode == "trim" and before > TRIM_AT_TOKENS:
            out = trim_old_tool_results(messages, keep_last=KEEP_LAST_RESULTS)
        elif self.mode == "summarize" and before > SUMMARIZE_AT_TOKENS:
            out = summarize_old_turns(messages, self.llm, keep_last_turns=KEEP_LAST_TURNS)
        if out is not messages and self.logger:
            self.logger.log("context", mode=self.mode, tokens_before=before, tokens_after=estimate_tokens(out))
        return out
