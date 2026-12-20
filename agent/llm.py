"""Talking to the model.

Two classes with the same shape:

- AnthropicLLM: the real model. Costs money, needs ANTHROPIC_API_KEY.
- FakeLLM:      replays replies you scripted. Free. Used in tests.

Your loop only ever calls `llm.create(...)`, so it can't tell which one it got.
That is the trick that lets you test agent logic without an API key.

Content blocks are plain dicts in the exact shape the Messages API uses, so you
can append `response.content` straight back into `messages`:

    {"type": "text", "text": "..."}
    {"type": "tool_use", "id": "toolu_...", "name": "read_file", "input": {...}}
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any

DEFAULT_MODEL = "claude-haiku-5-5"  # cheapest; use it for all development


@dataclass
class LLMResponse:
    content: list[dict[str, Any]]
    stop_reason: str  # "end_turn" | "tool_use" | "max_tokens" | ...
    input_tokens: int = 0          # NOT cached: only tokens after the last cache breakpoint
    output_tokens: int = 0
    cache_read_tokens: int = 0     # served from the cache (billed at ~0.1x)
    cache_write_tokens: int = 0    # written to the cache this call (billed at ~1.25x)

    @property
    def context_tokens(self) -> int:
        """Everything the model read this call: the size of its 'notebook'."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    def tool_uses(self) -> list[dict[str, Any]]:
        return [b for b in self.content if b["type"] == "tool_use"]

    def text(self) -> str:
        return "".join(b["text"] for b in self.content if b["type"] == "text")


# --- Week 2, Step 4: prompt caching ----------------------------------------

CACHE = {"type": "ephemeral"}


def add_cache_breakpoints(system: str, messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """Mark two cache breakpoints and return (system_blocks, messages). TODO Step 4.

    Picture it: every call, the model re-reads the whole notebook from page 1.
    A cache breakpoint is a bookmark that says "everything up to here was the
    same last time, reuse it". Re-reading cached pages costs ~10% of the price.

    Rules (tests/test_context.py checks every one):

    1. system becomes a list with one text block carrying cache_control:
           [{"type": "text", "text": system, "cache_control": CACHE}]
    2. The LAST content block of the LAST message gets "cache_control": CACHE.
       If that message's content is a plain string, turn it into
           [{"type": "text", "text": <the string>, "cache_control": CACHE}]
       Moving this bookmark to the end every call caches the growing chat.
    3. Never mutate the inputs. The loop keeps `messages` and appends to it;
       a cache_control left behind on an old block would pile up (the API
       allows at most 4 breakpoints).

    Note: the API also has automatic caching (one top-level cache_control
    field). We do it by hand for the same reason we wrote the loop by hand.
    """
    system_blocks = [{"type": "text", "text": system, "cache_control": CACHE}]

    if not messages:
        return system_blocks, messages

    last = messages[-1]
    content = last["content"]

    # Job 2: bookmark the last block of the last message
    if isinstance(content, str):
        # plain string (e.g. just the task): turn it into one text block that carries the bookmark
        new_content = [ {"type": "text", "text": content, "cache_control": CACHE} ]                   
    else:
        # a list of blocks: copy all but the last, then a COPY of the last block with cache_control added
        new_content = content[:-1] + [ {**content[-1], "cache_control": CACHE} ]   

    # Job 3: build new outer dicts and a new list; never touch the originals
    new_last = {**last, "content": new_content}
    return system_blocks, messages[:-1] + [new_last]


class AnthropicLLM:
    def __init__(self, model: str | None = None, max_tokens: int = 4096, cache: bool = False):
        # Week 4: 1024 was too small. 40 read_file calls, or 4 delegate tasks that each list
        # 10 files, don't fit in one reply, and the reply got cut off mid-way.
        import anthropic  # imported here so tests never need it

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        self.model = model or os.environ.get("AGENT_MODEL", DEFAULT_MODEL)
        self.max_tokens = max_tokens
        self.cache = cache

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        if self.cache:
            system, messages = add_cache_breakpoints(system, messages)
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=messages,
            tools=tools,
        )
        blocks: list[dict[str, Any]] = []
        for b in resp.content:
            if b.type == "text":
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        return LLMResponse(
            content=blocks,
            stop_reason=resp.stop_reason,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            cache_read_tokens=getattr(resp.usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(resp.usage, "cache_creation_input_tokens", 0) or 0,
        )


class FakeLLM:
    """Returns scripted replies in order and records every `messages` it was sent."""

    def __init__(self, script: list[LLMResponse]):
        self.script = list(script)
        self.calls: list[list[dict]] = []

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.calls.append(copy.deepcopy(messages))  # snapshot: what the model "saw"
        if not self.script:
            raise AssertionError("FakeLLM ran out of scripted replies: the loop called the model too many times")
        return self.script.pop(0)


# --- helpers for writing scripts in tests -----------------------------------

def say(text: str, input_tokens: int = 10, output_tokens: int = 5) -> LLMResponse:
    """A final answer: the model is done."""
    return LLMResponse([{"type": "text", "text": text}], "end_turn", input_tokens, output_tokens)


def use(*calls: tuple[str, dict, str], text: str | None = None,
        input_tokens: int = 10, output_tokens: int = 5) -> LLMResponse:
    """The model asks for one or more tools. Each call is (name, input, id)."""
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    for name, args, tool_id in calls:
        blocks.append({"type": "tool_use", "id": tool_id, "name": name, "input": args})
    return LLMResponse(blocks, "tool_use", input_tokens, output_tokens)
