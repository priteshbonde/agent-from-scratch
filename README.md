# agent-from-scratch

An AI agent built by hand in plain Python, with no agent framework. It gains one new capability every week, and each week's results are measured.

| Week | Capability | Status |
|---|---|---|
| 1 | Tool execution: an agent loop that calls tools | ✅ done |
| 2 | Context management: long chats that stay fast | ✅ done |
| 3 | Memory: remembers across sessions | 🚧 in progress |
| 4 | Multi-agent: orchestrator + workers, benchmarked against a single agent | ⏳ |
| 5 | Evals: a hand-labelled benchmark with graders | ⏳ |
| 6 | Sandboxed code execution | ⏳ |
| 7 | Durable execution: survives a crash | ⏳ |
| 8 | Public API + SDK | ⏳ |

## How it works (Week 1)

```
task ──▶ model ──"call read_file('docs/faq.md')"──▶ run tool
           ▲                                          │
           └──────────── tool result ◀────────────────┘
           repeat until the model answers (or MAX_STEPS)
```

- `agent/loop.py`: the loop itself
- `agent/tools.py`: `list_dir`, `read_file`, `fetch_url`, all locked to `workspace/`
- `agent/llm.py`: the real model, plus a `FakeLLM` so tests cost nothing
- `agent/log.py`: every step goes to `runs/*.jsonl`
- `agent/context.py`: Week 2, keeps the chat small (trim, summarize)
- `evals/`: 14 tasks with expected answers (11–14 added in Week 2)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your key in .env
pytest -q                     # free, no key needed
python -m agent "How many .md files are in the docs folder?"
python -m evals.run_evals     # real model, costs a few cents
```

## Results

| Week | Eval score | Avg steps | Avg tokens/task | Notes |
|---|---|---|---|---|
| 1 | 10/10 | 2.4 | 2,263 | claude-haiku-5-5; 17 tool calls, 0 tool errors |
| 2 | 14/14 | 3.9 | 18,433 | claude-haiku-5-5; caching cut the long tasks' bill 66% (see Week 2) |

## Week 2: context management

**The problem.** The model remembers nothing between calls, so every call re-sends the whole chat. Each file the agent reads stays in the chat and is paid for again on every later call. Cost grows like a triangle:

```
call 1  [task]                                    small
call 2  [task][file 1]
call 3  [task][file 1][file 2]
...
call 9  [task][file 1]...[file 8]                 biggest
```

`workspace/incidents/` has 40 incident reports (~4k chars each, made by `scripts/make_incidents.py`). Each one names a "Follow-up" incident. Eval tasks 11–13 follow an 8-file chain, so the agent has to read one file to learn which to read next. Task 14 starts with a missing file, to check the agent recovers from a tool error.

**Steps** (tests in `tests/test_context.py` are the spec; they start red):

| Step | What | Where | Test filter |
|---|---|---|---|
| 1 | Baseline: run the long tasks with no context management and record the numbers | nothing to write | none |
| 2 | `estimate_tokens` + `trim_old_tool_results`: swap old file contents for a one-line stub | `agent/context.py` | `-k "estimate or trim"` |
| 3 | `summarize_old_turns`: replace old turns with a model-written summary | `agent/context.py` | `-k summar` |
| 4 | `add_cache_breakpoints`: prompt caching, so unchanged history costs ~10% | `agent/llm.py` | `-k cache` |
| 5 | Run every mode, fill in the table below, write what you learned | `README.md` | none |

```bash
python -m evals.run_evals --tag long                          # Step 1 baseline
python -m evals.run_evals --tag long --context trim           # after Step 2
python -m evals.run_evals --tag long --context summarize      # after Step 3
python -m evals.run_evals --tag long --context trim --cache   # after Step 4
python -m evals.run_evals                                     # all 14: nothing else broke?
```

**Week 2 results** (claude-haiku-5-5, long tasks 11–13, one run each, averages per task):

| Mode | Score | Steps | Context tokens | Billed tokens | Peak | Notes |
|---|---|---|---|---|---|---|
| none (baseline) | 3/3 | 9.0 | 77,293 | 77,293 | 16,267 | |
| cache | 3/3 | 9.0 | 77,293 | **25,893** | 16,267 | 66% cheaper, nothing forgotten |
| trim | 1/3 | 11.5 | 75,049 | 75,049 | 10,059 | looped; averages over the 2 tasks that finished |
| trim + cache | 3/3 | 10.3 | 68,693 | 60,780 | 11,732 | every trim resets the cache |
| summarize | 3/3 | 9.0 | 58,645 | 58,645 | **7,339** | includes the summary calls |

Same trim on claude-sonnet-5-5: 3/3, 9 steps, 45,131 context, 7,233 peak.
All 14 tasks with no context management: 14/14.

*Context* = every input token the model read. *Billed* = the same, priced: cache writes 1.25x, cache reads 0.1x. *Peak* = the biggest single call.

### What I learned (Week 2)

- **Caching is the cheapest win when the chat only grows.** The bill dropped 66% with identical answers. Nothing earlier changes, so the cache never breaks.
- **Trimming deletes memory.** My first version scored 0/3. The stub said "call the tool again if you need it", so the agent re-read cleared files, those got cleared again, and it looped until the step limit.
- **The fix had to be notes.** The system prompt now asks for a one-line note after each tool result, and the stub points to those notes. Sonnet followed it (3/3, 42% less context). Haiku mostly didn't: its first 5 calls wrote 57 output tokens each, so no notes, and it scored 1/3. A fix that depends on the model obeying a prompt isn't reliable. It belongs in code (Week 3: memory).
- **Agents misreport their own work.** Haiku twice said its re-reads "came back as cleared placeholders". The logs show they returned the full file. Trust the logs, not the agent.
- **Trimming and caching fight.** Every trim changes old messages, so cache reads fall back to ~800 tokens and everything after gets rewritten at 1.25x.
- **Summarize was best for a fat notebook.** Peak dropped 55% and context 24%, with every task passing. It pays extra output tokens to write the summaries.
- **The chars/4 estimate was about 2x too low here.** Hex trace IDs split into many tokens. When it matters, use the API's usage numbers.
- **3 tasks × 1 run is noisy.** trim + cache scored 3/3 and trim alone 1/3, yet caching never changes what the model sees. The gap is luck. Week 5 needs repeated runs.

## Sample trace

Eval task 7: *"Which file in the docs folder says which Python version is required?"* 5 tool calls in 3 model calls.

```
step 1  list_dir  docs                     <- "what files are here?"
step 2  read_file docs/changelog.txt  ┐
        read_file docs/faq.md         │    <- 4 reads in ONE turn (parallel)
        read_file docs/intro.md       │
        read_file docs/setup.md       ┘
step 3  answer: "Python 3.12 or newer is in setup.md"
```

## Safety notes

- File tools resolve every path and refuse anything outside `workspace/`, including `../` and symlinks.
- `fetch_url` allows only http(s), with a 10 s timeout and truncated output.
- Tool errors go back to the model as `is_error` results instead of crashing the loop.
- The API key lives in `.env`, which is git-ignored.

## What I learned (Week 1)

- `yield` anywhere turns a function into a generator, so none of its code runs until it's looped over, including the safety checks. A tool must `return` its result.
- The model never sees the tool's code, only its description. Stating the defaults and the output format changes which tool it picks and how it reads the result.
- All tool results from one turn go back in a single `user` message. The real model made 4 parallel reads in one turn, and that rule is what made them work.
- A `startswith` path check is a security bug: `workspace_secrets` starts with `workspace`. `is_relative_to` compares whole path parts.
- 10/10 is a weak signal: the grader only checks that the expected text appears, and no task makes a tool fail.
- A passing test suite missed two bugs (an empty folder returning `None` and a 404 returned as content). Each bug now has a test.
