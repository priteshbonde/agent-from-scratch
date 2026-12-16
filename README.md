# agent-from-scratch

An AI agent built by hand in plain Python, with no agent framework. It gains one new capability every week, and each week's results are measured.

| Week | Capability | Status |
|---|---|---|
| 1 | Tool execution: an agent loop that calls tools | ✅ done |
| 2 | Context management: long chats that stay fast | 🚧 in progress |
| 3 | Memory: remembers across sessions | ⏳ |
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

## Week 2: context management (in progress)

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

**Week 2 results** (long tasks 11–13, averages per task):

| Mode | Score | Steps | Context tokens | Billed tokens | Peak | Notes |
|---|---|---|---|---|---|---|
| none (baseline) | | | | | | |
| trim | | | | | | |
| summarize | | | | | | includes the summary calls |
| trim + cache | | | | | | |

*Context* = every input token the model read. *Billed* = the same, priced: cache writes 1.25x, cache reads 0.1x. *Peak* = the biggest single call.

**Questions to answer in "What I learned":** Did any mode lose a fact and fail task 12 (the sum needs all 8 numbers)? Did trimming make the agent re-read files? Why does trimming break the cache, and how does the policy's threshold limit the damage?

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

## What I learned

- `yield` anywhere turns a function into a generator, so none of its code runs until it's looped over, including the safety checks. A tool must `return` its result.
- The model never sees the tool's code, only its description. Stating the defaults and the output format changes which tool it picks and how it reads the result.
- All tool results from one turn go back in a single `user` message. The real model made 4 parallel reads in one turn, and that rule is what made them work.
- A `startswith` path check is a security bug: `workspace_secrets` starts with `workspace`. `is_relative_to` compares whole path parts.
- 10/10 is a weak signal: the grader only checks that the expected text appears, and no task makes a tool fail.
- A passing test suite missed two bugs (an empty folder returning `None` and a 404 returned as content). Each bug now has a test.
