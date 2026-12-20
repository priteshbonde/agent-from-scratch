# agent-from-scratch

An AI agent built by hand in plain Python, with no agent framework. It gains one new capability every week, and each week's results are measured.

| Week | Capability | Status |
|---|---|---|
| 1 | Tool execution: an agent loop that calls tools | ✅ done |
| 2 | Context management: long chats that stay fast | ✅ done |
| 3 | Memory: remembers across sessions | ✅ done |
| 4 | Multi-agent: orchestrator + workers, benchmarked against a single agent | ✅ done |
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
- `agent/memory.py`: Week 3, a diary that survives between sessions (`memory/memories.jsonl`, git-ignored)
- `agent/team.py`: Week 4, an orchestrator that delegates to worker agents
- `evals/`: 23 tasks with expected answers (11–14 added in Week 2, 15–17 in Week 3, 18–23 in Week 4)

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
| 3 | 16/17 | 4.8 | 22,503 | claude-haiku-5-5; no `--memory`, so #16 can't be answered. With memory: 3/3 (see Week 3) |
| 4 | team 3/3 + 3/3 | 4.0 / 4.7 | 98,958 / 443,399 | claude-haiku-5-5, `--team`; 40 files / 200 files. On 200 files the team is ~20x cheaper and 4x faster than one agent (see Week 4) |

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

## Week 3: memory

**The problem.** Every session starts with a blank head. Tell the agent "my team calls INC-2039 the Big Outage", close it, start it again, and it has no idea. And Week 2 showed that asking the model to keep notes in its reply only works if it obeys: Haiku mostly didn't.

**Two kinds of memory:**

```
note(text)        sticky note   this task only    lives in the chat; trimming never erases it
remember(fact)    diary         every session     memory/memories.jsonl, searched before each new task
```

Before each session the code searches the diary with the task's own words and writes the best matches under the task, labelled as notes that may be out of date. That is retrieval: score every memory, keep the best few, put them in the prompt. Swap keyword overlap for embedding similarity and it's RAG.

Eval tasks 15–16 have a `setup` (session 1, which fills the diary) and a `task` (session 2, a brand-new agent). Task 17 has `memories` instead, planted straight into the diary:

| Task | Session 1 says | Session 2 asks | What it tests |
|---|---|---|---|
| 15 | work out the INC-2017 chain total and remember it | what's the total? | memory saves repeated work (~9 steps down to ~1) |
| 16 | "my team calls INC-2039 the Big Outage" | how long was the Big Outage? | facts the files don't contain |
| 17 | nothing: a wrong memory ("the default port is 9090"; the FAQ says 8080) is planted straight into the diary | what's the default port? check the file | a stale memory must not win over the file |

**Steps** (tests in `tests/test_memory.py` are the spec; they start red):

| Step | What | Where | Test filter |
|---|---|---|---|
| 1 | `note` tool + its schema; make the system prompt point to it; re-run Week 2's Haiku trim | `agent/tools.py`, `agent/loop.py` | `-k note` |
| 2 | `MemoryStore.add` + `search`: save facts, find them by keywords | `agent/memory.py` | `-k "add or search"` |
| 3 | `build_memory_preamble`: relevant memories under the task | `agent/memory.py` | `-k preamble` |
| 4 | Run with and without memory, fill in the table, write what you learned | `README.md` | none |

```bash
python -m evals.run_evals --tag long --context trim      # after Step 1: does a note TOOL beat a note PROMPT on Haiku?
python -m evals.run_evals --tag memory                   # after Step 3: no memory
python -m evals.run_evals --tag memory --memory          # after Step 3: with memory
python -m evals.run_evals                                # all 17: nothing else broke?
python -m agent --memory "Remember: my team calls INC-2039 the Big Outage."
python -m agent --memory "How long was the Big Outage?"  # try it by hand: two separate runs
```

**Week 3 results** (claude-haiku-5-5):

| Run | Score | Steps | Context tokens | Notes |
|---|---|---|---|---|
| Week 2 trim, note prompt | 1/3 | 11.5 | 75,049 | from Week 2 |
| trim, note tool | **3/3** | 9.0 | 49,133 | peak 7,945 (no trimming: 77,293 / 16,267) |
| memory tasks, no memory | 2/3 | 6.3 | 32,059 | #16 can't be answered; #15 redid the whole chain (11 steps, 85,646) |
| memory tasks, with memory | **3/3** | 3.0 | 10,727 | session 2 only. #15: 4 steps, 22,759 (−73%). #17: file beat the stale memory in 2 steps |

### What I learned (Week 3)

- **A tool beat a prompt.** Same model (Haiku), same trimming: asking for notes in the system prompt scored 1/3; a `note` tool scored 3/3, with 36% less context and a 51% smaller peak than no trimming. A prompt sentence is advice the model can skip; a tool is an action it can take.
- **Memory saves effort, not just answers.** In task 15, Haiku remembered the whole chain path, not just the total. Session 2 then checked all 8 files in one parallel turn instead of following the chain one file at a time: 4 steps instead of 11, 73% less context.
- **Good memories are self-contained.** Haiku wrote "The user's team calls INC-2039 'the Big Outage'", with the ID and no "it" or "this", so plain keyword search found it.
- **Some facts only exist in memory.** Task 16 can't be answered from the files at all; with memory it passed.
- **The file beat a stale memory.** With "the default port is 9090" planted in the diary, Haiku read the FAQ and answered 8080, adding: "An earlier memory note said 9090, but the file says 8080, so the memory note is out of date." The header that labels memories as notes, not instructions, did its job.
- **Notes cost something when nothing gets trimmed.** With the `note` tool always on, the simple tasks 1–10 took 3 steps instead of 2 and about twice the tokens (~3,300 vs ~1,700), and the long tasks without trimming went from 77,293 to ~82,000 context. Notes only pay off when trimming erases things. Better: offer the tool only when a context policy is on.
- **The model refused to store a false fact.** Asked to remember "the default port is 9090", Haiku read the FAQ, noted the real value (8080) and declined. Good behaviour, but it meant my first version of task 17 never tested a stale memory. Test the failure you care about by planting it directly.

## Week 4: multi-agent

**The question.** Is a team of agents better than one agent? Better how: more accurate, faster, cheaper? Teams are fashionable; this week measures it.

```
single agent:   reads all 40 incident files into ONE chat ──▶ adds up 40 numbers from a very full desk

team:           orchestrator ──delegate──▶ worker 1 (files 1–10)  ┐
                             ──delegate──▶ worker 2 (files 11–20) │ at the same time, each with
                             ──delegate──▶ worker 3 (files 21–30) │ a clean desk, each sending
                             ──delegate──▶ worker 4 (files 31–40) ┘ back a short sticky note
                ◀── combines 4 notes ──▶ answer
```

A worker is `run_agent` again: a fresh chat, the file tools, its own system prompt, and no `delegate` tool (no grandchildren). Its tokens are counted with the orchestrator's, or the team would look cheaper than it is.

Eval tasks 18–20 need all 40 incident reports (about 160k characters):

| Task | Asks | Answer |
|---|---|---|
| 18 | which service had the most total downtime, and how much | search-indexer, 632 (auth-service is close: 613) |
| 19 | how many reports are SEV1 | 18 |
| 20 | who resolved the most incidents | Lena Vogel (8) |

**Steps** (tests in `tests/test_team.py` are the spec; they start red):

| Step | What | Where | Test filter |
|---|---|---|---|
| 1 | `Team.delegate`: run a worker, keep the books on its cost | `agent/team.py` | `-k delegate` |
| 2 | `run_tool_calls`: run one turn's tool calls at the same time, then wire it into `run_agent` | `agent/loop.py` | `-k parallel` |
| 3 | `ORCHESTRATOR_PROMPT` and `WORKER_PROMPT` | `agent/team.py` | `-k prompt` |
| 4 | Run single vs team, fill in the table, write what you learned | `README.md` | none |

```bash
python -m evals.run_evals --tag team                # single agent
python -m evals.run_evals --tag team --team         # orchestrator + workers
python -m evals.run_evals --tag long --team         # a chain: one step depends on the last. Does a team help?
python -m evals.run_evals                           # all 20: nothing else broke? (Step 2 changes the loop)
python scripts/make_big_incidents.py                # extra: 200 files in workspace/incidents-big/
python -m evals.run_evals --tag big                 # extra: single agent, ~400k tokens of reports
python -m evals.run_evals --tag big --team          # extra: the same with a team
```

**Week 4 results, 40 files** (claude-haiku-5-5):

| Run | Score | Steps | Context tokens | Time | Workers | Notes |
|---|---|---|---|---|---|---|
| team tasks, single agent | 3/3 | 3.0 | 81,594 | 11.7s | 0 | peak 79,164 |
| team tasks, team | 3/3 | 3.0 | 95,031 | 12.1s | 4 | workers' tokens included; peak 3,911 |
| team tasks, team + `tally` | 3/3 | 4.0 | 98,958 | 8.9s | 4 | after the big experiment below |
| long tasks (chain), team | 3/3 | 9.0 | 83,152 | 7.9s | 0 | it chose not to delegate. Single-agent baseline: 3/3, 9 steps, ~82k |

The first team run scored 0/3 and 1/3, but not because of teams. Replies were capped at `max_tokens=1024`. Forty `read_file` calls, or four delegate tasks that each listed 10 files, didn't fit. The reply was cut off, and the loop treated the half-written reply as the final answer (`''`). Fix: `max_tokens=4096`, plus an `OutputCutOff` error whenever `stop_reason == "max_tokens"`.

### Extra: the big experiment (200 files)

At 40 files the team was no better, only 16% more expensive. So where does a team start to pay off? `scripts/make_big_incidents.py` writes 200 reports (INC-3001 to INC-3200, about 400k tokens) and prints the answer key. `tests/test_big_incidents.py` checks that key against the files. Tasks 21–23 ask the same three questions over all 200.

| Run | Score | Steps | Context tokens | Est. cost/task* | Time | Biggest call | Workers |
|---|---|---|---|---|---|---|---|
| single agent | 2/3 | 13.0 | 2,179,844 | ~$1.05 | 73.6s | 392,529 | 0 |
| team | 2/3 | 3.3 | 429,521 | ~$0.05 | 23.1s | 9,898 | 10 |
| team + `tally` | **3/3** | 4.7 | 443,399 | ~$0.05 | **17.4s** | 10,245 | 10.3 |

\*Haiku 5.5 charges $0.10 per million input tokens for calls up to 100k, and $0.50 above that. Almost every single-agent call was above 100k, and no team call was. `billed` in the eval counts tokens, not dollars, so it hides this. These costs are estimates from the token counts.

What the logs showed:
- **The single agent's failure (#21) was a crash, not a wrong answer.** It read 20 files per turn. After each batch it rewrote *all* its notes so far into one `note` call, so that reply grew (1.2k, 1.6k, 2.5k, 3.3k output tokens) until it passed 4,096 on step 8. `OutputCutOff` caught it.
- **The team's #21 was actually right.** It answered "2,465 minutes". The grader looked for "2465". Fix: `grade()` drops thousands commas, with tests in `tests/test_grade.py`.
- **The team's #23 was a counting failure.** All 10 workers were perfect: 200/200 lines matched the files. The orchestrator then counted 200 lines in its head, lost the real winner (Jonas Berg, 34) and answered Mei Tanaka (31). It also claimed it had checked the counts, which it never did. It had also ignored the prompt line asking workers for subtotals.
- **The fix was a tool, not a better prompt.** `tally` (orchestrator only) reads every worker answer itself and counts or sums one column in Python. The model only names the columns, so it never re-types 200 lines. It counts each ID once and reports how many unique IDs it saw, so a missing file shows up as "199". Fed the exact notes from the failed run, it gave Jonas Berg 34. Re-run: 3/3.

### What I learned (Week 4)

- **A team doesn't make the model smarter. It keeps every call small.** At 40 files (80k tokens), one agent read everything fine and the team only cost 16% more. At 200 files, the single agent's calls grew to 392k tokens and were re-read every step: about 2.2M tokens and ~$1.05 per task. The team's biggest call was about 10k tokens: ~$0.05 per task, about 20x cheaper, and 4x faster.
- **Faster only when there's real waiting to share.** At 40 files, the team was no faster (12.1s vs 11.7s). The single agent already read all 40 files in one turn, and the team adds steps one after another (plan, workers, combine). At 200 files, the single agent needed 13 steps, so 10 workers at once won clearly.
- **How it split the work:** 4 x 10 files, all in one turn, for 40 files. For 200 files it used 10 ranges of 20 ("INC-3001.md to INC-3020.md") instead of listing 200 paths. No worker skipped a file. On #21, one extra worker ran (11 instead of 10), probably to redo a chunk after a coverage check. I didn't check that log.
- **Chains can't be split, and it knew.** On the follow-up chain (each file names the next), the orchestrator didn't delegate at all: 3/3, same cost as one agent. The prompt's "only delegate when the job has many independent parts" did its job.
- **Workers read well. The boss can't count.** Reading and pulling out facts is a language job: 200/200. Adding up 200 lines is a math job, and the model failed it while claiming it had checked. Give models tools for math (Week 6: code execution).
- **A tool beat a prompt, again.** "Ask workers for subtotals" was ignored. A `tally` tool fixed it. Same lesson as Week 3's `note` tool.
- **Always check why the model stopped.** "No tool call" can mean "done" or "out of room". `max_tokens` cut-offs caused both the 0/3 first run and the single agent's crash.
- **Test the grader too.** One comma made a correct answer look wrong. A grader bug looks exactly like an agent bug (Week 5).
- **The bill to watch is the whole team's.** Workers' tokens are counted with the orchestrator's. And a per-token count isn't the bill: price tiers by call size changed the winner here.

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
