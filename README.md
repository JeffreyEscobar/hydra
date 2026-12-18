# hydra

[![CI](https://github.com/JeffreyEscobar/hydra/actions/workflows/ci.yml/badge.svg)](https://github.com/JeffreyEscobar/hydra/actions/workflows/ci.yml)

A multi-agent pipeline on LangGraph. One agent plans, several work in parallel, one judges the result. The point of the project is what happens when an agent fails, so it ships with a fault injector that breaks workers on command.

![a worker and its fallback both die; the judge sends it back; the report lists the gap](docs/demo.gif)

The recording above is `make demo`: worker `s2` fails on the primary model and on the fallback, twice. The other two workers finish, the judge refuses to accept a run with a missing section, sends `s2` back for a second round, and the final report ships with a "Known gaps" section instead of pretending the run was fine.

```
START -> plan --Send x N--> work (parallel) -> judge --accept--> synthesize -> END
                              ^                  |
                              └── Send(redo) ────┘   only the sections the judge rejected
```

## Quick start

```bash
git clone https://github.com/JeffreyEscobar/hydra.git && cd hydra
make install
make test      # 15 tests, a few seconds, no API key
make demo      # the failure drill above, offline, free
```

A live run calls Claude (`claude-opus-5-5`, with `claude-sonnet-5-5` as the fallback). Sign in with `ant auth login` (or set `ANTHROPIC_API_KEY`), then:

```bash
hydra run "Write a brief on adding semantic search to a help center" --chaos transient
```

A live run of that goal with `--chaos transient` (December 2026): 4 subtasks, all `ok`. `s2` recovered from its two injected failures on the third attempt, and the judge sent `s3` and `s4` back once (scores 6 and 5) before accepting them at 7 and 8. 10 API calls, 90 seconds, about 10.6k input and 13.9k output tokens, roughly $0.32.

## The graph

The planner splits the goal into 2 to 5 independent subtasks. Each one is dispatched with LangGraph's `Send`, so all workers run in the same superstep. The judge scores each section 0 to 10 and either accepts the run or sends the weak sections back with a specific fix. Rounds are capped (default 2). Planner and judge run at `high` effort, workers at `medium`.

## What happens when an agent fails

A worker never raises. It returns `ok`, `degraded` or `failed`, and the graph keeps going.

| Failure | Handling |
|---|---|
| Transient API error (529, rate limit) | Retry with exponential backoff and jitter |
| Hung call | Per-call timeout, counted as a failed attempt |
| Output that is empty or junk | Validation rejects it, which counts as a failure |
| Primary model keeps failing | Fallback model answers; result marked `degraded` |
| Provider down for everyone | A shared circuit breaker opens after N consecutive failures, so workers fail fast instead of piling on |
| Fallback fails too | Section marked `failed`. The judge can never accept a run with a failed section, so it is redone next round |
| Still failing after the last round | The report ships with a "Known gaps" section naming the missing part and the error |
| The judge itself errors | A rule-based verdict takes over, so a finished run is not thrown away |
| Model refuses on safety grounds | Server-side fallback retries on another model inside the same API call |

Every path can be triggered by hand. `--offline` uses a scripted model, so none of this costs anything:

```bash
hydra run --offline --chaos transient                   # s2 fails twice, third attempt works
hydra run --offline --chaos timeout                     # s2 hangs, timeout fires, fallback answers
hydra run --offline --chaos garbage                     # s2 returns junk, validation catches it
hydra run --offline --chaos permanent --kill-fallback   # s2 dies; redo; report lists the gap
```

`--target s1,s3` breaks other workers instead. Each run prints an event timeline and writes `report.md` and a full `trace.json` (every attempt, error, score and redo) to `runs/`.

## Layout

```
src/hydra_agents/graph.py        state, planner, worker, judge and synthesis nodes, routing
src/hydra_agents/resilience.py   retry policy, timeouts, circuit breaker, fault injector
src/hydra_agents/offline.py      scripted model for tests and free drills
src/hydra_agents/llm.py          Claude client: structured output, refusal fallback, token counts
src/hydra_agents/cli.py          `hydra run`
```

The package is `hydra_agents` so it does not collide with Facebook's `hydra-core` config library.

Python 3.11+, LangGraph, Anthropic SDK, Pydantic, Typer, Rich. MIT license.
