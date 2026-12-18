"""Planner -> parallel workers -> judge, built as a LangGraph state machine.

    START -> plan --Send x N--> work (parallel) -> judge --accept--> synthesize -> END
                                   ^                 |
                                   +-- Send(redo) ---+  (only the subtasks the judge rejected)

The planner splits the goal into independent subtasks. Each subtask is fanned
out with ``Send`` so the workers run in the same superstep, in parallel. The
judge scores every section, sends weak or failed ones back with feedback, and
caps the number of rounds so a stubborn failure cannot loop forever.
"""

from __future__ import annotations

import operator
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from hydra_agents.llm import LLM, LLMError
from hydra_agents.resilience import (
    CircuitBreaker,
    FaultInjector,
    InvalidOutput,
    RetryPolicy,
    run_resilient,
)

# ---------------------------------------------------------------- data models


class Subtask(BaseModel):
    id: str = Field(description="Short slug, e.g. 's1'")
    title: str
    instructions: str = Field(description="What this worker must produce, self-contained")


class Plan(BaseModel):
    objective: str
    subtasks: list[Subtask] = Field(description="2-5 independent subtasks")


class SectionScore(BaseModel):
    subtask_id: str
    score: int = Field(description="0-10")
    feedback: str = Field(description="Concrete fix if score < 7, else empty")


class Verdict(BaseModel):
    scores: list[SectionScore]
    accept: bool = Field(description="True only if every section is usable as-is")
    summary: str


Status = Literal["ok", "degraded", "failed"]


class WorkerResult(BaseModel):
    subtask_id: str
    round: int
    status: Status
    output: str
    model: str
    attempts: int
    errors: list[str]
    seconds: float


class CrewState(TypedDict, total=False):
    goal: str
    plan: Plan
    results: Annotated[list[WorkerResult], operator.add]
    verdicts: Annotated[list[Verdict], operator.add]
    events: Annotated[list[dict[str, Any]], operator.add]
    round: int
    final: str
    outcome: str


class WorkerInput(TypedDict):
    goal: str
    subtask: Subtask
    round: int
    feedback: str


def latest_results(state: CrewState) -> dict[str, WorkerResult]:
    out: dict[str, WorkerResult] = {}
    for r in state.get("results", []):
        out[r.subtask_id] = r
    return out


# ---------------------------------------------------------------- config


@dataclass
class CrewConfig:
    llm: LLM
    fallback_llm: LLM | None = None
    policy: RetryPolicy = field(default_factory=RetryPolicy)
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    faults: FaultInjector = field(default_factory=FaultInjector)
    max_rounds: int = 2
    min_output_chars: int = 80
    accept_score: int = 7


PLANNER = (
    "You are the planner in a multi-agent team. Split the goal into 2-5 subtasks that "
    "can run in parallel without seeing each other's output. Each subtask produces one "
    "section of the final deliverable. Make the instructions specific enough that a "
    "worker with no other context can do the job."
)
WORKER = (
    "You are a specialist worker. Produce only your section, in Markdown, starting with "
    "a level-2 heading. Be specific and concrete; prefer numbers, named examples and "
    "trade-offs over general statements. If you got reviewer feedback, fix exactly that."
)
JUDGE = (
    "You are the judge. Score each section 0-10 for correctness, specificity and fit "
    "with the goal. A section marked FAILED has no content and scores 0. Accept the run "
    "only if every section scores at least {accept}. For any lower score, write the one "
    "change that would fix it."
)
SYNTH = (
    "Merge the sections into one coherent Markdown document. Keep the substance, remove "
    "repetition, add a short introduction. If some sections are missing, say in a "
    "'Known gaps' section what is missing and why, rather than inventing content."
)


def _event(node: str, kind: str, **detail: Any) -> dict[str, Any]:
    return {"t": time.time(), "node": node, "kind": kind, **detail}


# ---------------------------------------------------------------- graph


def build_graph(cfg: CrewConfig):
    def plan(state: CrewState) -> CrewState:
        p = cfg.llm.structured(
            system=PLANNER, prompt=f"Goal: {state['goal']}", schema=Plan, effort="high"
        )
        seen: set[str] = set()
        for i, s in enumerate(p.subtasks, start=1):  # make ids unique even if the model repeats
            if s.id in seen or not s.id:
                s.id = f"s{i}"
            seen.add(s.id)
        return {
            "plan": p,
            "round": 1,
            "events": [_event("plan", "planned", subtasks=[s.id for s in p.subtasks])],
        }

    def dispatch(state: CrewState) -> list[Send]:
        return [
            Send("work", WorkerInput(goal=state["goal"], subtask=s, round=1, feedback=""))
            for s in state["plan"].subtasks
        ]

    def work(inp: WorkerInput) -> CrewState:
        sub, started = inp["subtask"], time.perf_counter()
        prompt = (
            f"Overall goal: {inp['goal']}\n\nYour subtask ({sub.id}): {sub.title}\n"
            f"{sub.instructions}"
        )
        if inp["feedback"]:
            prompt += f"\n\nReviewer feedback on your previous draft: {inp['feedback']}"

        def validate(text: str) -> None:
            if len(text.strip()) < cfg.min_output_chars:
                raise InvalidOutput(f"output too short ({len(text.strip())} chars)")

        def attempt(llm: LLM, fallback: bool):
            def run(_: int) -> str:
                cfg.faults.before_call(sub.id, fallback)
                text = llm.text(system=WORKER, prompt=prompt, effort="medium")
                return cfg.faults.corrupt(sub.id, text, fallback)

            return run

        events = [_event("work", "start", subtask=sub.id, round=inp["round"])]
        value, log = run_resilient(
            attempt(cfg.llm, False), cfg.policy, cfg.breaker, validate, label="primary"
        )
        status: Status = "ok"
        if value is None and cfg.fallback_llm is not None:
            events.append(
                _event(
                    "work", "fallback", subtask=sub.id, reason=log[-1].error if log else "unknown"
                )
            )
            value, fb_log = run_resilient(
                attempt(cfg.fallback_llm, True),
                RetryPolicy(
                    attempts=2, timeout_s=cfg.policy.timeout_s, base_delay=cfg.policy.base_delay
                ),
                None,
                validate,
                label="fallback",
            )
            log += fb_log
            status = "degraded"
        if value is None:
            status = "failed"
        for entry in log:
            if entry.error:
                failed = _event(
                    "work",
                    "attempt_failed",
                    subtask=sub.id,
                    attempt=entry.attempt,
                    model=entry.model,
                    error=entry.error,
                )
                failed["t"] = entry.at
                events.append(failed)
        result = WorkerResult(
            subtask_id=sub.id,
            round=inp["round"],
            status=status,
            output=value or "",
            model=log[-1].model if log else "none",
            attempts=len(log),
            errors=[e.error for e in log if e.error],
            seconds=time.perf_counter() - started,
        )
        events.append(
            _event(
                "work", status, subtask=sub.id, attempts=len(log), seconds=round(result.seconds, 2)
            )
        )
        return {"results": [result], "events": events}

    def judge(state: CrewState) -> CrewState:
        results = latest_results(state)
        sections = []
        for s in state["plan"].subtasks:
            r = results.get(s.id)
            body = r.output if r and r.status != "failed" else "FAILED: worker produced nothing"
            sections.append(f"### Section {s.id}: {s.title}\n{body}")
        try:
            verdict = cfg.llm.structured(
                system=JUDGE.format(accept=cfg.accept_score),
                effort="high",
                schema=Verdict,
                prompt=f"Goal: {state['goal']}\n\n" + "\n\n".join(sections),
            )
        except LLMError as exc:
            # A broken judge must not sink a finished run: fall back to a rule-based verdict.
            verdict = Verdict(
                scores=[
                    SectionScore(
                        subtask_id=sid,
                        score=0 if r.status == "failed" else 7,
                        feedback="worker failed" if r.status == "failed" else "",
                    )
                    for sid, r in results.items()
                ],
                accept=all(r.status != "failed" for r in results.values()),
                summary=f"judge unavailable ({exc}); rule-based verdict",
            )
        # Hard rule on top of the model's opinion: a failed section can never be accepted.
        if any(r.status == "failed" for r in results.values()):
            verdict.accept = False
        return {
            "verdicts": [verdict],
            "events": [
                _event(
                    "judge",
                    "verdict",
                    round=state["round"],
                    accept=verdict.accept,
                    scores={s.subtask_id: s.score for s in verdict.scores},
                )
            ],
        }

    def route_after_judge(state: CrewState) -> list[Send] | str:
        verdict = state["verdicts"][-1]
        if verdict.accept or state["round"] >= cfg.max_rounds:
            return "synthesize"
        results = latest_results(state)
        feedback = {s.subtask_id: s.feedback for s in verdict.scores}
        redo = [
            s
            for s in state["plan"].subtasks
            if results.get(s.id) is None
            or results[s.id].status == "failed"
            or next((x.score for x in verdict.scores if x.subtask_id == s.id), cfg.accept_score)
            < cfg.accept_score
        ]
        if not redo:
            return "synthesize"
        nxt = state["round"] + 1
        return [Send("bump_round", {"redo": [s.id for s in redo], "round": nxt})] + [
            Send(
                "work",
                WorkerInput(
                    goal=state["goal"],
                    subtask=s,
                    round=nxt,
                    feedback=feedback.get(s.id, "") or "previous attempt failed",
                ),
            )
            for s in redo
        ]

    def bump_round(inp: dict[str, Any]) -> CrewState:
        return {
            "round": inp["round"],
            "events": [_event("judge", "redo", subtasks=inp["redo"], round=inp["round"])],
        }

    def synthesize(state: CrewState) -> CrewState:
        results = latest_results(state)
        ok = [
            results[s.id]
            for s in state["plan"].subtasks
            if s.id in results and results[s.id].status != "failed"
        ]
        missing = [
            s
            for s in state["plan"].subtasks
            if s.id not in results or results[s.id].status == "failed"
        ]

        def why(sid: str) -> str:
            return "; ".join(results[sid].errors[-2:]) if sid in results else "never ran"

        notes = "\n".join(f"- {s.id} ({s.title}): {why(s.id)}" for s in missing)
        outcome = "complete" if not missing else ("degraded" if ok else "failed")
        if not ok:
            return {
                "final": "No section succeeded.\n\n" + notes,
                "outcome": outcome,
                "events": [_event("synthesize", outcome)],
            }
        body = "\n\n".join(r.output for r in ok)
        prompt = f"Goal: {state['goal']}\n\nSections:\n{body}"
        if missing:
            prompt += f"\n\nMissing sections (workers failed):\n{notes}"
        try:
            final = cfg.llm.text(system=SYNTH, prompt=prompt, effort="medium")
        except LLMError:
            final = body
        if missing and "Known gaps" not in final:
            # Don't rely on the model to admit what is missing.
            final += "\n\n## Known gaps\n" + notes
        return {"final": final, "outcome": outcome, "events": [_event("synthesize", outcome)]}

    g = StateGraph(CrewState)
    g.add_node("plan", plan)
    g.add_node("work", work)  # type: ignore[arg-type]  # fed by Send, not by state
    g.add_node("judge", judge)
    g.add_node("bump_round", bump_round)  # type: ignore[arg-type]
    g.add_node("synthesize", synthesize)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", dispatch, ["work"])
    g.add_edge("work", "judge")
    g.add_edge("bump_round", "judge")
    g.add_conditional_edges("judge", route_after_judge, ["work", "bump_round", "synthesize"])
    g.add_edge("synthesize", END)
    return g.compile()


def run_crew(goal: str, cfg: CrewConfig) -> CrewState:
    graph = build_graph(cfg)
    return graph.invoke({"goal": goal}, {"recursion_limit": 50})
