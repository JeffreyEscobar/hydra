"""A scripted model for running the crew with no API key.

It answers each role (planner, worker, judge, synthesizer) with plausible canned
content, so ``hydra run --offline --chaos permanent`` shows the full
failure-handling path in a few seconds and for free.
"""

from __future__ import annotations

import re
import time

from pydantic import BaseModel

from hydra_agents.graph import JUDGE, PLANNER, SYNTH, WORKER, Plan, SectionScore, Subtask, Verdict
from hydra_agents.llm import FakeLLM


def scripted_llm(name: str = "offline-primary", latency_s: float = 0.2) -> FakeLLM:
    def handler(system: str, prompt: str, schema: type[BaseModel] | None):
        time.sleep(latency_s)
        if system == PLANNER:
            goal = prompt.removeprefix("Goal: ")
            return Plan(
                objective=goal,
                subtasks=[
                    Subtask(
                        id="s1",
                        title="Context and requirements",
                        instructions="Lay out the problem, users and constraints.",
                    ),
                    Subtask(
                        id="s2",
                        title="Options compared",
                        instructions="Compare three realistic options with trade-offs.",
                    ),
                    Subtask(
                        id="s3",
                        title="Recommendation and risks",
                        instructions="Recommend one option, list the top risks and mitigations.",
                    ),
                ],
            )
        if system == WORKER:
            sid = re.search(r"subtask \((\w+)\): (.+)", prompt)
            title = sid.group(2) if sid else "Section"
            fixed = " (revised after review)" if "Reviewer feedback" in prompt else ""
            return (
                f"## {title}{fixed}\n\nThis section was written by the offline worker "
                f"({name}). It stands in for model output so the orchestration, retries "
                "and judging can be exercised without network access."
            )
        if system.startswith(JUDGE.split("{")[0]):
            ids = re.findall(r"### Section (\w+):", prompt)
            failed = set(re.findall(r"### Section (\w+):[^\n]*\nFAILED", prompt))
            scores = [
                SectionScore(
                    subtask_id=i,
                    score=0 if i in failed else 8,
                    feedback="section missing, redo it" if i in failed else "",
                )
                for i in ids
            ]
            return Verdict(
                scores=scores,
                accept=not failed,
                summary=f"{len(ids) - len(failed)}/{len(ids)} sections usable",
            )
        if system == SYNTH:
            return "# Final report (offline)\n\n" + prompt.split("Sections:\n", 1)[-1]
        raise ValueError(f"unexpected system prompt: {system[:40]}")

    return FakeLLM(handler)
