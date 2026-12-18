from __future__ import annotations

import json
import time
from pathlib import Path
from typing import get_args

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from hydra_agents.graph import CrewConfig, latest_results, run_crew
from hydra_agents.llm import LLM
from hydra_agents.resilience import CircuitBreaker, FaultInjector, FaultMode, RetryPolicy

app = typer.Typer(
    help="hydra: planner, parallel workers and a judge, built on LangGraph.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def main() -> None:
    """Keep ``run`` as a named subcommand (Typer folds a lone command into the root)."""


DEFAULT_GOAL = (
    "Write a one-page technical brief on how a 20-person startup should add "
    "semantic search to its help center."
)


@app.command()
def run(
    goal: str = typer.Argument(DEFAULT_GOAL),
    chaos: str = typer.Option("none", help="none | transient | permanent | timeout | garbage"),
    target: str = typer.Option("s2", help="Comma-separated subtask ids to break"),
    kill_fallback: bool = typer.Option(False, help="Break the fallback model too"),
    offline: bool = typer.Option(False, help="Scripted model, no API key, no cost"),
    max_rounds: int = typer.Option(2),
    timeout_s: float = typer.Option(120.0, help="Per-call timeout"),
    out_dir: Path = typer.Option(Path("runs"), help="Where trace.json and report.md go"),
) -> None:
    """Run the crew on a goal, optionally breaking workers on purpose."""
    llm: LLM
    fallback: LLM
    if offline:
        from hydra_agents.offline import scripted_llm

        llm, fallback = scripted_llm("primary"), scripted_llm("fallback")
        timeout_s = min(timeout_s, 2.0)
    else:
        from hydra_agents.llm import ClaudeLLM

        llm, fallback = ClaudeLLM("claude-opus-5-5"), ClaudeLLM("claude-sonnet-5-5")
    if chaos not in get_args(FaultMode):
        raise typer.BadParameter(f"chaos must be one of {get_args(FaultMode)}")
    faults = FaultInjector(
        mode=chaos,  # type: ignore[arg-type]  # validated above
        targets={t.strip() for t in target.split(",") if t.strip()},
        times=2,
        hang_s=timeout_s + 1,
        also_fallback=kill_fallback,
    )
    cfg = CrewConfig(
        llm=llm,
        fallback_llm=fallback,
        faults=faults,
        max_rounds=max_rounds,
        policy=RetryPolicy(attempts=3, base_delay=0.2 if offline else 1.0, timeout_s=timeout_s),
        breaker=CircuitBreaker(threshold=6, cooldown_s=30),
    )
    started = time.time()
    with console.status("crew working"):
        state = run_crew(goal, cfg)

    table = Table(title="Event timeline")
    for col in ("+s", "node", "event", "detail"):
        table.add_column(col)
    for e in sorted(state["events"], key=lambda e: e["t"]):
        detail = {k: v for k, v in e.items() if k not in {"t", "node", "kind"}}
        style = {
            "failed": "red",
            "attempt_failed": "red",
            "fallback": "yellow",
            "degraded": "yellow",
            "redo": "yellow",
            "ok": "green",
        }.get(e["kind"], "")
        table.add_row(
            f"{e['t'] - started:5.1f}",
            e["node"],
            f"[{style}]{e['kind']}[/]" if style else e["kind"],
            " ".join(f"{k}={v}" for k, v in detail.items()),
        )
    console.print(table)

    results = latest_results(state)
    summary = Table(title="Final status per subtask")
    for col in ("subtask", "status", "model", "attempts", "round"):
        summary.add_column(col)
    for sid, r in results.items():
        summary.add_row(sid, r.status, r.model, str(r.attempts), str(r.round))
    console.print(summary)
    console.print(
        f"[bold]Outcome:[/] {state['outcome']}  |  judge rounds: {len(state['verdicts'])}"
        f"  |  API calls made: primary {llm.usage.calls}, fallback {fallback.usage.calls}"
    )

    run_dir = out_dir / time.strftime("crew-%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.md").write_text(state["final"], encoding="utf-8")
    (run_dir / "trace.json").write_text(
        json.dumps(
            {
                "goal": goal,
                "outcome": state["outcome"],
                "events": state["events"],
                "results": [r.model_dump() for r in state["results"]],
                "verdicts": [v.model_dump() for v in state["verdicts"]],
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    console.print(f"report and trace saved to {run_dir}")
    if not offline:
        console.print(Markdown(state["final"]))


if __name__ == "__main__":
    app()
