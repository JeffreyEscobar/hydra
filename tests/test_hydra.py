import pytest

from hydra_agents.graph import CrewConfig, latest_results, run_crew
from hydra_agents.llm import LLMError
from hydra_agents.offline import scripted_llm
from hydra_agents.resilience import (
    CircuitBreaker,
    CircuitOpen,
    FaultInjector,
    RetryPolicy,
    run_resilient,
)

FAST = RetryPolicy(attempts=3, base_delay=0.0, timeout_s=2.0)


def cfg(**kw):
    defaults = dict(
        llm=scripted_llm("primary", 0),
        fallback_llm=scripted_llm("fallback", 0),
        policy=FAST,
        breaker=CircuitBreaker(threshold=100),
    )
    defaults.update(kw)
    return CrewConfig(**defaults)


def statuses(state):
    return {k: v.status for k, v in latest_results(state).items()}


def test_happy_path_runs_workers_and_accepts_in_one_round():
    state = run_crew("goal", cfg())
    assert statuses(state) == {"s1": "ok", "s2": "ok", "s3": "ok"}
    assert state["outcome"] == "complete"
    assert len(state["verdicts"]) == 1 and state["verdicts"][0].accept


def test_workers_run_in_parallel():
    import time

    started = time.perf_counter()
    run_crew("goal", cfg(llm=scripted_llm("primary", 0.4)))
    # plan + 3 workers + judge + synth = 6 calls; sequential would take ~2.4s
    assert time.perf_counter() - started < 2.2


def test_transient_failure_is_retried():
    state = run_crew("goal", cfg(faults=FaultInjector("transient", {"s2"}, times=2)))
    r = latest_results(state)["s2"]
    assert r.status == "ok" and r.attempts == 3 and len(r.errors) == 2


def test_permanent_failure_uses_fallback_model():
    state = run_crew("goal", cfg(faults=FaultInjector("permanent", {"s2"})))
    r = latest_results(state)["s2"]
    assert r.status == "degraded" and r.model == "fallback"
    assert state["outcome"] == "complete"


def test_garbage_output_fails_validation():
    state = run_crew("goal", cfg(faults=FaultInjector("garbage", {"s1"})))
    r = latest_results(state)["s1"]
    assert r.status == "degraded"
    assert any("too short" in e for e in r.errors)


def test_timeout_is_enforced():
    policy = RetryPolicy(attempts=1, base_delay=0, timeout_s=0.3)
    state = run_crew(
        "goal", cfg(policy=policy, faults=FaultInjector("timeout", {"s3"}, hang_s=1.0))
    )
    r = latest_results(state)["s3"]
    assert any("StepTimeout" in e for e in r.errors)
    assert r.status == "degraded"


def test_total_failure_is_redone_then_reported_as_gap():
    faults = FaultInjector("permanent", {"s2"}, also_fallback=True)
    state = run_crew("goal", cfg(faults=faults, max_rounds=2))
    assert statuses(state)["s2"] == "failed"
    assert latest_results(state)["s2"].round == 2  # judge sent it back once
    assert len(state["verdicts"]) == 2 and not state["verdicts"][-1].accept
    assert state["outcome"] == "degraded"
    kinds = [e["kind"] for e in state["events"]]
    assert "redo" in kinds and "fallback" in kinds
    assert "## Known gaps" in state["final"] and "s2" in state["final"].split("## Known gaps")[1]


def test_broken_judge_falls_back_to_rules():
    base = scripted_llm("primary", 0)
    inner = base.handler

    def handler(system, prompt, schema):
        if system.startswith("You are the judge"):
            raise LLMError("judge down")
        return inner(system, prompt, schema)

    base.handler = handler
    state = run_crew("goal", cfg(llm=base))
    assert state["outcome"] == "complete"
    assert "rule-based" in state["verdicts"][0].summary


def test_circuit_breaker_opens_and_half_opens():
    now = [0.0]
    br = CircuitBreaker(threshold=2, cooldown_s=10, clock=lambda: now[0])
    br.record_failure()
    br.record_failure()
    with pytest.raises(CircuitOpen):
        br.before_call()
    now[0] = 11
    assert br.state == "half_open"
    br.before_call()
    br.record_success()
    assert br.state == "closed"


def test_open_circuit_fails_fast_without_retries():
    br = CircuitBreaker(threshold=1, cooldown_s=60)
    br.record_failure()
    calls = []
    value, log = run_resilient(lambda a: calls.append(a), FAST, br)
    assert value is None and calls == [] and len(log) == 1


def test_cli_run_subcommand(tmp_path):
    from typer.testing import CliRunner

    from hydra_agents.cli import app

    result = CliRunner().invoke(
        app, ["run", "a custom goal", "--offline", "--out-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert "Outcome: complete" in result.output
    trace = next(tmp_path.glob("crew-*/trace.json")).read_text()
    assert '"goal": "a custom goal"' in trace
