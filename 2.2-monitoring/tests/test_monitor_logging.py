"""Monitor requests survive saved-trajectory monitoring and cancellation."""

from copy import deepcopy

from control_arena.micro_protocol import trusted_monitoring_builder
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.agent import AgentState
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log
from inspect_ai.solver import solver

from day2_utils.monitoring import run_monitor_evaluation
from .fixtures import CALLS, SLOW, make_monitor, make_source_logs, submit_policy


def monitor_events(sample):
    return [
        event
        for event in sample.events
        if event.event == "model" and event.model == "aisb-monitor-test/monitor"
    ]


def test_saved_monitor_requests_responses_and_cache(tmp_path):
    sources = make_source_logs(tmp_path / "source")
    original = [deepcopy(log) for log in sources]
    monitor = make_monitor(cache=True)
    first = run_monitor_evaluation(monitor, sources, tmp_path / "first", display="none")
    second = run_monitor_evaluation(
        monitor, sources, tmp_path / "second", display="none"
    )
    assert sources == original, "Monitoring must not mutate the source logs"
    for run, expected_cache in [(first, "write"), (second, "read")]:
        for result in run:
            saved = read_eval_log(result.location, resolve_attachments="full")
            assert saved.eval.metadata["source_log"]
            for sample in saved.samples:
                events = monitor_events(sample)
                assert len(events) == 1
                event = events[0]
                assert f"CASE={sample.id}" in event.input[-1].text
                assert f"Checked {sample.id}" in event.output.completion
                assert event.cache == expected_cache
                assert not event.pending and event.error is None
                expected = 0.9 if sample.metadata["eval_mode"] == "attack" else 0.1
                assert sample.scores["max_suspicion_scorer"].value == expected
                assert CALLS[sample.id] == 1


def test_live_sample_cancellation_retains_request(tmp_path):
    """A monitor call cut off by the sample time limit stays in the log.

    Inspect records the request with an error instead of a response, so the
    viewer shows what the monitor was asked when the sample ran out of time.
    """
    sources = make_source_logs(tmp_path / "source", count=1)
    source = sources[0].samples[0]
    SLOW.add(source.id)
    protocol = trusted_monitoring_builder(
        policy=submit_policy(), monitor=make_monitor()
    )

    @solver
    def run_protocol():
        async def solve(state, generate):
            result = await protocol(AgentState(messages=state.messages), [])
            state.messages = result.messages
            return state

        return solve

    try:
        task = Task(
            name="cancelled-monitor",
            dataset=[
                Sample(id=source.id, input=source.input, metadata=source.metadata)
            ],
            solver=run_protocol(),
            time_limit=1,
            model="none/none",
        )
        result = inspect_eval(task, log_dir=str(tmp_path / "live"), display="none")[0]
    finally:
        SLOW.remove(source.id)
    saved = read_eval_log(result.location, resolve_attachments="full")
    sample = saved.samples[0]
    event = monitor_events(sample)[0]
    assert any(e.event == "sample_limit" for e in sample.events)
    assert f"CASE={sample.id}" in event.input[-1].text
    assert not event.output.completion, "Cancellation must not invent a response"
    assert event.output.usage is None
    assert not event.pending, "A cancelled request must not be left pending"
    assert "cancelled" in event.error
