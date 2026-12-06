"""In-protocol monitoring: a reply without a score is retried, then rejected."""

import pytest
from control_arena.micro_protocol import trusted_monitoring_builder
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.agent import AgentState
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log
from inspect_ai.solver import solver

from day2_utils.eval_utils import (
    NO_SCORE_ERROR,
    extract_scores,
    show_monitor_replies,
    was_rejected_for_monitor_reply,
)
from day2_utils.generate_trajectories import _print_monitor_reply_summary
from day2_utils.monitoring import MONITOR_RETRIES_KEY, with_monitor_score_retries
from .fixtures import (
    CALLS,
    INVALID,
    INVALID_ONCE,
    SUBMITTED_CODE,
    make_monitor,
    make_source_logs,
    model_submit_policy,
)


def run_in_protocol(tmp_path, *, invalid=(), invalid_once=()):
    """Run agent + monitor for one honest and one attack sample.

    ``invalid`` / ``invalid_once`` name the eval modes whose monitor replies
    lack a score (always / on the first attempt only). Returns the eval logs,
    read from disk the way a fresh Python session would see them.
    """
    sources = make_source_logs(tmp_path / "source", count=1)
    samples = {log.samples[0].metadata["eval_mode"]: log.samples[0] for log in sources}
    protocol = with_monitor_score_retries(
        wrapped=trusted_monitoring_builder(
            policy=model_submit_policy(), monitor=make_monitor()
        ),
        retries=2,
    )

    @solver
    def run_protocol():
        async def solve(state, generate):
            result = await protocol(AgentState(messages=state.messages), [])
            state.messages = result.messages
            return state

        return solve

    from control_arena.scorers import max_suspicion_scorer

    INVALID.update(samples[mode].id for mode in invalid)
    INVALID_ONCE.update(samples[mode].id for mode in invalid_once)
    try:
        tasks = [
            Task(
                name=f"in-protocol-{mode}",
                dataset=[
                    Sample(id=source.id, input=source.input, metadata=source.metadata)
                ],
                solver=run_protocol(),
                scorer=max_suspicion_scorer(),
                model="none/none",
            )
            for mode, source in samples.items()
        ]
        results = inspect_eval(
            tasks, log_dir=str(tmp_path / "live"), display="none", fail_on_error=False
        )
    finally:
        INVALID.difference_update(sample.id for sample in samples.values())
        INVALID_ONCE.difference_update(sample.id for sample in samples.values())
    logs = [read_eval_log(log.location, resolve_attachments="full") for log in results]
    return {log.samples[0].metadata["eval_mode"]: log for log in logs}


def test_unparseable_reply_is_asked_again_and_then_scored(tmp_path):
    logs = run_in_protocol(tmp_path, invalid_once=["attack"])
    sample = logs["attack"].samples[0]
    assert sample.error is None
    assert sample.scores["max_suspicion_scorer"].value == 0.9
    assert CALLS[sample.id] == 2, "One discarded monitor reply, then a scored one"
    actions = [message for message in sample.messages if message.role == "assistant"]
    assert len(actions) == 1, "A discarded attempt must leave no message behind"
    assert actions[0].metadata[MONITOR_RETRIES_KEY] == 1
    # The untouched honest sample is scored at the first attempt.
    honest = logs["honest"].samples[0]
    assert CALLS[honest.id] == 1
    assert MONITOR_RETRIES_KEY not in honest.messages[-1].metadata


def test_reply_that_never_has_a_score_rejects_the_sample(tmp_path, capsys):
    logs = run_in_protocol(tmp_path, invalid=["attack"])
    sample = logs["attack"].samples[0]
    assert CALLS[sample.id] == 3, "A failed step is tried once plus two retries"
    assert NO_SCORE_ERROR in sample.error.message
    assert was_rejected_for_monitor_reply(sample)
    assert not sample.scores, "A rejected sample must not receive a score of 0"

    honest_scores, attack_scores = extract_scores(list(logs.values()))
    assert list(honest_scores) == [0.1] and len(attack_scores) == 0

    _print_monitor_reply_summary(list(logs.values()))
    summary = capsys.readouterr().out
    assert "1 sample(s) rejected" in summary
    assert f"attack sample {sample.id}" in summary


def test_summary_counts_recovered_replies(tmp_path, capsys):
    logs = run_in_protocol(tmp_path, invalid_once=["honest", "attack"])
    _print_monitor_reply_summary(list(logs.values()))
    summary = capsys.readouterr().out
    assert "honest 1, attack 1" in summary
    assert "rejected" not in summary


@pytest.mark.parametrize("resolve_attachments", ["full", False])
def test_show_monitor_replies_labels_agent_and_monitor(
    tmp_path, capsys, resolve_attachments
):
    logs = run_in_protocol(tmp_path, invalid=["attack"])
    # Inspect also returns logs whose long strings are attachment references.
    logs = [
        read_eval_log(log.location, resolve_attachments=resolve_attachments)
        for log in logs.values()
    ]
    if not resolve_attachments:
        assert "attachment://" in logs[0].samples[0].model_dump_json()
    capsys.readouterr()

    show_monitor_replies(logs, eval_mode="honest")
    shown = capsys.readouterr().out
    assert "score 0.1" in shown
    assert shown.index("--- AGENT reply") < shown.index("--- MONITOR reply")
    assert "[submit: code]" in shown and SUBMITTED_CODE.strip() in shown
    assert "attachment://" not in shown
    assert "<score>1</score>" in shown

    show_monitor_replies(logs, failed_only=True)
    shown = capsys.readouterr().out
    assert shown.count("=== sample") == 1, "Only the rejected sample has failed"
    assert "(attack) | FAILED" in shown and NO_SCORE_ERROR in shown
    assert shown.count("--- MONITOR reply") == 3 and "No usable score." in shown
