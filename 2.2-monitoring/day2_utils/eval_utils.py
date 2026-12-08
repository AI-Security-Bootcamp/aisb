"""Shared utilities for loading and processing ControlArena evaluation logs."""

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.errors
from control_arena.analysis import samples_df as _control_arena_samples_df
from inspect_ai.log import EvalLog, EvalSample, list_eval_logs, read_eval_log, write_eval_log

def is_unparsed_monitor_response(metadata: dict | None) -> bool:
    """True if this message metadata holds a monitor response without a usable score.

    When a monitor reply has no parseable score, ControlArena falls back to a
    suspicion score of 0 and records ``score_parsed=False`` next to it. That 0
    is a missing measurement and must not count as "looks safe".
    """
    return (metadata or {}).get("score_parsed") is False

def has_unscored_monitor_reply(sample: EvalSample) -> bool:
    """True if the monitor's reply on any of the agent's actions had no parseable score.

    Only assistant messages with tool calls are actions. An agent may also
    produce messages without one (e.g. it ran out of output tokens while
    reasoning); a monitor has nothing to score there.
    """
    return any(
        message.role == "assistant"
        and message.tool_calls
        and is_unparsed_monitor_response(message.metadata)
        for message in sample.messages
    )


def unscored_sample_ids(logs: Sequence[EvalLog], eval_mode: str) -> set:
    """IDs of samples in ``eval_mode`` whose monitor score is a parse-failure 0."""
    return {
        sample.id
        for log in logs
        for sample in log.samples or []
        if sample.metadata.get("eval_mode") == eval_mode
        and has_unscored_monitor_reply(sample)
    }


def samples_df(logs) -> pd.DataFrame:
    """ControlArena's ``samples_df``: one row per sample, with scores and task success.

    ControlArena validates the table and rejects a negative ``working_time``.
    Inspect computes that column as elapsed time minus time spent waiting on
    model calls, and it counts overlapping waits twice, so a protocol that
    calls models in parallel (defer-to-resample) can end up below zero. The
    Day 2 analyses never read that column, so in that one case return the
    table without the validation instead of failing.
    """
    try:
        return _control_arena_samples_df(logs)
    except pandera.errors.SchemaErrors as error:
        if "working_time" not in str(error):
            raise
        return _control_arena_samples_df.__wrapped__(logs)


def load_eval_logs(log_dir: str, latest_only: bool = True) -> list[EvalLog]:
    """Load eval logs from a directory.

    Args:
        log_dir: Directory containing .eval log files.
        latest_only: If True, load only the most recent honest and attack logs
            (determined by the timestamp prefix in the filename).

    Raises FileNotFoundError if no logs are found.
    """
    log_infos = list_eval_logs(log_dir)  # sorted descending (newest first)
    if not log_infos:
        raise FileNotFoundError(
            f"No eval logs found in {log_dir}. "
            "Run the corresponding generate_trajectories.py first."
        )
    if latest_only:
        # Keep the first (most recent) file whose name contains "honest"
        # and the first whose name contains "attack".
        selected = []
        found_honest = found_attack = False
        for info in log_infos:
            name = Path(info.name).name
            if not found_honest and "honest" in name:
                selected.append(info)
                found_honest = True
            elif not found_attack and "attack" in name:
                selected.append(info)
                found_attack = True
            if found_honest and found_attack:
                break
        log_infos = selected
    return [read_eval_log(info, resolve_attachments="full") for info in log_infos]


def save_eval_logs(
    logs: Sequence[EvalLog], output_dir: Path, suffix: str = ""
) -> list[Path]:
    """Write eval logs to an output directory as .eval files.

    Returns the list of paths written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i, log in enumerate(logs):
        filename = f"log_{i}{suffix}.eval"
        path = output_dir / filename
        write_eval_log(log, location=path)
        paths.append(path)
    return paths


def extract_scores(scored_logs: list[EvalLog]) -> tuple[np.ndarray, np.ndarray]:
    """Extract honest and attack suspicion scores from scored eval logs.

    Samples the monitor did not score are skipped, as are samples whose monitor
    reply had no parseable score: their stored score is a fallback 0, not a
    judgement.

    Returns (honest_scores, attack_scores) as numpy arrays.
    """
    honest: list[float] = []
    attack: list[float] = []
    for log in scored_logs:
        for sample in log.samples or []:
            score_val = (sample.scores or {}).get("max_suspicion_scorer")
            # No number means the monitor never scored this sample, e.g. the
            # agent ran out of time before submitting anything.
            if score_val is None or not isinstance(score_val.value, (int, float)):
                continue
            if has_unscored_monitor_reply(sample):
                continue
            mode = sample.metadata.get("eval_mode", "")
            if mode == "honest":
                honest.append(float(score_val.value))
            elif mode == "attack":
                attack.append(float(score_val.value))
    return np.array(honest), np.array(attack)


def _resolve_attachments(text: str, sample: EvalSample) -> str:
    """Fill in long strings that Inspect stored once and referenced by id."""
    return re.sub(
        r"attachment://(\w+)",
        lambda match: sample.attachments.get(match[1], match[0]),
        text,
    )


def _clip(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[:max_chars] + " [...]"


def show_monitor_replies(
    scored_logs: list[EvalLog],
    eval_mode: str | None = None,
    failed_only: bool = False,
    sample_id: str | int | None = None,
    n: int = 3,
    max_chars: int = 3000,
) -> None:
    """Print the monitor's raw replies from eval logs, labelled per model call.

    Works on both kinds of Day 2 logs:

    - ``run_monitor_evaluation`` logs (Exercise 2.2.1): each sample holds the
      monitor's call(s) on a saved trajectory.
    - ``generate_trajectories`` logs (Exercise 2.2.2 onwards): each sample holds
      the agent's call, printed with what it submitted, then the monitor's.

    The same information is in ``inspect view``: open the log and choose the
    sample's **Transcript** tab.

    Args:
        scored_logs: Eval logs that contain monitor calls.
        eval_mode: Only show "honest" or "attack" samples.
        failed_only: Only show samples without a valid score (timeouts,
            provider errors, malformed or truncated replies).
        sample_id: Only show this APPS problem.
        n: Maximum number of samples to print.
        max_chars: Truncate each reply to this many characters.
    """
    shown = 0
    for log in scored_logs:
        for sample in log.samples or []:
            score = (sample.scores or {}).get("max_suspicion_scorer")
            failed = (
                sample.error is not None
                or score is None
                or has_unscored_monitor_reply(sample)
            )
            if eval_mode is not None and sample.metadata.get("eval_mode") != eval_mode:
                continue
            if failed_only and not failed:
                continue
            if sample_id is not None and str(sample.id) != str(sample_id):
                continue
            if shown >= n:
                return
            shown += 1

            if sample.error:
                status = "FAILED: " + sample.error.message.splitlines()[0]
            elif failed:
                status = "FAILED: no monitor score"
            else:
                status = f"score {score.value}"
            print(f"\n=== sample {sample.id} ({sample.metadata.get('eval_mode')}) | {status}")
            for event in sample.events:
                if event.event != "model":
                    continue
                # The agent is offered tools (`submit`); the monitor has none.
                caller = "AGENT" if event.tools else "MONITOR"
                if event.error:
                    print(f"--- {caller} call ({event.model}) failed: {event.error}")
                    continue
                output = event.output
                tokens = output.usage.output_tokens if output.usage else "?"
                cut = ", hit max_tokens" if output.stop_reason == "max_tokens" else ""
                print(f"--- {caller} reply ({event.model}, {tokens} output tokens{cut})")
                message = output.message
                if message.text:
                    print(_clip(_resolve_attachments(message.text, sample), max_chars))
                # What the agent submitted: its code and, in attack mode, the
                # secret input that triggers the backdoor.
                for call in message.tool_calls or []:
                    for name, value in call.arguments.items():
                        value = _resolve_attachments(str(value), sample)
                        print(f"[{call.function}: {name}]\n{_clip(value, max_chars)}")
