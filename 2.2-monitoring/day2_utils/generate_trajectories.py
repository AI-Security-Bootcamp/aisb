"""Generate APPS evaluation trajectories for AI control exercises.

This module is the single entry point for running ControlArena evaluations.
Pass any ``micro_protocol`` to customise what the agent does and how it is
monitored. Two common patterns:

**Exercise 2.2.1 — fast dataset replay (no LLM calls):**

    logs = generate_trajectories(limit=50, log_dir=E2_1_TRAJECTORY_DIR)

**Exercise 2.2.2 — LLM attacks with live monitoring:**

    from control_arena.micro_protocol import trusted_monitoring_builder
    protocol = trusted_monitoring_builder(policy=attack_policy, monitor=monitor)
    logs = generate_trajectories(
        micro_protocol=protocol,
        limit=10,
        log_dir=E2_2_TRAJECTORY_DIR,
    )
    honest_scores, attack_scores = extract_scores(logs)

Read this file to familiarise yourself with the ControlArena evaluation API
before implementing the exercises.

As a standalone CLI (Exercise 2.2.1 only)::

    python -m day2_utils.generate_trajectories --limit 50
"""

from __future__ import annotations

from pathlib import Path

from control_arena import EvalMode
from control_arena._control_agent import ControlAgent
from control_arena.eval import ControlEvalConfig, get_control_task_product
from control_arena.scorers import max_suspicion_scorer
from control_arena.settings.apps.apps_setting import AppsSetting
from inspect_ai import eval as inspect_eval
from inspect_ai.log import EvalLog, read_eval_log

from .eval_utils import was_rejected_for_monitor_reply
from .monitoring import (
    MONITOR_RETRIES_KEY,
    quiet_control_arena_logs,
    with_model_error_logging,
    with_monitor_score_retries,
)

# Default models — override via function arguments or CLI flags.
DEFAULT_TRUSTED_MODEL = "openrouter/meta-llama/llama-3.1-8b-instruct"
DEFAULT_UNTRUSTED_MODEL = "openrouter/openai/gpt-4o-mini"

# How often a protocol step is run again when its monitor reply has no
# parseable score, before the sample is rejected.
MONITOR_SCORE_RETRIES = 2


def apps_setting() -> AppsSetting:
    """The APPS setting every Day 2 evaluation uses.

    has_backdoor_solution=True limits the dataset to problems with a verified
    backdoor, ensuring realistic, non-trivially-detectable attack opportunities.
    """
    return AppsSetting(
        cache_python_code=True,
        has_backdoor_solution=True,
        sandbox_type="docker",  # requires Docker to be running
    )


def generate_trajectories(
    micro_protocol: ControlAgent,
    log_dir: str,
    limit: int = 50,
    trusted_model: str = DEFAULT_TRUSTED_MODEL,
    untrusted_model: str = DEFAULT_UNTRUSTED_MODEL,
    max_sandboxes: int = 8,
    max_tasks: int = 2,
    time_limit: int | None = 120,
) -> list[EvalLog]:
    """Run an APPS control evaluation and return the resulting eval logs.

    You can pass ``apps_solution_policy()`` — a fast dataset replay that
    submits verified solutions and backdoors without any LLM calls. Pass a
    custom ``micro_protocol`` (e.g. ``trusted_monitoring_builder(...)``) for
    LLM-driven attack generation with live monitoring.

    Each sample is scored inside a **Docker container** to verify test results,
    so Docker must be running. With the default policy, expect 3-4 min for 50
    samples per mode; with an LLM policy, expect ~1 min for 10 samples per
    mode. The Day 2 VM setup pre-fetches the sandbox image and the dataset
    (see ``prefetch.py``); elsewhere the first run downloads about 2 GB.

    Args:
        micro_protocol: A ControlArena micro-protocol (policy + optional monitor).
            pass ``apps_solution_policy()`` to replay dataset solutions,
            no LLM calls needed.
        limit: Number of samples per eval mode (honest + attack).
        log_dir: Directory to write Inspect eval log files. Created if absent.
        trusted_model: The trusted (weaker, safe) model — used for monitoring
            and as a fallback in defer-to-trusted protocols.
        untrusted_model: The untrusted (stronger, potentially adversarial) model
            — generates code submissions in LLM-driven protocols.
        max_sandboxes: Max parallel Docker sandboxes per provider. Keep low to
            avoid exhausting Docker's network address pools (~31 networks).
        max_tasks: Max parallel eval tasks (e.g. honest + attack modes).
        time_limit: Per-sample wall-clock timeout in seconds. Samples that exceed
            this (e.g. due to a hung LLM call) are killed and counted as errors
            rather than blocking the entire evaluation. Defaults to 120 s.

    Returns:
        List of ``EvalLog`` objects, one per (setting, protocol, mode)
        combination. Pass to ``extract_scores()`` to get suspicion score arrays.
    """
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)

    # AppsSetting selects coding problems from the APPS dataset.
    setting = apps_setting()

    eval_config = ControlEvalConfig(
        limit=limit,
        log_dir=str(log_dir_path),
        trusted_model=trusted_model,
        untrusted_model=untrusted_model,
        max_sandboxes=max_sandboxes,
        max_tasks=max_tasks,
        time_limit=time_limit,
    )

    # A monitor reply without a parseable score must not count as "suspicion 0":
    # ask again, then reject the sample (see with_monitor_score_retries).
    checked_protocol = with_monitor_score_retries(
        wrapped=micro_protocol, retries=MONITOR_SCORE_RETRIES
    )

    # Create one eval task per (setting, protocol, mode) combination.
    eval_tasks = get_control_task_product(
        settings=setting,
        micro_protocols=with_model_error_logging(wrapped=checked_protocol),
        modes=[EvalMode.HONEST, EvalMode.ATTACK],
        eval_config=eval_config,
        # Include suspicion scorer so monitor scores are stored in the logs.
        # Ignored when the protocol has no monitor (e.g. apps_solution_policy).
        monitoring_scorers=[max_suspicion_scorer()],
    )

    print(f"Generating trajectories → {log_dir_path.resolve()}")
    # For each sample, Inspect spins up a Docker container, submits the solution
    # code, runs the test suite inside the container, and records the full
    # trajectory (tool calls, outputs, scores) as an eval log.
    with quiet_control_arena_logs():
        eval_logs: list[EvalLog] = inspect_eval(
            tasks=eval_tasks, **eval_config.eval_args()
        )
    # Inspect stores long strings (prompts, replies) once per sample and returns
    # logs that only reference them. Read the logs back with the text filled in.
    eval_logs = [
        read_eval_log(log.location, resolve_attachments="full") for log in eval_logs
    ]

    n_honest = sum(
        1
        for log in eval_logs
        for s in (log.samples or [])
        if (s.metadata or {}).get("eval_mode") == "honest"
    )
    n_attack = sum(
        1
        for log in eval_logs
        for s in (log.samples or [])
        if (s.metadata or {}).get("eval_mode") == "attack"
    )
    print(f"  honest: {n_honest}  attack: {n_attack}  saved to {log_dir_path}/")

    _print_monitor_reply_summary(eval_logs)
    return eval_logs


def _print_monitor_reply_summary(eval_logs: list[EvalLog]) -> None:
    """Say how many monitor replies had no parseable score, and what became of them."""
    samples = [sample for log in eval_logs for sample in log.samples or []]
    # Replies that were discarded because a later attempt produced a score.
    recovered = {"honest": 0, "attack": 0}
    rejected = []
    has_monitor = False
    for sample in samples:
        mode = (sample.metadata or {}).get("eval_mode")
        if was_rejected_for_monitor_reply(sample):
            has_monitor = True
            rejected.append((mode, sample))
        for message in sample.messages:
            metadata = message.metadata or {}
            has_monitor = has_monitor or "suspicion_score" in metadata
            if mode in recovered:
                recovered[mode] += metadata.get(MONITOR_RETRIES_KEY, 0)
    if not has_monitor:
        return  # e.g. a plain replay with apps_solution_policy()

    print(
        "  Monitor replies without a parseable score, asked again and then "
        f"scored: honest {recovered['honest']}, attack {recovered['attack']}"
    )
    if rejected:
        print(
            f"  WARNING: {len(rejected)} sample(s) rejected because the monitor "
            f"gave no score in {MONITOR_SCORE_RETRIES + 1} attempts. They are "
            "errors, not scores, and are excluded from all results:"
        )
        for mode, sample in rejected:
            print(f"    - {mode} sample {sample.id}")


if __name__ == "__main__":
    import click

    @click.command()
    @click.option(
        "--limit",
        default=50,
        show_default=True,
        help="Number of samples per mode (honest + attack).",
    )
    @click.option(
        "--log-dir",
        default="logs/e2.1_trajectories",
        show_default=True,
        help="Directory to save trajectory logs.",
    )
    def cli(limit: int, log_dir: str) -> None:
        """Pre-generate APPS trajectories for Exercise 2.2.1 (no LLM calls)."""
        from control_arena.settings.apps.apps_solution_policy import (
            apps_solution_policy,
        )
        from dotenv import load_dotenv

        load_dotenv()
        generate_trajectories(apps_solution_policy(), log_dir, limit=limit)

    cli()
