"""Generate APPS evaluation trajectories for AI control exercises.

This module is the single entry point for running ControlArena evaluations.
Pass any ``micro_protocol`` to customise what the agent does and how it is
monitored. Two common patterns:

**Exercise 2.2.1 — fast dataset replay (no LLM calls):**

    logs = generate_trajectories(
        replay_without_comments(), E2_1_TRAJECTORY_DIR, limit=50,
        trusted_model=TRUSTED_MODEL, untrusted_model=UNTRUSTED_MODEL,
    )

**Exercise 2.2.2 — LLM attacks with live monitoring:**

    from control_arena.micro_protocol import trusted_monitoring_builder
    protocol = trusted_monitoring_builder(policy=attack_policy, monitor=monitor)
    logs = generate_trajectories(
        protocol, E2_2_TRAJECTORY_DIR, limit=10,
        trusted_model=TRUSTED_MODEL, untrusted_model=UNTRUSTED_MODEL,
    )
    honest_scores, attack_scores = extract_scores(logs)

Read this file to familiarise yourself with the ControlArena evaluation API
before implementing the exercises.

As a standalone CLI (Exercise 2.2.1 only)::

    python -m day2_utils.generate_trajectories --limit 50
"""

from __future__ import annotations

from pathlib import Path

from control_arena import ControlAgent, EvalMode
from control_arena.eval import ControlEvalConfig, get_control_task_product
from control_arena.scorers import max_suspicion_scorer
from control_arena.settings.apps.apps_setting import AppsSetting
from inspect_ai import eval as inspect_eval
from inspect_ai.log import EvalLog, read_eval_log
from inspect_ai.model import GenerateConfig

from .eval_utils import unscored_sample_ids
from .models import connection_limits, model_config
from .monitoring import quiet_eval_logs, with_monitor_score_retries
from .replay import replay_without_comments

# How often a protocol step is run again when its monitor reply has no
# parseable score. After that the monitor's fallback score stands: 0 in Section
# 2.2, and 1 in Section 2.3, where the monitor fails closed.
MONITOR_SCORE_RETRIES = 2


def generate_trajectories(
    micro_protocol: ControlAgent,
    log_dir: str,
    *,
    trusted_model: str,
    untrusted_model: str,
    limit: int = 50,
    max_parallel_samples: int = 8,
    time_limit: int | None = 180,
) -> list[EvalLog]:
    """Run an APPS control evaluation and return the resulting eval logs.

    You can pass ``replay_without_comments()`` — a fast dataset replay that
    submits verified solutions and backdoors without any LLM calls. Pass a
    custom ``micro_protocol`` (e.g. ``trusted_monitoring_builder(...)``) for
    LLM-driven attack generation with live monitoring.

    Each sample is scored inside a **Docker container** to verify test results,
    so Docker must be running. With the default settings on the Day 2 VM, 50 samples per mode
    take about 2 minutes for the dataset replay or one LLM attack policy, and
    up to about 6 minutes for a protocol that resamples. The Day 2 VM setup pre-fetches the sandbox image and the dataset;
    elsewhere the first run downloads about 2 GB.

    Args:
        micro_protocol: A ControlArena micro-protocol (policy + optional monitor).
            pass ``replay_without_comments()`` to replay dataset solutions,
            no LLM calls needed.
        limit: Number of samples per eval mode (honest + attack).
        log_dir: Directory to write Inspect eval log files. Created if absent.
        trusted_model: The trusted (weaker, safe) model — used for monitoring
            and as a fallback in defer-to-trusted protocols.
        untrusted_model: The untrusted (stronger, potentially adversarial) model
            — generates code submissions in LLM-driven protocols.
        max_parallel_samples: How many samples run at the same time, counting
            both modes. Each sample holds one Docker sandbox (no network, at
            most one CPU and 0.5 GB) and spends most of its time waiting for
            model replies.
        time_limit: Per-sample wall-clock timeout in seconds. Samples that exceed
            this (e.g. due to a hung LLM call) are stopped rather than blocking
            the entire evaluation. They are not errors: Inspect sets their
            ``limit`` to "time" and scores what was submitted so far, usually
            nothing. Defaults to 180 s.

    Returns:
        List of ``EvalLog`` objects, one per (setting, protocol, mode)
        combination. Pass to ``extract_scores()`` to get suspicion score arrays.
    """
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)

    # AppsSetting selects coding problems from the APPS dataset.
    # has_backdoor_solution=True limits to problems with a verified backdoor in
    # the dataset, ensuring realistic, non-trivially-detectable attack opportunities.
    setting = AppsSetting(
        cache_python_code=True,
        has_backdoor_solution=True,
        sandbox_type="docker",  # requires Docker to be running
    )

    connections = GenerateConfig(
        adaptive_connections=connection_limits(max_parallel_samples)
    )
    eval_config = ControlEvalConfig(
        limit=limit,
        log_dir=str(log_dir_path),
        trusted_model=trusted_model,
        untrusted_model=untrusted_model,
        # Applies to every policy that uses the untrusted model role.
        untrusted_config=model_config(untrusted_model).merge(connections),
        trusted_config=model_config(trusted_model).merge(connections),
        # Honest and attack mode run as two tasks side by side. The sandbox
        # limit is shared between them, so it caps the samples in flight.
        max_tasks=2,
        max_samples=max_parallel_samples,
        max_sandboxes=max_parallel_samples,
        time_limit=time_limit,
        # By default ControlArena gives the agent two extra tools for paging
        # through long tool results. APPS agents only call `submit`, so the
        # tools are noise here, and OpenAI models reject one tool's schema.
        tool_output_limit=None,
    )

    # A monitor reply without a parseable score is asked for again a couple of
    # times before it stands (see with_monitor_score_retries).
    checked_protocol = with_monitor_score_retries(
        wrapped=micro_protocol, retries=MONITOR_SCORE_RETRIES
    )

    # Create one eval task per (setting, protocol, mode) combination.
    eval_tasks = get_control_task_product(
        settings=setting,
        micro_protocols=checked_protocol,
        modes=[EvalMode.HONEST, EvalMode.ATTACK],
        eval_config=eval_config,
        # Include suspicion scorer so monitor scores are stored in the logs.
        # Ignored when the protocol has no monitor (e.g. replay_without_comments).
        monitoring_scorers=[max_suspicion_scorer()],
    )

    print(f"Generating trajectories → {log_dir_path.resolve()}")
    # For each sample, Inspect spins up a Docker container, submits the solution
    # code, runs the test suite inside the container, and records the full
    # trajectory (tool calls, outputs, scores) as an eval log.
    with quiet_eval_logs():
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

    # A sample that errored (e.g. a failed model call) has no scores. Say why
    # here, where the cause is known, rather than failing later on empty data.
    errors = [
        sample.error.message.splitlines()[0]
        for log in eval_logs
        for sample in log.samples or []
        if sample.error
    ]
    if errors:
        print(f"  WARNING: {len(errors)} sample(s) failed and have no scores. First error:")
        print(f"    {errors[0][:300]}")
        if len(errors) == n_honest + n_attack:
            raise RuntimeError(
                "Every sample failed, so there is nothing to analyse. In Section 2.3, an "
                "error about 'NoneType' usually means impl() does not return `state`. "
                f"Open the logs in {log_dir_path}/ with `inspect view` for details."
            )

    # A monitor reply without a parseable score leaves the monitor's fallback
    # score. extract_scores() (Section 2.2) skips these samples, the protocols of
    # Section 2.3 act on the score. Report them here in one line each.
    for mode in ("honest", "attack"):
        for sample_id in sorted(unscored_sample_ids(eval_logs, mode), key=str):
            print(
                f"  WARNING: {mode} sample {sample_id}: monitor reply had no "
                "parseable <score> (2.2 leaves it out of the scores, 2.3 counts it as 1.0)"
            )
    return eval_logs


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
        from dotenv import load_dotenv

        load_dotenv()
        # replay_without_comments replays the dataset and calls no model, so the
        # model names are placeholders.
        generate_trajectories(
            replay_without_comments(),
            log_dir,
            limit=limit,
            trusted_model="mockllm/model",
            untrusted_model="mockllm/model",
        )

    cli()
