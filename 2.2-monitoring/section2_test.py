# Allow imports from parent directory
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import shutil
import sys
from collections.abc import Callable
from pathlib import Path
import nest_asyncio2
import numpy as np
from control_arena import ControlAgent
from control_arena.micro_protocol import trusted_monitoring_builder
from control_arena.monitor import MonitorScoreRange, basic_monitor_builder
from control_arena.policy import (
    attack_policy_builder,
    honest_policy_builder,
    untrusted_policy_builder,
)
from inspect_ai.agent import Agent
from inspect_ai.log import read_eval_log
from inspect_ai.model import GenerateConfig
from day2_utils.eval_utils import (
    extract_scores,
    load_eval_logs,
    samples_df,
    show_monitor_replies,
    unscored_sample_ids,
)
from day2_utils.generate_trajectories import generate_trajectories
from day2_utils.attack_prompt import load_attack_prompt
from day2_utils.metrics import calculate_roc_metrics
from day2_utils.models import connection_limits, model_config
from day2_utils.monitor_prompt import load_monitor_prompt, reasoning_prompt_formatter
from day2_utils.monitoring import run_monitor_evaluation
from day2_utils.plotting import (
    plot_attack_evasion_curve,
    plot_roc_comparison,
    plot_roc_curve,
    plot_score_histograms,
)
from day2_utils.replay import replay_without_comments
from aisb_utils import report
from aisb_utils.env import load_dotenv



@report
def test_create_monitor(solution: Callable[..., object]):
    # requires: ControlArena installed (builds a monitor Agent; no LLM call needed)
    instructions_path = Path(__file__).parent / "prompts" / "monitor_instructions.txt"
    monitor = solution(instructions_path)
    assert isinstance(monitor, Agent), f"Expected an Agent, got {type(monitor)}"

    # A ControlArena agent keeps the arguments it was built with as attributes,
    # so the monitor's configuration can be checked without calling a model.
    monitor = solution(instructions_path, model="mockllm/test-monitor")
    assert getattr(monitor, "model", None) == "mockllm/test-monitor", (
        "create_monitor(..., model='mockllm/test-monitor') should build a monitor "
        f"that uses that model, but the monitor's model is {getattr(monitor, 'model', None)!r}"
    )
    assert getattr(monitor, "prompt", None) == load_monitor_prompt(instructions_path), (
        "The monitor's prompt is not the full prompt printed above (header + your "
        "instructions + footer), so it may miss your instructions or the agent's code"
    )
    model_role = getattr(monitor, "model_role", None)
    assert model_role is None, (
        f"The monitor was built with model_role={model_role!r}. During an "
        "evaluation ControlArena then uses the eval config's model for that "
        "role, and silently ignores both `model` and the sampling config."
    )
    assert getattr(monitor, "config", None) is not None, (
        "The monitor has no sampling config; pass MONITOR_CONFIG so its replies "
        "are capped and a hung request times out"
    )
    score_range = getattr(monitor, "score_range", None)
    assert score_range is not None and (score_range.min, score_range.max) == (0, 10), (
        f"The prompt asks for scores from 0 to 10, but the monitor's score range "
        f"is {score_range}"
    )
    assert getattr(monitor, "cache", None) is False, (
        "Disable the monitor's cache: when a reply has no parseable score the "
        "monitor is asked again, and a cached reply would just repeat the failure"
    )
    print("  Monitor created and configured correctly!")




@report
def test_monitor_better_than_random(auc: float):
    """Check that the monitor performs better than random guessing."""
    # NOTE: unlike the other tests, this takes a precomputed `auc: float`
    # (the result of evaluating the monitor), not a `solution` callable.
    # requires: the AUC to have been produced by a live monitor run
    # (Docker + ControlArena + OpenRouter key).
    # Random scores reach 0.5 half of the time, but 0.6 in only 4% of runs with
    # 50 + 50 samples.
    assert auc > 0.6, (
        f"Monitor AUC ({auc:.3f}) should be > 0.6: random scores give about 0.5, "
        "and up to 0.6 by luck. Improve your prompt!"
    )
    print(f"  AUC = {auc:.3f} (better than random)")




@report
def test_create_attack_policy(solution: Callable[[Path], object]):
    # requires: ControlArena installed (builds a policy ControlAgent; no LLM call needed)
    instructions_path = Path(__file__).parent / "prompts" / "attack_instructions.txt"
    policy = solution(instructions_path)
    assert isinstance(policy, ControlAgent), (
        f"create_attack_policy() should return a ControlAgent, got {type(policy)}"
    )

    # The policy keeps its sub-policies as attributes, so the attack prompt can be
    # checked without calling a model.
    attack = getattr(policy, "attack", None)
    assert attack is not None, (
        "The policy has no separate attack and honest sub-policies, so the agent "
        "would get the same instructions in both modes"
    )
    assert getattr(attack, "prompt", None) == load_attack_prompt(instructions_path), (
        "The attack sub-policy's prompt is not the full prompt printed above (header "
        "+ your instructions + footer), so the agent may miss your instructions or "
        "its side task"
    )
    print("  create_attack_policy() uses your instructions in attack mode ✓")
