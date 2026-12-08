"""Request settings for the models used in the Day 2 control exercises.

Control protocols assume two models:

- an **untrusted** model: capable, and possibly working against us. It plays
  the coding agent in both honest and attack mode.
- a **trusted** model: weaker, but one for which more evidence of reliability
  is available. A common choice is an older model with a long track record. It is the monitor, and the fallback agent in
  the defer-to-trusted protocols.

Which two models to use is set at the top of each section's answer file
(``UNTRUSTED_MODEL`` and ``TRUSTED_MODEL``), so it is easy to change. This
module only holds what a particular model needs in order to work well here.
"""

from inspect_ai.model import GenerateConfig
from inspect_ai.util import AdaptiveConcurrency

# Settings for any model not listed below. An agent that reasons before it
# answers needs room for the reasoning and the answer.
DEFAULT_CONFIG = GenerateConfig(max_tokens=8000)

# Settings for models that need more than the default, keyed by model name.
MODEL_CONFIGS: dict[str, GenerateConfig] = {
    # Setting a reasoning budget makes the provider return the reasoning as
    # readable text (without one it comes back encrypted), which Exercise 2.2.3
    # needs. The budget is a target, not a cap, so max_tokens leaves room for
    # longer reasoning on a hard problem.
    "openrouter/anthropic/claude-haiku-5.5": GenerateConfig(
        reasoning_tokens=2000, max_tokens=8000
    ),
    # An open-weights model that many providers serve. Cerebras is by far the
    # fastest, so try it first; OpenRouter falls back to others if it is down.
    "openrouter/openai/gpt-oss-120b": GenerateConfig(
        max_tokens=8000, extra_body={"provider": {"order": ["Cerebras"]}}
    ),
}


def model_config(model: str) -> GenerateConfig:
    """The request settings to use for ``model`` in the Day 2 exercises."""
    return MODEL_CONFIGS.get(model, DEFAULT_CONFIG)


def connection_limits(parallel_samples: int) -> AdaptiveConcurrency:
    """Bounds on concurrent requests per model when this many samples run at once.

    Inspect adapts the number of concurrent requests to each model on its own:
    it starts at ``start``, grows while requests succeed, and shrinks when the
    provider answers with a rate-limit error. Its default bounds (start 20,
    at most 100) suit a few samples at a time, so scale them with the number
    of samples: one request per sample to begin with, and room for a protocol
    that makes several requests per sample at once (resampling, plus a monitor
    call for each).

    Pass the result as ``GenerateConfig(adaptive_connections=...)``. Do not set
    ``max_connections`` as well: an explicit value switches adaptation off.
    """
    return AdaptiveConcurrency(
        min=min(10, parallel_samples),
        start=parallel_samples,
        max=8 * parallel_samples,
    )
